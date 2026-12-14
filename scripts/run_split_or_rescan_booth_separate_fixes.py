"""Isolate the booth text and wall replay changes before held-out scoring."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_compositing_replay as base
from probe_split_or_rescan_booth_compositing_support import OUTPUT as SUPPORT
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import RATES, SCHEDULE_END, csv_rows, fit_loss, render, restore, update
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_stage3 import read_csv


replay, protected = base.replay, base.protected
OUTPUT = base.OUTPUT.with_name('stage4_booth_right_separate_fixes_20261201')
TRACE = (0, 110, 550, 1100)
GEOMETRY = ('means', 'quats', 'scales')
APPEARANCE = ('sh0', 'opacities')
ARMS = replay.ARMS
WALL_WEIGHT = 1.0
WALL_FRAMES = range(7700, 7901)


def wall_update(step, params, original, booth, frame, mask):
    view, k, rgb, supplemental = booth.fit_sample(frame)
    require(supplemental is None, 'Expected an original booth image')
    original['means'].param_groups[0]['lr'] = RATES['means'] * .01 ** (step / (SCHEDULE_END - 1))
    pred, _, _ = render(params, view, k, booth.size)
    error = (pred[0][mask] - rgb[0][mask]).abs().mean()
    loss = fit_loss(pred, rgb) + WALL_WEIGHT * error
    loss.backward()
    for opt in original.values():
        opt.step()
        opt.zero_grad(set_to_none=True)
    return float(loss.detach())


def masks(booth, frames):
    regions = [quad for region in booth.regions.values() for quad in region.values()]
    result = {}
    width, height = booth.size
    for frame in frames:
        pose, k = protected.capture_camera(booth.cameras, frame)
        mask = protected.project_mask(booth.size, pose, k, regions) == 0
        mask[height // 3:, :] = False
        mask[:, width // 2:] = False
        result[frame] = torch.from_numpy(mask).cuda()
    return result


@torch.no_grad()
def contrasts(params, dev, size):
    values = []
    for camera in dev.values():
        patch = replay.body_fit.full_patch(params, camera, size)
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        values.append(float(gray[camera['blank']].mean() - gray[camera['stroke']].mean()))
    return values


class AppearanceLimit:
    def __init__(self, params, photo, body, dev, size, bounds):
        self.params, self.dev, self.size, self.bounds = params, dev, size, bounds
        positions = torch.isin(photo.rows, body).nonzero().flatten()
        self.values = [(params[k], body) for k in APPEARANCE]
        self.state = [(value, positions) for k in APPEARANCE for value in photo.state[k]]

    @torch.no_grad()
    def constrain(self, previous, state):
        candidate = base.RowLock.snapshot(self.values)
        for fraction in (1., .5, .25, .125, .0625):
            for (value, rows, prior), (_, _, proposed) in zip(previous, candidate):
                value[rows] = prior.lerp(proposed, fraction)
            observed = contrasts(self.params, self.dev, self.size)
            if all(self.bounds[0] <= c <= self.bounds[1] for c in observed):
                return fraction, observed
        base.RowLock.restore(previous)
        base.RowLock.restore(state)
        require(base.RowLock.equal(previous) and base.RowLock.equal(state), 'Rejected photo state changed')
        return 0., contrasts(self.params, self.dev, self.size)


def run(folder, seed, arm, mode, start, schedule, booth, photos, protocol, right, region, dev, wall, wall_masks, bounds):
    path = folder/'receipt.json'
    if path.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    text_fix, wall_fix = mode != 'wall', mode != 'text'
    tick = perf_counter()
    params, original, _ = restore(start, np.random.default_rng(seed))
    body = right[:protected.BODY_ROWS]
    ids = protocol['right_package'] if arm == 'photos' else []
    photo = replay.tight.PhotoAdam(params, right) if ids else None
    slabs = tuple(replay.tight.TextSlab(booth.regions['right'][key]) for key in replay.tight.KEYS) if ids else ()
    lock = base.RowLock(params, original, photo, body, region)
    limit = AppearanceLimit(params, photo, body, dev, booth.size, bounds) if text_fix and ids else None
    if text_fix:
        for key in ('sh0', 'shN'):
            require(key in params, f'Unexpected parameters {list(params)}')
            value = params[key]
            lock.original.append((value, region))
            lock.original.extend((original[key].state[value][name], region) for name in protected.MOMENTS)
        if photo:
            positions = torch.isin(right, region).nonzero().flatten()
            for key, values in photo.state.items():
                if key not in base.FIELDS:
                    lock.photo.append((params[key], region))
                    lock.photo.extend((value, positions) for value in values)
            for key in GEOMETRY:
                lock.photo.append((params[key], body))
                body_pos = torch.arange(len(body), device=body.device)
                lock.photo.extend((value, body_pos) for value in photo.state[key])
    events = list(replay.tight.schedule_events(schedule, ids, protocol))
    updates, orig_checks, photo_checks, wall_trace, text_trace = [], [], [], [], []
    for count in range(len(events) + 1):
        if count:
            role, frame = events[count-1]
            step = protocol['warm_updates'] + count - 1
            emphasized = wall_fix and role == 'core_original' and frame in wall_masks
            if role == 'extra_targeted':
                fixed = lock.snapshot(lock.photo)
                if limit:
                    previous, state = lock.snapshot(limit.values), lock.snapshot(limit.state)
                loss, check = replay.tight.photo_update(step, params, original, photo, slabs, photos['right', frame], booth.size)
                lock.restore(fixed)
                require(lock.equal(fixed), f'Photo lock changed at step {step}')
                if limit:
                    fraction, observed = limit.constrain(previous, state)
                    check.update(body_step_fraction=fraction, min_contrast=min(observed), max_contrast=max(observed))
                photo_checks.append({**check, 'frame': frame, 'protected_state_bitwise': 1})
            else:
                fixed, observed = lock.snapshot(lock.original), lock.snapshot(lock.photo_observed)
                if emphasized:
                    loss = wall_update(step, params, original, booth, frame, wall_masks[frame])
                else:
                    loss = update(step, params, original, booth.fit_sample(frame), booth.size)
                lock.restore(fixed)
                require(lock.equal(fixed) and lock.equal(observed), f'Original lock changed at step {step}')
                orig_checks.append({'step': step, 'frame': frame, 'body_params_bitwise': 1,
                                    'body_original_adam_moments_bitwise': 1, 'body_photo_adam_bitwise': 1})
            updates.append({'step': step, 'role': role, 'frame': frame, 'loss': loss, 'wall_emphasized': int(emphasized)})
        if count in TRACE:
            capture = folder/f'update{count}'
            capture.mkdir(exist_ok=True)
            body_scores = protected.text_measure(params, dev, booth.size, capture)
            wall_scores = list(wall.measure(params))
            text_trace.extend({'count': count, **row} for row in body_scores)
            wall_trace.extend({'count': count, **row} for row in wall_scores)
            exact = sum(r['ocr_exact'] for r in body_scores)
            mean = np.mean([r['wall_psnr_db'] for r in wall_scores])
            print(f'{mode} {seed} {arm} {count}: body {exact}/4, wall {mean:.3f} dB', flush=True)
    require(all(len(v) == protocol['gaussians'] and torch.isfinite(v).all() for v in params.values()) and
            np.isfinite([r['loss'] for r in updates]).all(), 'Invalid replay')
    for name, rows in (('updates', updates), ('original_freeze_checks', orig_checks), ('photo_freeze_checks', photo_checks),
                       ('wall_trace', wall_trace), ('body_trace', text_trace)):
        if rows:
            csv_rows(folder/f'{name}.csv', rows)
    torch.save({key: v.detach().cpu() for key, v in params.items()}, folder/'model.pt')
    write(path, {'seed': seed, 'arm': arm, 'shared_start_sha256': sha(start), 'seconds': perf_counter()-tick,
                 'counts': dict(Counter(r['role'] for r in updates)), 'protocol_sha256': sha(protected.OUTPUT/'protected_protocol.json'),
                 'artifacts': {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file()}})


def summarize(folder, seed, arm):
    text_rows, wall_rows = (read_csv(folder/f'{field}_trace.csv') for field in ('body', 'wall'))
    for count in TRACE:
        body = [row for row in text_rows if int(row['count']) == count]
        wall = [row for row in wall_rows if int(row['count']) == count]
        require(len(body) == len(wall) == 4, 'Missing development results')
        yield {'seed': seed, 'arm': arm, 'count': count, 'exact': sum(row['ocr_exact'] == '1' for row in body),
               'cer': float(np.mean([float(row['cer']) for row in body])),
               'wall_psnr_db': float(np.mean([float(row['wall_psnr_db']) for row in wall])),
               'off_panel_psnr_db': float(np.mean([float(row['off_panel_psnr_db']) for row in wall]))}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('wall', 'text', 'combined'))
    mode = parser.parse_args().mode
    cv2.setNumThreads(2)
    out = OUTPUT/mode
    out.mkdir(parents=True, exist_ok=True)
    replay.previous.OUTPUT = replay.tight.OUTPUT = protected.OUTPUT = out
    _, _, _, booth, photos, protocol = replay.previous.prepare()
    require((protocol['core_updates'], protocol['extra_updates'], protocol['gaussians'], protocol['right_package'],
             len(booth.room)) == (1000, 100, 120064, [913, 939], 76), 'Changed comparison budget')
    prior_recipe = base.OUTPUT/'protected_protocol.json'
    require(read(base.OUTPUT/'verification.json')['sha256']['protected_protocol.json'] == sha(prior_recipe), 'Changed prior replay')
    recipe = read(prior_recipe)
    dev = replay.fitted.development_views(booth, out)
    wall = protected.WallViews(booth, recipe['wall_development_views'], out)
    support = SUPPORT/'support.json'
    require(read(SUPPORT/'verification.json')['sha256']['support.json'] == sha(support), 'Changed foreground scope')
    groups = read(support)
    holdout = set(booth.room) | {f for p in booth.setup.values() for f in p['roles']['score']}
    require(not (holdout & (set(dev) | set(wall.views))) and protected.WALL_FRAME in holdout, 'Holdout leakage')
    bounds, archives, inputs = {}, {}, {}
    exact_contrast = []
    for seed in protocol['seeds']:
        prior = base.OUTPUT/f'seed{seed}'/'original'
        ledger = prior/'body_trace.csv'
        require(read(prior/'receipt.json')['artifacts']['body_trace.csv'] == sha(ledger), 'Changed contrast source')
        exact_contrast.extend(float(r['stroke_contrast_8bit']) for r in read_csv(ledger)
                              if int(r['count']) == 0 and r['ocr_exact'] == '1')
        chosen = groups[str(seed)]
        region = sorted(set(chosen['selected']) | (set(chosen['front_and_near']) if mode != 'wall' else set()))
        source = replay.OUTPUT/f'seed{seed}'
        start = source/'start.pt'
        require(sha(start) == read(source/'start.json')['start_sha256'], 'Changed frozen checkpoint')
        paths = replay.tight.source_paths(seed)
        schedule = read(paths['schedule'])
        require(set(schedule['core'] + schedule['extra']) <= set(booth.fit) - holdout, 'Schedule includes holdout')
        with np.load(paths['allocation']) as allocation:
            right = torch.from_numpy(allocation['right'].copy())
        region = torch.tensor(region)
        require(len(right) == len(right.unique()) == 2430 and len(region) > 0 and
                not torch.isin(region, right[:protected.BODY_ROWS]).any(), 'Invalid row selection')
        weighted = sorted(set(schedule['core']) & set(WALL_FRAMES)) if mode != 'text' else []
        require(mode == 'text' or set(wall.views) <= set(weighted), 'Shared wall camera missing')
        archives[seed] = start, schedule, right, region, weighted
        inputs[str(seed)] = {'checkpoint_sha256': sha(start), 'schedule_sha256': sha(paths['schedule']),
                             'allocation_sha256': sha(paths['allocation']), 'region_rows': region.tolist(),
                             'weighted_shared_frames': weighted}
    bounds = [int(np.floor(min(exact_contrast))), int(np.ceil(max(exact_contrast)))]
    gates = {}
    if mode == 'combined':
        for part in ('text', 'wall'):
            decision = OUTPUT/part/'development_gate.json'
            require(read(decision)['passes'], f'{part} must pass separately before combining')
            gates[part] = sha(decision)
    freeze(out/'protected_protocol.json', {'mode': mode, 'runner_sha256': sha(Path(__file__)),
           'base_protocol_sha256': sha(prior_recipe), 'support_sha256': sha(support), 'inputs': inputs,
           'bounds_8bit': bounds, 'contrast_reference_count': len(exact_contrast),
           'wall_weight': WALL_WEIGHT if mode != 'text' else 0, 'gates': gates,
           'room_guard': protocol['room_guard'], 'trace': list(TRACE)})
    hashes, summary = {}, []
    for seed, (start, schedule, right, region, weighted) in archives.items():
        steps, weighting = [], []
        wall_masks = masks(booth, weighted)
        for arm in ARMS:
            folder = out/f'seed{seed}'/arm
            run(folder, seed, arm, mode, start, schedule, booth, photos, protocol,
                right.cuda(), region.cuda(), dev, wall, wall_masks, bounds)
            steps.append(protected.verify_training(seed, arm, folder, start, schedule, protocol, right[:protected.BODY_ROWS]))
            weighting.append([(r['step'], r['frame']) for r in read_csv(folder/'updates.csv') if r['wall_emphasized'] == '1'])
            hashes[f'{seed}/{arm}'] = sha(folder/'model.pt')
            endpoint = torch.load(folder/'model.pt', map_location='cpu', weights_only=True)
            anchor = torch.load(start, map_location='cpu', weights_only=True)['params']
            fields = tuple(anchor) if mode != 'wall' else base.FIELDS
            require(all(replay.tight.bit_equal(endpoint[k][region], anchor[k][region]) for k in fields), 'Changed protected region')
            if mode != 'wall':
                body = right[:protected.BODY_ROWS]
                require(all(replay.tight.bit_equal(endpoint[k][body], anchor[k][body]) for k in GEOMETRY), 'Changed body geometry')
            summary.extend(summarize(folder, seed, arm))
        expected = [(step, frame) for step, frame in steps[0] if int(frame) in weighted]
        require(steps[0] == steps[1] and len(steps[0]) == 1000 and
                weighting[0] == weighting[1] == expected, 'Shared frame order or weighting differs')
    csv_rows(out/'development.csv', summary)
    baseline = {(int(r['seed']), r['arm']): r for r in read_csv(base.OUTPUT/'body_development_summary.csv')
                if int(r['count']) == 1100}
    final = {(row['seed'], row['arm']): row for row in summary if row['count'] == 1100}
    comparison = []
    for (seed, arm), row in final.items():
        old = baseline[seed, arm]
        comparison.append({'seed': seed, 'arm': arm, 'exact': row['exact'], 'exact_gain': row['exact']-int(old['exact']),
                           'cer_delta': row['cer']-float(old['mean_cer']),
                           'wall_delta_db': row['wall_psnr_db']-float(old['mean_wall_psnr_db']),
                           'off_panel_delta_db': row['off_panel_psnr_db']-float(old['mean_off_panel_psnr_db'])})
    csv_rows(out/'development_vs_previous.csv', comparison)
    photos_total = sum(r['exact_gain'] for r in comparison if r['arm'] == 'photos')
    original_total = sum(r['exact_gain'] for r in comparison if r['arm'] == 'original')
    wall_pass = all(np.mean([r['wall_delta_db'] for r in comparison if r['arm'] == arm]) > 0 for arm in ARMS)
    photo_wall_gap = np.mean([final[s, 'photos']['wall_psnr_db'] - final[s, 'original']['wall_psnr_db'] for s in archives])
    old_wall_gap = np.mean([float(baseline[s, 'photos']['mean_wall_psnr_db']) -
                            float(baseline[s, 'original']['mean_wall_psnr_db']) for s in archives])
    passes = photos_total > original_total and photos_total > 0 if mode == 'text' else wall_pass
    freeze(out/'development_gate.json', {'passes': bool(passes), 'photo_exact_gain_vs_prior': photos_total,
           'original_exact_gain_vs_prior': original_total, 'wall_both_arms_improve': bool(wall_pass),
           'wall_photo_control_gap_db': float(photo_wall_gap), 'prior_wall_photo_control_gap_db': float(old_wall_gap),
           'endpoint_sha256': hashes, 'development_sha256': sha(out/'development.csv')})
    if mode == 'combined':
        swaps = []
        for seed, (_, _, right, _, _) in archives.items():
            swaps.extend({'seed': seed, **r} for r in protected.transplant(wall, out/f'seed{seed}', right.cuda()))
        csv_rows(out/'wall_transplants.csv', swaps)
        proof = {'endpoint_sha256': hashes, 'wall_transplants_sha256': sha(out/'wall_transplants.csv')}
        freeze(out/'development_receipt.json', proof)
        protected.heldout(booth, protocol, proof)


if __name__ == '__main__':
    main()
