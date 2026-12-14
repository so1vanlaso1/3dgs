"""Replay the matched booth branches with right-body rows protected on original views."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_endpoint_restore as diagnostic
import run_split_or_rescan_booth_frozen_replay as replay
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_joint import capture_camera, project_mask
from run_split_or_rescan_exposure import freeze, score
from run_split_or_rescan_stage3 import csv_rows, render, restore, update
from score_split_or_rescan_booth_joint import compare_detail, compare_room, require
from score_split_or_rescan_stage3 import psnr, read_csv


OUTPUT = replay.OUTPUT.with_name('stage4_booth_right_protected_replay_20261201')
BODY_ROWS = 1282
WALL_FRAME = diagnostic.ROOM_FRAME
MOMENTS = ('exp_avg', 'exp_avg_sq')
TRACES = (0, 550, 1099, 1100)


def wall_cameras(booth, excluded):
    """Rank original-fit cameras using only the held-out camera pose."""
    cameras = booth.cameras
    candidates = np.asarray(sorted(set(booth.fit) - excluded))
    positions = cameras['positions_m']
    rotations = cameras['camera_to_world_rotation']
    distance = np.linalg.norm(positions[candidates] - positions[WALL_FRAME], axis=1)
    trace = np.einsum('ij,fij->f', rotations[WALL_FRAME], rotations[candidates])
    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    rank = distance + .5 * angle
    chosen = []
    for i in np.argsort(rank, kind='stable'):
        frame = int(candidates[i])
        if all(abs(frame - row['frame']) >= 8 for row in chosen):
            chosen.append({'frame': frame, 'distance_m': float(distance[i]),
                           'rotation_deg': float(np.degrees(angle[i])), 'pose_rank': float(rank[i])})
        if len(chosen) == 4:
            break
    require(len(chosen) == 4, 'Need four separated upper-wall development cameras')
    return chosen


class WallViews:
    def __init__(self, booth, cameras, out):
        self.booth, self.views = booth, {}
        images = []
        for camera in cameras:
            frame = camera['frame']
            pose, k = capture_camera(booth.cameras, frame)
            regions = [quad for region in booth.regions.values() for quad in region.values()]
            mask = project_mask(booth.size, pose, k, regions) == 0
            width, height = booth.size
            # The native upper left becomes the upright upper right after rotation.
            roi = np.s_[:height // 3, :width // 2]
            wall_mask = np.zeros_like(mask)
            wall_mask[roi] = mask[roi]
            rgb = booth.images[frame]
            self.views[frame] = (rgb.float() / 255, torch.from_numpy(wall_mask).cuda(),
                                 torch.from_numpy(mask).cuda())
            images.append(self.preview(rgb.cpu().numpy(), f'Frame {frame}', roi))
        diagnostic.save_png(out/'wall_development_cameras.png', cv2.hconcat(images))

    @staticmethod
    def preview(rgb, label, roi):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        crop = bgr[roi]
        frame = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        image = cv2.vconcat([cv2.resize(frame, (240, 320)), cv2.resize(crop, (240, 240))])
        cv2.putText(image, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 200, 255), 1, cv2.LINE_AA)
        return image

    @torch.no_grad()
    def measure(self, params, folder=None):
        for frame, (rgb, wall_mask, full_mask) in self.views.items():
            pred, _, _ = render(params, self.booth.views[frame], self.booth.ks[frame], self.booth.size)
            pred = pred[0].clamp(0, 1)
            error = (pred - rgb).square().mean(dim=-1)
            if folder is not None:
                native = pred.mul(255).round().byte().cpu().numpy()
                diagnostic.save_png(folder/f'wall_{frame}.png', cv2.cvtColor(native, cv2.COLOR_RGB2BGR))
            yield {'frame': frame, 'wall_pixels': int(wall_mask.sum()), 'off_panel_pixels': int(full_mask.sum()),
                   'wall_psnr_db': psnr(float(error[wall_mask].mean())),
                   'off_panel_psnr_db': psnr(float(error[full_mask].mean()))}


def protected_update(step, params, optimizers, photo, body, sample, size):
    with torch.no_grad():
        body_params = [p[body] for p in params.values()]
        moments = [opt.state[params[key]][name] for key, opt in optimizers.items() for name in MOMENTS]
        body_moments = [moment[body] for moment in moments]
        photo_state = [v for state in photo.state.values() for v in state] if photo else []
        body_photo = [v[:BODY_ROWS].clone() for v in photo_state]
    loss = update(step, params, optimizers, sample, size)
    with torch.no_grad():
        # Restore row-local state before another render or update can see it.
        for p, saved in zip(params.values(), body_params):
            p[body] = saved
        for moment, saved in zip(moments, body_moments):
            moment[body] = saved
        bit_equal = replay.tight.bit_equal
        weights_ok = all(bit_equal(p[body], saved) for p, saved in zip(params.values(), body_params))
        adam_ok = all(bit_equal(v[body], saved) for v, saved in zip(moments, body_moments))
        photo_ok = all(bit_equal(v[:BODY_ROWS], saved) for v, saved in zip(photo_state, body_photo))
        require(weights_ok and adam_ok and photo_ok, f'Body freeze failed at original update {step}')
    return loss


@torch.no_grad()
def text_measure(params, dev, size, folder):
    rows = []
    for frame, camera in dev.items():
        result = diagnostic.score_patch(folder/str(frame), 'right_body',
                                        diagnostic.full_patch(params, camera, size), camera)
        rows.append({'frame': frame, **result})
    return rows


def train(seed, arm, folder, start, schedule, protocol, booth, photos, right, dev, wall):
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder/'receipt.json'
    if receipt.exists():
        return
    tick = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    params, original, _ = restore(start, np.random.default_rng(seed))
    ids = protocol['right_package'] if arm == 'photos' else []
    body = right[:BODY_ROWS]
    photo = replay.tight.PhotoAdam(params, right) if ids else None
    slabs = tuple(replay.tight.TextSlab(booth.regions['right'][key]) for key in replay.tight.KEYS) if ids else ()
    events = list(replay.tight.schedule_events(schedule, ids, protocol))
    updates, original_proof, photo_proof, wall_trace, text_trace = [], [], [], [], []
    for count in range(len(events) + 1):
        if count:
            role, frame = events[count - 1]
            step = protocol['warm_updates'] + count - 1
            if role == 'extra_targeted':
                with torch.no_grad():
                    before = params['sh0'][body].clone()
                loss, check = replay.tight.photo_update(step, params, original, photo, slabs, photos['right', frame], booth.size)
                changed = (params['sh0'][body].detach() != before).flatten(1).any(dim=1).sum().item()
                photo_proof.append({**check, 'frame': frame, 'body_sh0_rows_changed': changed})
            else:
                loss = protected_update(step, params, original, photo, body, booth.fit_sample(frame), booth.size)
                original_proof.append({'step': step, 'frame': frame, 'body_params_bitwise': 1,
                                       'body_original_adam_moments_bitwise': 1, 'body_photo_adam_bitwise': 1})
            updates.append({'step': step, 'role': role, 'frame': frame, 'loss': loss})
        if count in TRACES:
            capture = folder/f'update{count}'
            capture.mkdir(exist_ok=True)
            wall_trace.extend({'count': count, **row} for row in wall.measure(params, capture if count in (0, 1100) else None))
            text_trace.extend({'count': count, **row} for row in text_measure(params, dev, booth.size, capture))
        if count and count % 275 == 0:
            print(f'Seed {seed} {arm}: {count}/{len(events)} updates', flush=True)

    require(all(len(p) == protocol['gaussians'] and torch.isfinite(p).all() for p in params.values()), 'Invalid endpoint')
    for name, rows in (('updates', updates), ('original_freeze_checks', original_proof), ('photo_freeze_checks', photo_proof),
                       ('wall_trace', wall_trace), ('body_trace', text_trace)):
        if rows:
            csv_rows(folder/f'{name}.csv', rows)
    torch.save({key: p.detach().cpu() for key, p in params.items()}, folder/'model.pt')
    write(receipt, {'seed': seed, 'arm': arm, 'shared_start_sha256': sha(start), 'counts': dict(Counter(r['role'] for r in updates)),
                    'gaussians': len(params['means']), 'seconds': perf_counter()-tick,
                    'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                    'protocol_sha256': sha(OUTPUT/'protected_protocol.json'),
                    'artifacts': {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*')
                                  if p.is_file() and p != receipt and 'heldout' not in p.relative_to(folder).parts}})


def verify_training(seed, arm, folder, start, schedule, protocol, body):
    ids = protocol['right_package'] if arm == 'photos' else []
    receipt = read(folder/'receipt.json')
    require(receipt['seed'] == seed and receipt['arm'] == arm and receipt['shared_start_sha256'] == sha(start)
            and receipt['protocol_sha256'] == sha(OUTPUT/'protected_protocol.json')
            and all(sha(folder/name) == digest for name, digest in receipt['artifacts'].items()), 'Changed training archives')
    photo_steps = replay.verify_update_schedule(folder, schedule, ids, protocol)
    events = read_csv(folder/'updates.csv')
    originals = read_csv(folder/'original_freeze_checks.csv')
    keys = ('body_params_bitwise', 'body_original_adam_moments_bitwise', 'body_photo_adam_bitwise')
    require([(int(r['step']), int(r['frame'])) for r in originals] ==
            [(int(r['step']), int(r['frame'])) for r in events if r['role'] != 'extra_targeted']
            and all(all(r[k] == '1' for k in keys) for r in originals), 'Original freeze ledger differs')
    if ids:
        checks = read_csv(folder/'photo_freeze_checks.csv')
        keys = ('off_panel_params_bitwise', 'original_adam_bitwise', 'inactive_photo_adam_bitwise')
        require([(int(r['step']), int(r['frame'])) for r in checks] == photo_steps
                and Counter(frame for _, frame in photo_steps) == {913: 50, 939: 50}
                and all(all(r[k] == '1' for k in keys) for r in checks), 'Photo freeze ledger differs')
    else:
        anchor = torch.load(start, map_location='cpu', weights_only=True)['params']
        endpoint = torch.load(folder/'model.pt', map_location='cpu', weights_only=True)
        require(all(replay.tight.bit_equal(anchor[k][body], val[body]) for k, val in endpoint.items()),
                'Original-only arm changed fitted body weights')
    return [(r['step'], r['frame']) for r in events if r['role'] == 'core_original']


@torch.no_grad()
def transplant(wall, root, right):
    """Compare both endpoints and both swaps of the photo-eligible reservation."""
    models = {arm: torch.load(root/arm/'model.pt', map_location='cuda', weights_only=True) for arm in replay.ARMS}
    for surface, reserve in (('original', 'original'), ('original', 'photos'), ('photos', 'original'), ('photos', 'photos')):
        params = models[surface]
        if surface != reserve:
            params = {name: param.clone() for name, param in params.items()}
            for name, param in params.items():
                param[right] = models[reserve][name][right]
        for row in wall.measure(params):
            yield {'non_right_rows': surface, 'right_rows': reserve, **row}


@torch.no_grad()
def heldout(booth, protocol, dev_record):
    require(sha(OUTPUT/'wall_transplants.csv') == dev_record['wall_transplants_sha256'], 'Changed development diagnosis')
    rooms, texts, summaries, tiles = [], [], [], []
    for seed in protocol['seeds']:
        root = OUTPUT/f'seed{seed}'
        scores, errors = {}, {}
        for arm in replay.ARMS:
            endpoint = root/arm
            require(sha(endpoint/'model.pt') == dev_record['endpoint_sha256'][f'{seed}/{arm}'], 'Changed frozen endpoint')
            params = torch.load(endpoint/'model.pt', map_location='cuda', weights_only=True)
            folder = endpoint/'heldout'
            folder.mkdir(exist_ok=True)
            score(folder, booth, params, 1100)
            scores[arm] = ({(r['side'], int(r['frame']), r['text']): r for r in read_csv(folder/'detail.csv')},
                           {int(r['frame']): r for r in read_csv(folder/'room.csv')})
            mask = torch.from_numpy(booth.room[WALL_FRAME]).cuda()
            off, full, errors[arm] = diagnostic.room_view(booth, params, folder,
                                                         booth.images[WALL_FRAME].float()/255, mask)
            saved = scores[arm][1][WALL_FRAME]
            require(abs(off-float(saved['off_target_psnr_db'])) < 1e-5 and
                    abs(full-float(saved['full_view_psnr_db'])) < 1e-5, 'Wall frame scoring differs')
        diagnostic.error_delta(root/'wall_7795_photo_minus_original.png', errors['original'], errors['photos'],
                               booth.room[WALL_FRAME])
        tiles.extend(diagnostic.room_tiles(seed, 'protected', errors['original'], errors['photos'], booth.room[WALL_FRAME]))
        original, photos = (scores[arm] for arm in replay.ARMS)
        require(len(original[0]) == len(photos[0]) == 8 and len(original[1]) == len(photos[1]) == 76,
                'Changed held-out evaluation population')
        detail = compare_detail(seed, 'photos', original[0], photos[0])
        room, stats = compare_room(seed, 'photos', original[1], photos[1], protocol['room_guard'])
        body = [r for r in detail if r['side'] == 'right' and r['text'] == 'line']
        wall = next(r for r in room if r['frame'] == WALL_FRAME)
        summaries.append({'seed': seed, 'original_right_body_exact': sum(r['reference_exact'] for r in body),
                          'photo_right_body_exact': sum(r['exact'] for r in body),
                          'right_body_exact_gain': sum(r['exact_gain'] for r in body),
                          'wall_7795_original_db': wall['reference_db'], 'wall_7795_photos_db': wall['psnr_db'],
                          'wall_7795_delta_db': wall['delta_db'], **stats})
        rooms.extend(room)
        texts.extend(detail)
    for file, rows in (('heldout_per_seed', summaries), ('heldout_text_pairs', texts), ('heldout_room_pairs', rooms),
                       ('heldout_7795_tiles', tiles)):
        csv_rows(OUTPUT/f'{file}.csv', rows)
    gain = [r['seed'] for r in summaries if r['right_body_exact_gain'] > 0]
    passing = [r['seed'] for r in summaries if r['room_pass']]
    write(OUTPUT/'decision.json', {'exacts_gain_seeds': gain, 'room_pass_seeds': passing,
                                  'stage5_gate_met': len(gain) >= protocol['repeated_exact_gain_seeds']
                                  and len(passing) == len(summaries)})


def main():
    OUTPUT.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    for archive in (replay.OUTPUT, diagnostic.OUTPUT):
        replay.previous.check_record(archive)
    replay.previous.OUTPUT = replay.tight.OUTPUT = OUTPUT
    _, _, _, booth, photos, protocol = replay.previous.prepare()
    require(WALL_FRAME in booth.room and WALL_FRAME not in booth.fit and
            (protocol['core_updates'], protocol['extra_updates'], protocol['gaussians'], protocol['right_package']) ==
            (1000, 100, 120064, [913, 939]), 'Changed holdout or budget')
    text_holdout = {frame for panel in booth.setup.values() for frame in panel['roles']['score']}
    dev = replay.fitted.development_views(booth, OUTPUT)
    excluded = set(booth.room) | text_holdout | set(dev)
    cameras = wall_cameras(booth, excluded)
    freeze(OUTPUT/'protected_protocol.json', {
        'runner_sha256': sha(Path(__file__)), 'source_replay_verification': sha(replay.OUTPUT/'verification.json'),
        'newest_holdout_is_for_final_verification': WALL_FRAME, 'initial_pose_only_for_neighbor_ranking': WALL_FRAME,
        'wall_camera_rank': 'camera translation in metres plus 0.5 times relative rotation in radians',
        'wall_development_views': cameras, 'text_development_views': list(dev),
        'wall_roi_native': 'first third of rows, first half of columns, projected text panels excluded',
        'protected_rows': BODY_ROWS, 'seeds': protocol['seeds'], 'gaussians': protocol['gaussians'],
        'optimizer_state': 'Original Adam first and second moments restored on protected rows. Shared tensor step '
                           'keeps advancing for unprotected rows. Separate row-clock PhotoAdam is unchanged on originals.',
        'trace_at_updates': TRACES, 'room_guard': protocol['room_guard'],
    })
    wall = WallViews(booth, cameras, OUTPUT)
    wall_swaps, dev_summary, hashes = [], [], {}
    for seed in protocol['seeds']:
        prior = replay.OUTPUT/f'seed{seed}'
        start = prior/'start.pt'
        require(sha(start) == read(prior/'start.json')['start_sha256'], 'Changed archived start')
        paths = replay.tight.source_paths(seed)
        schedule = read(paths['schedule'])
        require(set(schedule['core'] + schedule['extra']) <= set(booth.fit) and
                not set(schedule['core'] + schedule['extra']).intersection(set(booth.room) | text_holdout),
                'Original schedule leaks holdout')
        with np.load(paths['allocation']) as allocation:
            right = torch.from_numpy(allocation['right'].copy())
        require(len(right) == len(right.unique()) == 2430 and right.min() >= 0 and right.max() < protocol['gaussians'],
                'Invalid right reserved rows')
        root = OUTPUT/f'seed{seed}'
        schedules = []
        for arm in replay.ARMS:
            folder = root/arm
            train(seed, arm, folder, start, schedule, protocol, booth, photos, right.cuda(), dev, wall)
            schedules.append(verify_training(seed, arm, folder, start, schedule, protocol, right[:BODY_ROWS]))
            hashes[f'{seed}/{arm}'] = sha(folder/'model.pt')
            for count in TRACES:
                body = [r for r in read_csv(folder/'body_trace.csv') if int(r['count']) == count]
                require(len(body) == len(dev), 'Incomplete development OCR')
                dev_summary.append({'seed': seed, 'arm': arm, 'count': count,
                                    'exact': sum(r['ocr_exact'] in ('True', '1') for r in body),
                                    'mean_cer': float(np.mean([float(r['cer']) for r in body]))})
        require(schedules[0] == schedules[1], 'Shared original sequence differs between arms')
        wall_swaps.extend({'seed': seed, **r} for r in transplant(wall, root, right.cuda()))
    csv_rows(OUTPUT/'wall_transplants.csv', wall_swaps)
    csv_rows(OUTPUT/'body_development_summary.csv', dev_summary)
    dev_record = {'endpoint_sha256': hashes, 'wall_transplants_sha256': sha(OUTPUT/'wall_transplants.csv'),
                  'development_text_sha256': sha(OUTPUT/'body_development_summary.csv')}
    freeze(OUTPUT/'development_receipt.json', dev_record)
    print('Development scores and all six endpoints frozen. Evaluating held-out views.', flush=True)
    heldout(booth, protocol, dev_record)
    write(OUTPUT/'verification.json', {'status': 'verified', 'sha256': {
        p.relative_to(OUTPUT).as_posix(): sha(p) for p in sorted(OUTPUT.rglob('*'))
        if p.is_file() and p.name != 'verification.json'}})


if __name__ == '__main__':
    main()
