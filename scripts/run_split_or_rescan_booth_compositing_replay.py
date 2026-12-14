"""Matched booth replay with the development-selected compositing fields locked."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_local_restore as local
import run_split_or_rescan_booth_protected_replay as protected
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, restore, update
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_stage3 import read_csv


replay = protected.replay
OUTPUT = protected.OUTPUT.with_name('stage4_booth_right_compositing_replay_20261201')
FIELDS = ('means', 'quats', 'scales', 'opacities')
TRACES = (0, 11, 110, 550, 1100)


class RowLock:
    def __init__(self, params, original, photo, body, local_rows):
        together = torch.cat((body, local_rows))
        self.original = []
        for key, value in params.items():
            rows = together if key in FIELDS else body
            self.original.append((value, rows))
            state = original[key].state[value]
            self.original.extend((state[name], rows) for name in protected.MOMENTS)
        self.photo = []
        self.photo_observed = []
        if photo is not None:
            positions = torch.isin(photo.rows, local_rows).nonzero().flatten()
            body_positions = torch.isin(photo.rows, body).nonzero().flatten()
            for key, state in photo.state.items():
                self.photo_observed.extend((value, body_positions) for value in state)
                if key in FIELDS:
                    self.photo.append((params[key], local_rows))
                    self.photo.extend((value, positions) for value in state)
                    self.photo_observed.extend((value, positions) for value in state)

    @staticmethod
    @torch.no_grad()
    def snapshot(entries):
        return [(value, rows, value[rows]) for value, rows in entries]

    @staticmethod
    @torch.no_grad()
    def restore(entries):
        for value, rows, saved in entries:
            value[rows] = saved

    @staticmethod
    @torch.no_grad()
    def equal(entries):
        return all(replay.tight.bit_equal(value[rows], saved) for value, rows, saved in entries)


def train(seed, arm, folder, start, schedule, protocol, booth, photos, right, local_rows, dev, wall):
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder/'receipt.json'
    if receipt.exists():
        return
    tick = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    params, original, _ = restore(start, np.random.default_rng(seed))
    ids = protocol['right_package'] if arm == 'photos' else []
    body = right[:protected.BODY_ROWS]
    photo = replay.tight.PhotoAdam(params, right) if ids else None
    slabs = tuple(replay.tight.TextSlab(booth.regions['right'][key]) for key in replay.tight.KEYS) if ids else ()
    locks = RowLock(params, original, photo, body, local_rows)
    events = list(replay.tight.schedule_events(schedule, ids, protocol))
    updates, original_proof, photo_proof, wall_trace, text_trace = [], [], [], [], []
    for count in range(len(events) + 1):
        if count:
            role, frame = events[count - 1]
            step = protocol['warm_updates'] + count - 1
            if role == 'extra_targeted':
                fixed = locks.snapshot(locks.photo)
                before = params['sh0'][body].detach()
                loss, check = replay.tight.photo_update(step, params, original, photo, slabs, photos['right', frame], booth.size)
                locks.restore(fixed)
                require(locks.equal(fixed), f'Selected fields or photo state changed at step {step}')
                changed = (params['sh0'][body].detach() != before).flatten(1).any(dim=1).sum().item()
                photo_proof.append({**check, 'frame': frame, 'body_sh0_rows_changed': changed,
                                    'selected_fields_and_moments_bitwise': 1})
            else:
                fixed = locks.snapshot(locks.original)
                photo_state = locks.snapshot(locks.photo_observed)
                loss = update(step, params, original, booth.fit_sample(frame), booth.size)
                locks.restore(fixed)
                require(locks.equal(fixed) and locks.equal(photo_state), f'Lock failed at original step {step}')
                original_proof.append({'step': step, 'frame': frame, 'body_params_bitwise': 1,
                                       'body_original_adam_moments_bitwise': 1, 'body_photo_adam_bitwise': 1,
                                       'selected_fields_and_moments_bitwise': 1})
            updates.append({'step': step, 'role': role, 'frame': frame, 'loss': loss})
        if count in TRACES:
            capture = folder/f'update{count}'
            capture.mkdir(exist_ok=True)
            wall_trace.extend({'count': count, **row} for row in wall.measure(params))
            text = protected.text_measure(params, dev, booth.size, capture)
            text_trace.extend({'count': count, **row} for row in text)
            print(f'Seed {seed} {arm}: {count}/{len(events)}, exact {sum(r["ocr_exact"] for r in text)}/{len(dev)}',
                  flush=True)

    require(all(len(p) == protocol['gaussians'] and torch.isfinite(p).all() for p in params.values()),
            'Invalid endpoint')
    require(all(np.isfinite(r['loss']) for r in updates), 'Nonfinite update loss')
    for name, rows in (('updates', updates), ('original_freeze_checks', original_proof), ('photo_freeze_checks', photo_proof),
                       ('wall_trace', wall_trace), ('body_trace', text_trace)):
        if rows:
            csv_rows(folder/f'{name}.csv', rows)
    torch.save({key: p.detach().cpu() for key, p in params.items()}, folder/'model.pt')
    write(receipt, {'seed': seed, 'arm': arm, 'shared_start_sha256': sha(start),
                    'counts': dict(Counter(r['role'] for r in updates)), 'gaussians': len(params['means']),
                    'seconds': perf_counter()-tick, 'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                    'protocol_sha256': sha(OUTPUT/'protected_protocol.json'),
                    'artifacts': {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*')
                                  if p.is_file() and p != receipt and 'heldout' not in p.relative_to(folder).parts}})


def main():
    OUTPUT.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    chosen = local.OUTPUT/'geometry_opacity'
    manifest = replay.previous.check_record(chosen)
    selected_path = chosen/'selection.json'
    require(sha(selected_path) == manifest['sha256']['selection.json'], 'Changed row selection')
    selected = read(selected_path)
    require(tuple(selected['parameters']) == FIELDS and selected['updates'] == 0, 'Unexpected selection recipe')
    replay.previous.OUTPUT = replay.tight.OUTPUT = protected.OUTPUT = OUTPUT
    _, _, _, booth, photos, protocol = replay.previous.prepare()
    require((protocol['core_updates'], protocol['extra_updates'], protocol['gaussians'], protocol['right_package'],
             len(booth.room)) == (1000, 100, 120064, [913, 939], 76), 'Changed comparison budget')
    text_holdout = {frame for panel in booth.setup.values() for frame in panel['roles']['score']}
    require(protected.WALL_FRAME in booth.room and protected.WALL_FRAME not in booth.fit, 'Changed wall holdout')
    dev = replay.fitted.development_views(booth, OUTPUT)
    excluded = set(booth.room) | text_holdout
    cameras = protected.wall_cameras(booth, excluded | set(dev))
    wall = protected.WallViews(booth, cameras, OUTPUT)
    runs = {}
    for seed in protocol['seeds']:
        source = replay.OUTPUT/f'seed{seed}'
        start = source/'start.pt'
        choice = selected['seeds'][str(seed)]
        require(sha(start) == choice['start_sha256'] == read(source/'start.json')['start_sha256'], 'Changed fork')
        paths = replay.tight.source_paths(seed)
        schedule = read(paths['schedule'])
        require(set(schedule['core'] + schedule['extra']) <= set(booth.fit) - excluded, 'Schedule includes holdout')
        with np.load(paths['allocation']) as allocation:
            right = torch.from_numpy(allocation['right'].copy())
        local_rows = torch.tensor(choice['rows'], dtype=torch.long)
        require(len(right) == len(right.unique()) == 2430 and len(local_rows) == len(local_rows.unique()) and
                len(local_rows) and local_rows.min() >= 0 and local_rows.max() < protocol['gaussians'] and
                not torch.isin(local_rows, right[:protected.BODY_ROWS]).any(), 'Invalid lock rows')
        runs[seed] = (start, schedule, right, local_rows)
    freeze(OUTPUT/'protected_protocol.json', {
        'runner_sha256': sha(Path(__file__)), 'selection_sha256': sha(selected_path), 'seeds': protocol['seeds'],
        'gaussians': protocol['gaussians'], 'room_guard': protocol['room_guard'], 'wall_development_views': cameras,
        'wall_holdout': protected.WALL_FRAME, 'text_development_views': list(dev), 'trace_at_updates': list(TRACES),
        'body_rows_locked_on_originals': protected.BODY_ROWS, 'selected_fields_locked_on_all_updates': list(FIELDS),
        'steps': ['10 shared originals then 1 arm-specific extra', 'repeat 100 times'],
        'selected_photo_overlap': {str(seed): int(torch.isin(r[-1], r[-2]).sum()) for seed, r in runs.items()},
        'original_adam': 'Restore locked row moments after each step. Parameter-wide scalar step advances.',
        'photo_adam': 'Restore locked field moments and row clocks after each targeted step.',
    })
    swaps, summary, hashes = [], [], {}
    for seed, (start, schedule, right, local_rows) in runs.items():
        root = OUTPUT/f'seed{seed}'
        core = []
        anchor = torch.load(start, map_location='cpu', weights_only=True)['params']
        for arm in replay.ARMS:
            folder = root/arm
            train(seed, arm, folder, start, schedule, protocol, booth, photos, right.cuda(), local_rows.cuda(), dev, wall)
            core.append(protected.verify_training(seed, arm, folder, start, schedule, protocol, right[:protected.BODY_ROWS]))
            for name in ('original_freeze_checks', 'photo_freeze_checks') if arm == 'photos' else ('original_freeze_checks',):
                require(all(r['selected_fields_and_moments_bitwise'] == '1' for r in read_csv(folder/f'{name}.csv')),
                        'Changed compositing lock checks')
            model_path = folder/'model.pt'
            endpoint = torch.load(model_path, map_location='cpu', weights_only=True)
            require(all(replay.tight.bit_equal(endpoint[k][local_rows], anchor[k][local_rows]) for k in FIELDS),
                    'Endpoint compositing fields changed')
            hashes[f'{seed}/{arm}'] = sha(model_path)
            body = read_csv(folder/'body_trace.csv')
            wall_trace = read_csv(folder/'wall_trace.csv')
            for count in TRACES:
                texts = [r for r in body if int(r['count']) == count]
                walls = [r for r in wall_trace if int(r['count']) == count]
                require(len(texts) == len(dev) and len(walls) == len(cameras), 'Incomplete development scoring')
                summary.append({'seed': seed, 'arm': arm, 'count': count,
                                'exact': sum(r['ocr_exact'] in ('True', '1') for r in texts),
                                'mean_cer': float(np.mean([float(r['cer']) for r in texts])),
                                'mean_wall_psnr_db': float(np.mean([float(r['wall_psnr_db']) for r in walls])),
                                'mean_off_panel_psnr_db': float(np.mean([float(r['off_panel_psnr_db']) for r in walls]))})
        require(core[0] == core[1] and len(core[0]) == 1000, 'Divergent shared original sequence')
        swaps.extend({'seed': seed, **r} for r in protected.transplant(wall, root, right.cuda()))
    csv_rows(OUTPUT/'wall_transplants.csv', swaps)
    csv_rows(OUTPUT/'body_development_summary.csv', summary)
    record = {'endpoint_sha256': hashes, 'wall_transplants_sha256': sha(OUTPUT/'wall_transplants.csv'),
              'development_text_sha256': sha(OUTPUT/'body_development_summary.csv')}
    freeze(OUTPUT/'development_receipt.json', record)
    print('All endpoints frozen. Scoring both panels and 76 held-out room views.', flush=True)
    protected.heldout(booth, protocol, record)
    write(OUTPUT/'verification.json', {'status': 'verified', 'sha256': {
        p.relative_to(OUTPUT).as_posix(): sha(p) for p in sorted(OUTPUT.rglob('*'))
        if p.is_file() and p.name != 'verification.json'}})


if __name__ == '__main__':
    main()
