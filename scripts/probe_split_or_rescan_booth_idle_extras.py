"""Measure the wall effect of omitting extra originals without adding photos."""

from pathlib import Path

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_compositing_replay as matched
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, restore, update
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_stage3 import read_csv


replay = matched.replay
OUTPUT = matched.OUTPUT.with_name('stage4_booth_right_idle_extras_20261201')
SEED = 101


def main():
    cv2.setNumThreads(2)
    OUTPUT.mkdir(exist_ok=True)
    replay.previous.OUTPUT = replay.tight.OUTPUT = OUTPUT
    _, _, _, booth, _, protocol = replay.previous.prepare()
    plan = matched.OUTPUT/'protected_protocol.json'
    original_trace = matched.OUTPUT/f'seed{SEED}/original'
    photo_trace = matched.OUTPUT/f'seed{SEED}/photos'
    original_events = read_csv(original_trace/'updates.csv')
    photo_events = read_csv(photo_trace/'updates.csv')
    selection = matched.local.OUTPUT/'geometry_opacity'/'selection.json'
    require(sha(selection) == read(plan)['selection_sha256'], 'Changed row selection')
    chosen = read(selection)['seeds'][str(SEED)]
    checkpoint = replay.OUTPUT/f'seed{SEED}'/'start.pt'
    require(sha(checkpoint) == chosen['start_sha256'] and len(original_events) == len(photo_events) == 1100,
            'Changed checkpoint or schedule')
    freeze(OUTPUT/'probe.json', {'seed': SEED, 'runner_sha256': sha(Path(__file__)), 'start_sha256': sha(checkpoint),
                                 'parent_protocol_sha256': sha(plan), 'actual_original_updates': 1000,
                                 'idle_slots': 100, 'only_development': True,
                                 'wall_views': read(plan)['wall_development_views']})
    wall = matched.protected.WallViews(booth, read(plan)['wall_development_views'], OUTPUT)
    params, original, _ = restore(checkpoint, np.random.default_rng(SEED))
    with np.load(replay.tight.source_paths(SEED)['allocation']) as allocation:
        body = torch.from_numpy(allocation['right'][:matched.protected.BODY_ROWS].copy()).cuda()
    lock = matched.RowLock(params, original, None, body, torch.tensor(chosen['rows'], device='cuda'))
    trace, measurements = [], []
    for count, (base, photo) in enumerate(zip(original_events, photo_events), 1):
        step = int(base['step'])
        require(step == int(photo['step']), 'Mismatched event slots')
        if base['role'] == 'core_original':
            frame = int(base['frame'])
            require(base['frame'] == photo['frame'] and photo['role'] == 'core_original' and
                    frame in booth.fit and frame not in booth.room, 'Mismatched shared original')
            fixed = lock.snapshot(lock.original)
            loss = update(step, params, original, booth.fit_sample(frame), booth.size)
            lock.restore(fixed)
            require(lock.equal(fixed) and np.isfinite(loss), 'Invalid shared original step')
            trace.append({'count': count, 'step': step, 'role': 'core_original', 'frame': frame, 'loss': loss})
        else:
            require(base['role'] == 'extra_original' and photo['role'] == 'extra_targeted', 'Changed extra comparison')
            trace.append({'count': count, 'step': step, 'role': 'idle', 'frame': '', 'loss': ''})
        if count in matched.TRACES:
            measurements.extend({'count': count, **row} for row in wall.measure(params))
            print(f'Seed {SEED} idle: {count}/{len(original_events)} slots', flush=True)
    require(sum(r['role'] == 'core_original' for r in trace) == 1000, 'Mismatched actual update count')
    csv_rows(OUTPUT/'wall_trace.csv', measurements)
    csv_rows(OUTPUT/'updates.csv', trace)
    comparison = []
    for arm, results in (('idle', measurements), ('original', read_csv(original_trace/'wall_trace.csv')),
                         ('photos', read_csv(photo_trace/'wall_trace.csv'))):
        cases = [r for r in results if int(r['count']) == 1100]
        require(len(cases) == len(wall.views), 'Incomplete wall endpoint')
        comparison.extend({'arm': arm, 'frame': r['frame'], 'wall_psnr_db': r['wall_psnr_db'],
                           'off_panel_psnr_db': r['off_panel_psnr_db']} for r in cases)
    require(len(params['means']) == protocol['gaussians'], 'Changed Gaussian count')
    torch.save({key: value.detach().cpu() for key, value in params.items()}, OUTPUT/'model.pt')
    csv_rows(OUTPUT/'comparison.csv', comparison)
    write(OUTPUT/'verification.json', {'status': 'verified', 'sha256': {
        p.name: sha(p) for p in sorted(OUTPUT.iterdir()) if p.is_file() and p.name != 'verification.json'}})


if __name__ == '__main__':
    main()
