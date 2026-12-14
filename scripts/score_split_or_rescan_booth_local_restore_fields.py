"""Reduce the selected geometry and opacity restorations and check the nearby wall."""

from pathlib import Path

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_local_restore as local
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_booth_joint import require


@torch.no_grad()
def main():
    cv2.setNumThreads(2)
    root = local.OUTPUT
    replay = local.REPLAY
    verification = root/'verification.json'
    replay.previous.check_record(root)
    protocol = read(root/'protocol.json')
    prior = read(root/'development_selection.json')['seeds']
    out = root/'geometry_opacity'
    out.mkdir(exist_ok=False)
    replay.previous.OUTPUT = replay.tight.OUTPUT = out
    _, _, _, booth, _, _ = replay.previous.prepare()
    dev = replay.fitted.development_views(booth, out)
    wall_cameras = protocol['wall_development']
    holdouts = set(booth.room) | {frame for setup in booth.setup.values() for frame in setup['roles']['score']}
    require(not (set(dev) | {row['frame'] for row in wall_cameras}) & holdouts, 'Holdout leaked')
    fields = (*local.FIELDS['geometry'], *local.FIELDS['opacity'])
    trials, details, selected = [], [], {}
    for seed in map(int, prior):
        folder = root/f'seed{seed}'
        endpoint_path = local.protected.OUTPUT/f'seed{seed}/original/model.pt'
        start_path = replay.OUTPUT/f'seed{seed}/start.pt'
        data = prior[str(seed)]
        require(sha(endpoint_path) == data['endpoint_sha256'] and sha(start_path) == data['start_sha256'],
                'Checkpoint hash changed')
        endpoint = torch.load(endpoint_path, map_location='cuda', weights_only=True)
        source = torch.load(start_path, map_location='cpu', weights_only=True)['params']
        shared_color = {key: source[key].cuda() if key in fields else value for key, value in endpoint.items()}
        ids = read(folder/'groups.json')['smallest_rows']
        search = local.CropSearch(endpoint, shared_color, dev, booth.size)
        anchors = set(data['frozen_exact'])
        quality = search.quality(search.assess(ids, 'start'), anchors)
        require(quality[0] == len(anchors) and quality[1] >= len(data['recovered_exact']), 'Exact reads regressed')
        smallest = search.minimize(ids, quality, anchors, {row: float(row) for row in ids})
        for row in smallest:
            trial = [i for i in smallest if i != row]
            require(search.quality(search.assess(trial, f'delete_{row}'), anchors) < quality,
                    'A single row could still be removed')
        params = local.restore_rows(endpoint, shared_color, smallest, fields)
        other = torch.ones(protocol['gaussians'], device='cuda', dtype=torch.bool)
        other[smallest] = False
        require(all(replay.tight.bit_equal(value[other], endpoint[key][other]) and
                    replay.tight.bit_equal(value[smallest], shared_color[key][smallest])
                    for key, value in params.items()), 'Unexpected change')
        rows = local.record_crops(out/f'seed{seed}', 'geometry_opacity', params, None, dev, booth.size)
        details.extend({'seed': seed, **row} for row in rows)
        exact = [r['frame'] for r in rows if r['ocr_exact']]
        require((len(set(exact) & anchors), len(exact)) == quality, 'Search and saved crop scores differ')
        selected[str(seed)] = {'rows': smallest, 'exact_frames': exact, 'single_deletion_verified': True,
                               'mean_cer': np.mean([r['cer'] for r in rows]).item(),
                               'endpoint_sha256': data['endpoint_sha256'], 'start_sha256': data['start_sha256']}
        for label, rows in search.trials.items():
            trials.extend({'seed': seed, 'trial': label, 'rows': len(rows), 'frame': frame, 'ocr_raw': raw,
                           'ocr_exact': int(raw == dev[frame]['ref']['answer'])}
                          for frame, raw in search.cache[rows].items())
    csv_rows(out/'body_scores.csv', details)
    csv_rows(out/'search_trials.csv', trials)
    write(out/'selection.json', {'updates': 0, 'gaussians': protocol['gaussians'], 'parameters': fields,
                                 'source_verification_sha256': sha(verification), 'runner_sha256': sha(Path(__file__)),
                                 'seeds': selected, 'search_trials_sha256': sha(out/'search_trials.csv')})
    wall = local.protected.WallViews(booth, wall_cameras, out)
    results = []
    for seed, data in selected.items():
        endpoint = torch.load(local.protected.OUTPUT/f'seed{seed}/original/model.pt',
                              map_location='cuda', weights_only=True)
        source = torch.load(replay.OUTPUT/f'seed{seed}/start.pt', map_location='cpu', weights_only=True)['params']
        params = local.restore_rows(endpoint, {key: source[key].cuda() for key in fields}, data['rows'], fields)
        measured = {row['frame']: row for row in wall.measure(params)}
        for base in wall.measure(endpoint):
            row = measured[base['frame']]
            results.append({'seed': seed, **row, 'wall_delta_db': row['wall_psnr_db'] - base['wall_psnr_db'],
                            'off_panel_delta_db': row['off_panel_psnr_db'] - base['off_panel_psnr_db']})
    csv_rows(out/'wall_scores.csv', results)
    write(out/'verification.json', {'status': 'verified', 'sha256': {
        path.relative_to(out).as_posix(): sha(path) for path in sorted(out.rglob('*')) if path.is_file()}})


if __name__ == '__main__':
    main()
