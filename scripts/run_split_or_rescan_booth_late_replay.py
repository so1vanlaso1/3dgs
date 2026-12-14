"""Reproduce midpoint text checkpoints and screen lighter booth wall losses."""

from argparse import ArgumentParser
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_local_restore as local
import run_split_or_rescan_booth_separate_fixes as previous
from register_split_or_rescan_stage2 import read, sha
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_stage3 import read_csv


replay, protected = previous.replay, previous.protected
BASE = previous.base.OUTPUT
OUTPUT = previous.OUTPUT.with_name('stage4_booth_right_late_replay_20261201')
TIMELINE = ('step', 'role', 'frame')


def setup(out, mode):
    out.mkdir(parents=True, exist_ok=True)
    replay.previous.OUTPUT = replay.tight.OUTPUT = protected.OUTPUT = out
    _, _, _, booth, photos, protocol = replay.previous.prepare()
    prior = previous.OUTPUT/mode/'protected_protocol.json'
    recipe = read(prior)
    wall_recipe = BASE/'protected_protocol.json'
    require(sha(Path(previous.__file__)) == recipe['runner_sha256'] and
            sha(wall_recipe) == recipe['base_protocol_sha256'], 'Changed prior runner or protocol')
    require((protocol['core_updates'], protocol['extra_updates'], protocol['gaussians'],
             protocol['right_package'], len(booth.room)) == (1000, 100, 120064, [913, 939], 76),
            'Changed comparison budget')
    dev = replay.fitted.development_views(booth, out)
    wall = protected.WallViews(booth, read(wall_recipe)['wall_development_views'], out)
    holdout = set(booth.room) | {f for p in booth.setup.values() for f in p['roles']['score']}
    require(not holdout & (set(dev) | set(wall.views)) and protected.WALL_FRAME in holdout,
            'Development views intersect held-out scoring')
    return booth, photos, protocol, recipe, dev, wall, holdout


def inputs(seed, recipe, holdout):
    record = recipe['inputs'][str(seed)]
    start = replay.OUTPUT/f'seed{seed}'/'start.pt'
    paths = replay.tight.source_paths(seed)
    for path, key in ((start, 'checkpoint'), (paths['schedule'], 'schedule'), (paths['allocation'], 'allocation')):
        require(sha(path) == record[f'{key}_sha256'], f'Changed frozen input {path}')
    schedule = read(paths['schedule'])
    require(not holdout & set(schedule['core'] + schedule['extra']), 'Held-out frame in update schedule')
    with np.load(paths['allocation']) as data:
        right = torch.from_numpy(data['right'].copy()).cuda()
    region = torch.tensor(record['region_rows'], device='cuda')
    return start, schedule, right, region, record['weighted_shared_frames']


def verified(folder, filename):
    path = folder/filename
    require(read(folder/'receipt.json')['artifacts'][filename] == sha(path), f'Changed archive {path}')
    return path


def timeline(rows, keys=TIMELINE):
    return [tuple(r[k] for k in keys) for r in rows]


@torch.no_grad()
def swap(seed, arm, source, folder, body, booth, dev, wall):
    mid = torch.load(verified(folder, 'model.pt'), map_location='cuda', weights_only=True)
    end = torch.load(verified(source, 'model.pt'), map_location='cuda', weights_only=True)
    groups, _ = local.local_groups(end, mid, body, dev, booth.size)
    outside = groups['all_local']
    body_ids = body.tolist()
    fields = previous.APPEARANCE
    changed = {k: int((mid[k][body] != end[k][body]).reshape(len(body), -1).any(1).sum()) for k in fields}
    rows, walls = [], []
    cases = [('midpoint', mid), ('endpoint', end)]
    cases.append(('body', local.restore_rows(end, mid, body_ids, fields)))
    cases.append(('surround', local.restore_rows(end, mid, outside)))
    cases.append(('both', local.restore_rows(cases[-1][1], mid, body_ids, fields)))
    for label, model in cases:
        identity = {'seed': seed, 'arm': arm, 'swap': label}
        text = protected.text_measure(model, dev, booth.size, folder/'swaps'/label)
        rows.extend({**identity, **r} for r in text)
        walls.extend({**identity, **r} for r in wall.measure(model))
        print(f'Swap {seed} {arm} {label}: {sum(r["ocr_exact"] for r in text)}/4', flush=True)
    freeze(folder/'swap_rows.json', {'body_appearance_changed_rows': changed, 'surround_groups': groups,
           'midpoint_sha256': sha(folder/'model.pt'), 'endpoint_sha256': sha(source/'model.pt')})
    return rows, walls


def text_run():
    out = OUTPUT/'text'
    booth, photos, protocol, recipe, dev, wall, holdout = setup(out, 'text')
    freeze(out/'protected_protocol.json', {'runner': sha(Path(__file__)), 'prior_recipe': recipe,
           'final_update': 550, 'swapped_fields': list(previous.APPEARANCE), 'restore_updates': 0})
    events = replay.tight.schedule_events
    records, wall_records, proofs = [], [], {}
    for seed in protocol['seeds']:
        start, schedule, right, region, _ = inputs(seed, recipe, holdout)
        for arm in replay.ARMS:
            folder = out/f'seed{seed}'/arm
            source = previous.OUTPUT/'text'/f'seed{seed}'/arm
            with patch.object(replay.tight, 'schedule_events', side_effect=lambda *args: islice(events(*args), 550)):
                previous.run(folder, seed, arm, 'text', start, schedule, booth, photos, protocol,
                             right, region, dev, wall, {}, recipe['bounds_8bit'])
            seen = read_csv(verified(folder, 'updates.csv'))
            old = read_csv(verified(source, 'updates.csv'))
            body = right[:protected.BODY_ROWS]
            require(len(seen) == 550 and timeline(seen) == timeline(old[:550]), 'Midpoint schedule mismatch')
            before, after = [
                [r for r in read_csv(verified(root, 'body_trace.csv')) if r['count'] == '550']
                for root in (source, folder)]
            keys = ('frame', 'ocr_raw', 'ocr_exact', 'render_sha256')
            require(len(before) == 4 and timeline(before, keys[:3]) == timeline(after, keys[:3]),
                    'Midpoint recognition failed to reproduce')
            proofs[f'{seed}/{arm}'] = {'matching_render_hashes': sum(a['render_sha256'] == b['render_sha256']
                                        for a, b in zip(before, after)), 'model_sha256': sha(folder/'model.pt')}
            rows, walls = swap(seed, arm, source, folder, body, booth, dev, wall)
            records.extend(rows)
            wall_records.extend(walls)
    csv_rows(out/'swaps.csv', records)
    csv_rows(out/'swap_wall.csv', wall_records)
    freeze(out/'verification.json', {'prefixes': proofs, 'swaps_sha256': sha(out/'swaps.csv'),
           'wall_sha256': sha(out/'swap_wall.csv')})


def wall_run(weight):
    out = OUTPUT/f'wall_{weight:g}'
    booth, photos, protocol, recipe, dev, wall, holdout = setup(out, 'wall')
    path = out/'protected_protocol.json'
    driver = sha(Path(__file__))
    frozen_driver = read(path)['runner'] if path.exists() else driver
    freeze(path, {'runner': frozen_driver, 'prior_recipe': recipe, 'wall_weight': weight, 'seeds': [71, 101]})
    comparison, summaries, proofs = [], [], {}
    for seed in (71, 101):
        start, schedule, right, region, frames = inputs(seed, recipe, holdout)
        masks = previous.masks(booth, frames)
        require(set(wall.views) <= set(masks), 'Wall development cameras missing from shared views')
        weighted_orders = []
        for arm in replay.ARMS:
            folder = out/f'seed{seed}'/arm
            reference = BASE/f'seed{seed}'/arm
            with patch.object(previous, 'WALL_WEIGHT', weight):
                previous.run(folder, seed, arm, 'wall', start, schedule, booth, photos, protocol,
                             right, region, dev, wall, masks, [])
            protected.verify_training(seed, arm, folder, start, schedule, protocol, right[:protected.BODY_ROWS].cpu())
            observed = read_csv(verified(folder, 'updates.csv'))
            prior = read_csv(verified(reference, 'updates.csv'))
            require(timeline(observed) == timeline(prior), 'Different reference arm timeline')
            emphasized = [r for r in observed if r['wall_emphasized'] == '1']
            require(emphasized == [r for r in observed if r['role'] == 'core_original' and int(r['frame']) in frames],
                    'Wall weight applied outside selected shared views')
            weighted_orders.append(timeline(emphasized))
            keys = ('wall_psnr_db', 'off_panel_psnr_db')
            measurements = [{r['frame']: r for r in read_csv(verified(root, 'wall_trace.csv')) if r['count'] == '1100'}
                            for root in (reference, folder)]
            require(all(set(scores) == set(map(str, wall.views)) for scores in measurements), 'Missing wall view')
            for frame, old in measurements[0].items():
                new = measurements[1][frame]
                comparison.append({'weight': weight, 'seed': seed, 'arm': arm, 'frame': frame,
                                   **{f'{k}_{part}': float(row[k]) for k in keys
                                      for part, row in (('baseline', old), ('weighted', new))},
                                   **{f'{k}_delta': float(new[k])-float(old[k]) for k in keys}})
            summaries.extend(previous.summarize(folder, seed, arm))
            proofs[f'{seed}/{arm}'] = {'weighted_core_steps': len(emphasized), 'model_sha256': sha(folder/'model.pt')}
        require(weighted_orders[0] == weighted_orders[1], 'Wall weights differ between matched arms')
    csv_rows(out/'development.csv', summaries)
    csv_rows(out/'wall_comparison.csv', comparison)
    means = {arm: float(np.mean([r['wall_psnr_db_delta'] for r in comparison if r['arm'] == arm]))
             for arm in replay.ARMS}
    freeze(out/'development_gate.json', {'passes': all(x > 0 for x in means.values()),
           'mean_wall_delta_db_by_arm': means, 'measurements_sha256': sha(out/'wall_comparison.csv'),
           'verifier_sha256': driver, 'runs': proofs})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('text', 'wall'))
    parser.add_argument('--weight', type=float, choices=(.25, .5))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.mode == 'text':
        text_run()
    else:
        require(args.weight is not None, 'Wall run requires a candidate weight')
        wall_run(args.weight)
