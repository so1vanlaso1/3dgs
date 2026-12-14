"""Verify joint-room receipts and compare room-preserving policy outcomes."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import cv2
import numpy as np

from iphone_rescan_alignment import NativeFrames
from prepare_split_or_rescan_joint import OUTPUT
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_stage3 import read_csv


METRICS = {'ocr_exact': 1, 'cer': -1, 'ssim': 1, 'psnr_db': 1, 'stroke_edge_error': -1}
SIGNED = {'B-A': {'B': 1, 'A': -1}, 'D-C': {'D': 1, 'C': -1}, 'C-A': {'C': 1, 'A': -1},
          'D-B': {'D': 1, 'B': -1}, 'B-C': {'B': 1, 'C': -1}, 'C-E': {'C': 1, 'E': -1},
          'D-B-C+A': {'D': 1, 'B': -1, 'C': -1, 'A': 1}}


def load_branch(folder, root, protocol, setup, seed, case):
    receipt = read(folder / 'receipt.json')
    run = folder.parent
    prefix = read(run / 'prefix.json')
    if (receipt['seed'] != seed or receipt['case'] != case or receipt['checkpoint_sha256'] != prefix['checkpoint_sha256']
            or receipt['detail_sha256'] != sha(folder / 'detail.csv') or receipt['room_sha256'] != sha(folder / 'room.csv')
            or receipt['updates'] != protocol['updates'] or receipt['growth']['after'] != protocol['final_gaussians']
            or receipt['growth']['split'] != protocol['event_slots'] or receipt['growth']['pruned'] != 0):
        raise ValueError(f'Malformed shared run receipt for {seed}/{case}')
    with np.load(run / 'allocation.npz') as item:
        native, eligible = set(item['native'].tolist()), set(item['eligible'].tolist())
    added = set(sum(receipt['added'].values(), []))
    dropped = set(receipt['displaced'])
    if len(added) != len(dropped) or not added <= eligible - native or not dropped <= native:
        raise ValueError(f'Invalid shared slot accounting for {seed}/{case}')
    capture = receipt['capture']
    if (len(added) > protocol['global_splits_redirected_max'] or len(capture['accepted_frames']) > protocol['max_accepted_photos']
            or capture['passes'] > protocol['max_passes'] or capture['archive_seconds'] > protocol['archive_pass_seconds_max']):
        raise ValueError(f'Exceeded a structural room budget: {seed}/{case}')
    observed_photos = Counter({r['frame']: r['updates'] for r in receipt['exposures'] if r['role'] != 'initial'})
    schedule = np.load(run / 'sequence.npy')
    order = hashlib.sha256()
    expected_exposures = Counter()
    for horizon in range(1, protocol['updates'] + 1):
        step = receipt['growth']['step'] + horizon
        role, frame = 'initial', int(schedule[step])
        if capture['accepted_frames'] and horizon % 10 == 0:
            role = f"{capture['artifact']}/{capture['role']}"
            frame = capture['accepted_frames'][(horizon // 10 - 1) % 2]
        expected_exposures[role, frame] += 1
        order.update(f'{step},{role},{frame}\n'.encode())
    if (observed_photos != Counter(dict.fromkeys(capture['accepted_frames'], 50))
            or sum(r['updates'] for r in receipt['exposures']) != receipt['updates']
            or expected_exposures != Counter({(r['role'], r['frame']): r['updates'] for r in receipt['exposures']})
            or order.hexdigest() != receipt['camera_order_sha256']
            or not all(r['frame'] in setup['fit'] for r in receipt['exposures'] if r['role'] == 'initial')):
        raise ValueError(f'Camera schedule contamination for {seed}/{case}')
    detail = read_csv(folder / 'detail.csv')
    ends = {}
    for name in protocol['panels_in_case_order']:
        expected = set(setup['panels'][name]['roles']['score'])
        rows = [r for r in detail if r['artifact'] == name]
        if {(int(r['frame']), int(r['horizon'])) for r in rows} != {(f, t) for f in expected for t in (0, 100, 500, 1000)} or len(rows) != 8:
            raise ValueError(f'Unmatched scoring references for {seed}/{case}/{name}')
        for r in rows:
            frame = int(r['frame'])
            if (sha(folder / f'{int(r["horizon"]):04}_{frame:06}.png') != r['render_sha256']
                    or sha(root / 'references' / f'{name}_{frame:06}.png') != r['reference_crop_sha256']):
                raise ValueError(f'Changed rendered or reference pixels: {seed}/{case}/{name}/{frame}')
        ends[name] = [r for r in rows if int(r['horizon']) == 1000]
    room = {int(r['frame']): r for r in read_csv(folder / 'room.csv')}
    if set(room) != set(setup['room_holdout']):
        raise ValueError(f'Unmatched gallery viewpoints at {seed}/{case}')
    for frame, record in room.items():
        if record['preview_sha256'] and sha(folder / f'room_{frame:06}.jpg') != record['preview_sha256']:
            raise ValueError(f'Changed room preview for {seed}/{case}/{frame}')
    return receipt, ends, room


def metric(rows, name):
    return float(np.mean([float(row[name]) for row in rows]))


def contacts(out, setup, names, cases):
    for name in names:
        frames = setup['panels'][name]['roles']['score']
        for seed in (43, 71, 101):
            tiles = [('Source', [out / 'references' / f'{name}_{f:06}.png' for f in frames])]
            tiles.extend((case, [out / f'seed{seed}' / case / f'1000_{f:06}.png' for f in frames]) for case in cases)
            sheet = np.full((106 * len(tiles), 1410, 3), 30, np.uint8)
            for row, (label, paths) in enumerate(tiles):
                y = row * 106
                cv2.putText(sheet, label, (10, y + 51), cv2.FONT_HERSHEY_SIMPLEX, .6, (245, 245, 245), 1, cv2.LINE_AA)
                for index, path in enumerate(paths):
                    if path.is_file():
                        tile = cv2.imread(str(path), cv2.IMREAD_COLOR)
                        x = 105 + 645 * index
                        sheet[y + 8:y + 8 + tile.shape[0], x:x + tile.shape[1]] = tile
                        cv2.putText(sheet, str(frames[index]), (x, y + 100), cv2.FONT_HERSHEY_SIMPLEX, .45, (225, 225, 225), 1, cv2.LINE_AA)
            cv2.imwrite(str(out / f'{name}_seed{seed}_contact.jpg'), sheet)


def room_contact(out):
    native = NativeFrames(out / 'dataset_audit', (1920, 1440))
    frames = (1832, 8580, 11390, 13525, 19630)
    labels = ('Source', 'AA native', 'CA targeted Tombs', 'CB targeted Tombs and Mummy splits')
    for seed in (43, 71, 101):
        sheet = np.full((len(frames) * 370 + 36, 4 * 275, 3), 30, np.uint8)
        for index, label in enumerate(labels):
            cv2.putText(sheet, label, (9 + index * 275, 22), cv2.FONT_HERSHEY_SIMPLEX, .44, (235, 235, 235), 1, cv2.LINE_AA)
        for index, frame in enumerate(frames):
            ref = cv2.cvtColor(native[frame], cv2.COLOR_RGB2BGR)
            paths = [out / f'seed{seed}' / case / f'room_{frame:06}.jpg' for case in ('AA', 'CA', 'CB')]
            rendered = [cv2.imread(str(p)) if p.is_file() else None for p in paths]
            y = index * 370 + 36
            cv2.putText(sheet, str(frame), (9, y + 364), cv2.FONT_HERSHEY_SIMPLEX, .43, (235, 235, 235), 1, cv2.LINE_AA)
            for col, rgb in enumerate([ref, *rendered]):
                if rgb is not None:
                    tile = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
                    x = 9 + col * 275
                    sheet[y:y + 348, x:x + 261] = cv2.resize(tile, (261, 348), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f'gallery_seed{seed}_contact.jpg'), sheet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output
    setup, protocol, done = [read(out / f'{name}.json') for name in ('preparation', 'protocol', 'complete')]
    if (sha(out / 'protocol.json') != done['protocol_sha256'] or sha(out / 'preparation.json') != protocol['preparation_sha256']
            or protocol['cases'] != done['cases'] or protocol['seeds'] != done['seeds']):
        raise ValueError('The completed execution does not match the frozen protocol')
    names, seeds, cases = protocol['panels_in_case_order'], protocol['seeds'], protocol['cases']
    runs, failures = {}, []
    eligibility = []
    for seed in seeds:
        if sha(out / f'seed{seed}/before_event.pt') != read(out / f'seed{seed}/prefix.json')['checkpoint_sha256']:
            raise ValueError(f'Changed source checkpoint for {seed}')
        with np.load(out / f'seed{seed}/allocation.npz') as a:
            native = a['native']
            outside = np.logical_and.reduce([a[f'{name}_resp8'][native] < .01 for name in names])
            for name in names:
                eligibility.append({'seed': seed, 'artifact': name, 'eligible_for_native_slots': len(a['eligible']),
                                    'native_slots_outside_both_panels': int(outside.sum()),
                                    'eligible_unselected_target': len(a[f'{name}_pool8']),
                                    'top16_k4_k8_overlap': len(set(a[f'{name}_pool8'][:16]) & set(a[f'{name}_pool4'][:16]))})
        for case in cases:
            folder = out / f'seed{seed}' / case
            if (folder / 'failure.json').is_file():
                failures.append(read(folder / 'failure.json'))
            else:
                runs[seed, case] = load_branch(folder, out, protocol, setup, seed, case)
    scores, room_deltas, details = [], [], []
    for (seed, case), (receipt, artifact, room) in runs.items():
        baseline = runs[seed, 'AA'][2]
        ds = []
        for frame, row in room.items():
            original = baseline[frame]
            if row['mask_sha256'] != original['mask_sha256'] or row['valid_pixels'] != original['valid_pixels']:
                raise ValueError(f'Changed room-preservation mask at {seed}/{case}/{frame}')
            delta = float(row['off_target_psnr_db']) - float(original['off_target_psnr_db'])
            ds.append(delta)
            room_deltas.append({'seed': seed, 'case': case, 'frame': frame, 'delta_db': delta, **row})
        mean, worst = float(np.mean(ds)), min(ds)
        scores.append({'seed': seed, 'case': case, 'exact_total': sum(int(r['ocr_exact']) for rows in artifact.values() for r in rows),
                       **{f'{name}_exact': sum(int(r['ocr_exact']) for r in artifact[name]) for name in names},
                       **{f'{name}_ssim': metric(artifact[name], 'ssim') for name in names},
                       'mean_cer': float(np.mean([metric(rows, 'cer') for rows in artifact.values()])),
                       'room_mean_delta_db': mean, 'room_worst_delta_db': worst,
                       'room_views_below_minus_point1': sum(x < -.1 for x in ds),
                       'room_pass': mean >= -protocol['room_mean_loss_db_max'] and worst >= -protocol['room_view_loss_db_max'],
                       'wall_pass': receipt['wall_cap_pass'], 'wall_seconds': receipt['wall_seconds'],
                       'archive_pass_seconds': receipt['capture']['archive_seconds'], 'archived_window_frames': receipt['capture']['window_frame_count'],
                       'accepted_photos': len(receipt['capture']['accepted_frames']), 'passes': receipt['capture']['passes'],
                       'redirected_slots': len(receipt['displaced']), 'final_gaussians': receipt['growth']['after'],
                       'peak_allocated_bytes': receipt['peak_allocated_bytes'], 'peak_reserved_bytes': receipt['peak_reserved_bytes']})
        details.extend({'seed': seed, 'case': case, **row} for rows in artifact.values() for row in rows)
    summaries = []
    for case in cases:
        rows = [row for row in scores if row['case'] == case]
        summaries.append({'case': case, 'completed_seeds': len(rows),
                          'feasible_all_seeds': len(rows) == len(seeds) and all(r['room_pass'] and r['wall_pass'] for r in rows),
                          'exact_total': sum(r['exact_total'] for r in rows),
                          **{f'{name}_exact': sum(r[f'{name}_exact'] for r in rows) for name in names},
                          **{f'{name}_mean_ssim': metric(rows, f'{name}_ssim') if rows else None for name in names},
                          'mean_cer': metric(rows, 'mean_cer') if rows else None,
                          'mean_room_delta_db': metric(rows, 'room_mean_delta_db') if rows else None,
                          'worst_room_delta_db': min((r['room_worst_delta_db'] for r in rows), default=None),
                          'room_pass_seeds': sum(r['room_pass'] for r in rows), 'wall_pass_seeds': sum(r['wall_pass'] for r in rows)})
    feasible = {r['case']: r for r in summaries if r['feasible_all_seeds']}
    best = lambda keys: min((feasible[k] for k in keys if k in feasible), key=lambda r: (-r['exact_total'], r['mean_cer'], r['case']))
    priority = min(names, key=protocol['coverage_proxy'].__getitem__)
    fixed_case = 'CA' if priority == names[0] else 'AC'
    coverage_case = 'CB' if priority == names[0] else 'BC'
    fixed = feasible.get(fixed_case, feasible['AA'])
    coverage = feasible.get(coverage_case, fixed)
    best_photo = best(('AA', 'CA', 'AC', 'EA', 'AE'))
    best_mixed = best(('AA', 'BC', 'CB', 'BE', 'EB'))
    oracle = best(feasible)
    unguarded = {r['case']: r for r in summaries if r['completed_seeds'] == len(seeds)}
    unguarded_mixed = [unguarded[case] for case in ('BC', 'CB', 'BE', 'EB') if case in unguarded]
    unguarded_mixed.sort(key=lambda r: (-r['exact_total'], r['mean_cer'], r['case']))
    contrasts, verdicts, interactions = [], [], []
    for seed in seeds:
        for index, name in enumerate(names):
            key = lambda a: (seed, a + 'A' if index == 0 else 'A' + a)
            for label, terms in SIGNED.items():
                if all(key(a) in runs for a in terms):
                    contrasts.append({'seed': seed, 'artifact': name, 'contrast': label,
                                      **{m: direction * sum(weight * metric(runs[key(a)][1][name], m) for a, weight in terms.items())
                                         for m, direction in METRICS.items()}})
            base = runs[seed, 'AA'][1][name]
            for action in 'BCDE':
                if key(action) in runs:
                    gain = metric(runs[key(action)][1][name], 'ocr_exact') - metric(base, 'ocr_exact')
                    verdicts.append({'seed': seed, 'artifact': name, 'action': action, 'exact_rate_gain': gain,
                                     'result': 'win' if gain > 0 else 'harm' if gain < 0 else 'tie',
                                     'ssim_gain': metric(runs[key(action)][1][name], 'ssim') - metric(base, 'ssim')})
        for case in ('BB', 'BC', 'CB', 'BE', 'EB'):
            pairs = ((seed, case), (seed, case[0]+'A'), (seed, 'A'+case[1]), (seed, 'AA'))
            if all(pair in runs for pair in pairs):
                for name in names:
                    interactions.append({'seed': seed, 'artifact': name, 'case': case,
                                         'interaction': 'joint minus separate splits and photos plus native' if case != 'BB'
                                                        else 'joint half-dose splits compared with separate full-dose splits',
                                         **{m: direction * sum(weight * metric(runs[pair][1][name], m)
                                                               for pair, weight in zip(pairs, (1, -1, -1, 1))) for m, direction in METRICS.items()}})
    weak = {name: sum(metric(runs[seed, 'AA'][1][name], 'ocr_exact') < 1 for seed in seeds) for name in names}
    score_index = {(row['seed'], row['case']): row for row in scores}
    mixed_pair = {}
    for name in names:
        mixed_pair[name] = [score_index[seed, best_mixed['case']][f'{name}_exact']
                            - score_index[seed, best_photo['case']][f'{name}_exact'] for seed in seeds]
    total = 2 * len(seeds) * len(names)
    headroom = lambda a, b: 100 * (a['exact_total'] - b['exact_total']) / total
    decision = {'room_policy_score_denominator': total, 'physical_artifacts': len(names), 'shared_rooms': 1,
                'eligible_case_count': len(feasible), 'total_case_count': len(cases), 'coverage_priority': priority,
                'native': feasible['AA'], 'fixed_targeted_primary': fixed, 'coverage_mixed_primary': coverage,
                'best_fixed_photo_retrospective': best_photo, 'best_mixed_or_native_retrospective': best_mixed, 'oracle': oracle,
                'best_mixed_before_room_and_time_guard': unguarded_mixed[0] if unguarded_mixed else None,
                'oracle_headroom_over_best_fixed_photo_pp': headroom(oracle, best_photo),
                'oracle_headroom_over_coverage_pp': headroom(oracle, coverage),
                'best_mixed_vs_best_fixed_photo_pp': headroom(best_mixed, best_photo),
                'mixed_minus_best_fixed_exact_counts_by_panel_seed_order': mixed_pair,
                'mixed_gain_repeats_in_at_least_two_seeds': any(sum(change > 0 for change in changes) >= 2
                                                              for changes in mixed_pair.values()),
                'coverage_mixed_vs_fixed_targeted_pp': headroom(coverage, fixed), 'native_weak_seed_count': weak,
                'exact_initial_source_counts': {n: len(setup['panels'][n]['exact_fit']) for n in names},
                'coverage_primary_without_fallback': coverage_case, 'fixed_primary_without_fallback': fixed_case,
                'action_exact_wins_ties_harms': {n: dict(Counter(r['result'] for r in verdicts if r['action'] == n)) for n in 'BCDE'},
                'prospective_capture_minutes_measured': False}
    for name, rows in [('paired_runs', scores), ('paired_details', details), ('room_deltas', room_deltas), ('policies', summaries),
                       ('signed_effects', contrasts), ('wins_ties_harms', verdicts), ('joint_interactions', interactions)]:
        if rows:
            csv_rows(out / f'{name}.csv', rows)
    write(out / 'failures.json', failures)
    write(out / 'decision.json', decision)
    csv_rows(out / 'fork_eligibility.csv', eligibility)
    contacts(out, setup, names, ('AA', 'BA', 'AB', 'CA', 'AC', 'BC', 'CB', 'EA', 'AE'))
    room_contact(out)
    deliverables = ['preparation.json', 'complete.json', 'protocol.json', 'paired_runs.csv', 'paired_details.csv', 'room_deltas.csv',
                    'policies.csv', 'signed_effects.csv', 'wins_ties_harms.csv', 'joint_interactions.csv', 'fork_eligibility.csv',
                    'failures.json', 'decision.json']
    write(out / 'verification.json', {'completed_branches': len(runs), 'infeasible_branches': len(failures), 'joint_combinations': len(cases),
                                     'detail_endpoint_rows': len(details), 'room_seed_view_rows': len(room_deltas),
                                     'verified_four_crop_horizons': True, 'disjoint_fit_photos_and_score': True,
                                     'sha256': {f: sha(out / f) for f in deliverables if (out / f).is_file()}})
    print(decision)


if __name__ == '__main__':
    main()
