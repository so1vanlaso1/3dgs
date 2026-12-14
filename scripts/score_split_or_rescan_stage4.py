"""Verify Stage 4 receipts and aggregate paired effects within each detail."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import OUTPUT as STAGE3, csv_rows
from run_split_or_rescan_stage4 import CONDITIONS, CORE, HORIZONS, OUTPUT as SYNTHETIC, SEEDS
from run_split_or_rescan_stage4_booth import OUTPUT as BOOTH
from run_split_or_rescan_stage4_tombs import OUTPUT as TOMBS_PAIRED
from score_split_or_rescan_stage3 import CONTRASTS, read_csv
from split_or_rescan_room import BOARD, TEXT_BOXES


OUTPUT = SYNTHETIC.with_name('stage4_mechanisms_20261130')
EXPERIMENT_CONTRASTS = {**CONTRASTS, 'G-F': {'G': 1, 'F': -1}, 'B-H': {'B': 1, 'H': -1},
                        'B-C': {'B': 1, 'C': -1}, 'C_sharp-C': {'C_sharp': 1, 'C': -1}}
QUALITY = {'recognition': 'ocr_exact', 'negative_cer': 'cer', 'ssim': 'ssim',
           'psnr_db': 'psnr_db', 'stroke_f1': 'stroke_edge_error'}


def mean(values):
    return float(np.mean(list(values)))


def qualified_rows(rows):
    return [row for row in rows if not row.get('failure_reason')]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def synthetic_results(root):
    frozen = read(root / 'protocol.json')
    check(read(root / 'positive_control.json')['passed'], 'S4 gate')
    scene = root / 'scene'
    check(sha(scene / 'board.png') == frozen['source_board_sha256'], 'board texture hash')
    samples = {}
    for view in frozen['views']:
        name = f'{view["role"]}_{view["name"]}'
        check(sha(scene / f'{name}.png') == view['rgb_sha256'] and sha(scene / f'{name}_mask.png') == view['mask_sha256'], name)
        samples[(view['role'], view['name'])] = view
    for role, name in samples:
        if role != 'initial_high':
            continue
        high = samples[(role, name)]
        low = samples[('initial_low', name)]
        scaled = np.asarray(high['gsplat_intrinsics'])
        scaled[:2] /= 4
        check(low['pose'] == high['pose'] and np.array_equal(scaled, low['gsplat_intrinsics']), name)
        reference = cv2.imread(str(scene / f'initial_high_{name}.png'))
        low_rgb = cv2.imread(str(scene / f'initial_low_{name}.png'))
        check(np.array_equal(cv2.resize(reference, tuple(low['size']), interpolation=cv2.INTER_AREA), low_rgb), name)

    scores, room, budgets, failures, supports = [], [], [], [], []
    for prefix_file in sorted(root.glob('*/prefix.json')):
        prefix = read(prefix_file)
        case = prefix['case']
        name, seed = case['name'], case['seed']
        folder = prefix_file.parent
        instance = {'dataset': 'synthetic', 'condition': name, 'seed': seed}
        check(sha(folder / 'before_event.pt') == prefix['checkpoint_sha256'], f'{folder} checkpoint')
        with np.load(folder / 'allocation.npz') as frozen_alloc:
            alloc = dict(frozen_alloc)
        check(len(alloc['eligible']) > len(alloc['native']) == case['slots'], f'{folder} binding slots')
        check(not set(alloc['native']) & set(alloc['pool']), f'{folder} eligible unselected target pool')
        has_board_support = (alloc['total'] >= 1.) & (alloc['responsibility'] >= .01)
        ranked_path = folder / 'B/receipt.json'
        ranked = read(ranked_path) if ranked_path.exists() else None
        if ranked:
            added = np.asarray(ranked['added'], dtype=int)
            removed = np.asarray(ranked['displaced'], dtype=int)
            supported_added, supported_removed = int(has_board_support[added].sum()), int(has_board_support[removed].sum())
            mass_delta = float(alloc['mass'][added].sum() - alloc['mass'][removed].sum())
        else:
            supported_added, supported_removed, mass_delta = '', '', ''
        supports.append({**instance, 'factor': case['factor'], 'initial_board_gaussians': case['board_count'],
                         'effective_contributors_initial': prefix['initial_support']['effective_board_contributors'],
                         'effective_contributors_fork': prefix['fork_support']['effective_board_contributors'],
                         'pool_k8': prefix['pool_k8'], 'pool_k4': prefix['pool_k4'], 'eligible': prefix['growth']['eligible'],
                         'native_board_supported': int(has_board_support[alloc['native']].sum()),
                         'B_added_board_supported': supported_added, 'B_removed_board_supported': supported_removed,
                         'B_added_minus_removed_board_weight_pixels': mass_delta,
                         'k4_k8_top_dose_overlap': prefix['top_rank_overlap_at_25_percent']})
        receipts = {}
        for arm_folder in sorted(path for path in folder.iterdir() if path.is_dir()):
            arm = arm_folder.name
            base = {**instance, 'arm': arm}
            if (arm_folder / 'failure.json').exists():
                failures.append({**base, 'reason': read(arm_folder / 'failure.json')['reason']})
                continue
            check((arm_folder / 'receipt.json').is_file(), f'Incomplete synthetic arm {arm_folder}')
            receipt = read(arm_folder / 'receipt.json')
            receipts[arm] = receipt
            spec = receipt['branch']
            expected_slots = 0 if spec['operator'] == 'fixed' else case['slots']
            expected_swaps = round(case['slots'] * spec['fraction']) if spec['operator'] in ('ranked', 'random') else 0
            expected_photos = spec['horizon'] * spec['photo_percent'] // 100 if spec['photo'] else 0
            exposures = receipt['exposures']
            observed_photos = sum(count for role, count in exposures.items() if not role.startswith('initial'))
            check(sum(exposures.values()) == spec['horizon'] and observed_photos == expected_photos, f'{arm_folder} matched doses')
            if expected_photos:
                check(exposures[f'{spec["photo"]}0'] == exposures[f'{spec["photo"]}1'] == expected_photos // 2, f'{arm_folder} photo balance')
            check(receipt['updates'] == spec['horizon'] and receipt['counts']['split'] == expected_slots
                  and receipt['final_gaussians'] == frozen['initial_count'] + expected_slots
                  and not receipt['counts']['duplicated'] and not receipt['counts']['pruned'], f'{arm_folder} population balance')
            added = receipt['added']
            check(len(added) == len(set(added)) == expected_swaps and set(added).issubset(alloc['pool'])
                  and receipt['displaced'] == alloc['displacement'][:expected_swaps].tolist(), f'{arm_folder} swap accounting')
            if spec['operator'] == 'ranked':
                check(added == alloc['pool'][:expected_swaps].tolist(), f'{arm_folder} ranked order')
            if spec['operator'] == 'random':
                sampled = np.random.default_rng(receipt['random_pool_seed']).choice(alloc['pool'], expected_swaps, replace=False)
                check(added == sampled.tolist(), f'{arm_folder} random dose')
            lines = read_csv(arm_folder / 'detail.csv')
            rooms = read_csv(arm_folder / 'room.csv')
            milestones = [step for step in HORIZONS if step <= spec['horizon']]
            check(len(lines) == len(milestones) * 6 and len(rooms) == len(milestones) * 3, f'{arm_folder} cohort')
            check({(int(row['horizon']), row['view'], int(row['detail'])) for row in lines}
                  == {(step, view, detail) for step in milestones for view in ('s0', 's1') for detail in range(3)},
                  f'{arm_folder} matched views and details')
            for row in lines:
                suffix = f'{row["view"]}_detail{row["detail"]}.png'
                check(sha(arm_folder / f'{int(row["horizon"]):04}_{suffix}') == row['render_sha256']
                      and sha(scene / suffix) == row['reference_sha256'], f'{arm_folder} crop hashes')
                scores.append({**base, **row})
            room.extend({**base, **row, 'frame': row['view']} for row in rooms)
            budgets.append({**base, 'updates': receipt['updates'], 'initial_updates': receipt['updates'] - observed_photos,
                            'photo_updates': observed_photos, 'unique_photos': 2 if observed_photos else 0,
                            'splits': expected_slots, 'redirected_slots': expected_swaps,
                            'final_gaussians': receipt['final_gaussians'], 'wall_seconds': receipt['wall_seconds'],
                            'peak_vram_bytes': receipt['peak_vram_allocated_bytes'],
                            'final_effective_board_contributors': receipt['after_support']['effective_board_contributors']})
        if name in CONDITIONS:
            for branch in CORE:
                check(branch.name in receipts or (folder / branch.name / 'failure.json').is_file(), f'{folder} missing {branch.name}')
        for subset in ('ABFGH', 'CD'):
            check(len({receipts[a]['order_sha256'] for a in subset if a in receipts}) <= 1, f'{folder} matched camera streams {subset}')
    check({(r['condition'], r['seed']) for r in supports if r['condition'] in CONDITIONS}
          == {(name, seed) for seed in SEEDS for name in CONDITIONS}, 'Complete three-seed synthetic grid')
    # A/A_replay use two independent restorations of the same S3 checkpoint and camera stream.
    replay = root / 'S3_43'
    checks = []
    replay_rows = [{(int(row['horizon']), row['view'], int(row['detail'])): row
                    for row in read_csv(replay / arm / 'detail.csv')} for arm in ('A', 'A_replay')]
    for horizon in HORIZONS[:-1]:
        for view in ('s0', 's1'):
            for detail in range(3):
                name = f'{horizon:04}_{view}_detail{detail}.png'
                first = cv2.imread(str(replay / 'A' / name), cv2.IMREAD_GRAYSCALE)
                second = cv2.imread(str(replay / 'A_replay' / name), cv2.IMREAD_GRAYSCALE)
                difference = np.abs(first.astype(np.int16) - second)
                original_score, repeated_score = (row[horizon, view, detail] for row in replay_rows)
                checks.append({'horizon': horizon, 'view': view, 'detail': detail,
                               'maximum_gray_error': int(difference.max()), 'mean_gray_error': float(difference.mean()),
                               'ocr_string_agrees': original_score['ocr_raw'] == repeated_score['ocr_raw'],
                               'exact_ocr_agrees': original_score['ocr_exact'] == repeated_score['ocr_exact'],
                               'absolute_ssim_delta': abs(float(original_score['ssim']) - float(repeated_score['ssim'])),
                               'absolute_psnr_delta_db': abs(float(original_score['psnr_db']) - float(repeated_score['psnr_db']))})
    original = read(replay / 'A/receipt.json')
    repeat = read(replay / 'A_replay/receipt.json')
    check(original['order_sha256'] == repeat['order_sha256'], 'Synthetic replay schedule')
    return scores, room, budgets, failures, supports, checks


def booth_results(root):
    protocol = read(root / 'protocol.json')
    check(set(read(root / 'complete.json')['finished_seeds']) == set(SEEDS), 'booth seeds complete')
    check(sha(STAGE3 / 'verification.json') == protocol['source_stage3_verification_sha256'], 'reused Stage 3 receipt')
    heldout = set(read(STAGE3 / 'protocol.json')['scoring']['heldout_room_ids'])
    scores, room, budgets, failures = [], [], [], []
    for seed in SEEDS:
        seed_folder = root / f'seed{seed}'
        instance = {'dataset': 'real', 'condition': 'english_poster', 'seed': seed}
        with np.load(seed_folder / 'allocation.npz') as item:
            alloc = dict(item)
        receipts = {}
        for arm in (*'ABCDEFGH', 'C_sharp'):
            base = {**instance, 'arm': arm}
            existing = seed == 43 and arm in 'ABCDE'
            folder = (STAGE3 if existing else seed_folder) / arm
            if (folder / 'failure.json').exists():
                failures.append({**base, 'reason': read(folder / 'failure.json')['reason']})
                continue
            receipt = read(folder / 'receipt.json')
            receipts[arm] = receipt
            detail_rows = (row for row in read_csv(STAGE3 / 'line_scores.csv')
                           if row['arm'] == arm and row['horizon'].isdecimal()) if existing else read_csv(folder / 'detail.csv')
            detail_rows = list(detail_rows)
            check({int(row['horizon']) for row in detail_rows} == {0, 100, 500, 1000} and len(detail_rows) == 4,
                  f'{folder} booth horizon coverage')
            for row in detail_rows:
                path = folder / f'crop_{int(row["horizon"]):04}.png'
                source = row.get('reference_crop_sha256', row.get('reference_sha256'))
                check(sha(path) == row['render_sha256'] and source == protocol['crop_source_sha256'], f'{folder} crop hashes')
                scores.append({**base, **row, 'seed': seed, 'detail': '0', 'view': '3376'})
            rooms = [row for row in read_csv(STAGE3 / 'room_scores.csv') if row['arm'] == arm] if existing else read_csv(folder / 'room.csv')
            check(len(rooms) == protocol['heldout_count'] and {int(row['frame']) for row in rooms} == heldout,
                  f'{folder} held-out cohort')
            room.extend({**base, **row, 'seed': seed, 'horizon': '1000', 'off_target_psnr': row['off_target_psnr_db']} for row in rooms)
            growth = receipt['growth']
            expected_slots = 0 if arm in 'FG' else 64
            count = sum(entry['updates'] for entry in receipt['exposures'])
            extras = [entry for entry in receipt['exposures'] if entry['role'] != 'initial']
            desired_extras = 100 if arm in ('C', 'D', 'E', 'C_sharp') else 0
            check(count == 1000 and sum(x['updates'] for x in extras) == desired_extras
                  and all(x['updates'] == 50 for x in extras), f'{folder} exposure balance')
            check(growth['after'] == 120000 + expected_slots and growth['split'] == expected_slots
                  and not growth['pruned'] and not growth['duplicated'], f'{folder} population')
            if not existing:
                expected_swaps = 16 if arm in 'BDH' else 0
                check(len(receipt['added']) == expected_swaps and len(set(receipt['added'])) == expected_swaps
                      and set(receipt['added']).issubset(alloc['pool'])
                      and receipt['displaced'] == alloc['displaced'][:expected_swaps].tolist(), f'{folder} swap balance')
                if arm == 'H':
                    sample = np.random.default_rng(receipt['h_seed']).choice(alloc['pool'], expected_swaps, replace=False)
                    check(sample.tolist() == receipt['added'], f'{folder} H pool replay')
                if arm == 'C_sharp':
                    check(sorted(entry['frame'] for entry in extras) == [912, 976], f'{folder} sharp diagnostic package')
            budgets.append({**base, 'updates': count, 'initial_updates': count - desired_extras, 'photo_updates': desired_extras,
                            'unique_photos': len(extras), 'splits': expected_slots, 'redirected_slots': 16 if arm in 'BDH' else 0,
                            'final_gaussians': growth['after'], 'wall_seconds': receipt['wall_seconds'],
                            'peak_vram_bytes': receipt['peak_vram_allocated_bytes'], 'final_effective_board_contributors': ''})
        check(len({receipts[a]['camera_order_sha256'] for a in 'ABFGH' if a in receipts}) == 1, f'Booth seed {seed} matched streams')
        check(len({receipts[a]['camera_order_sha256'] for a in 'CD' if a in receipts}) == 1, f'Booth seed {seed} matched photos')
    return scores, room, budgets, failures


def tombs_results(root):
    protocol = read(root / 'protocol.json')
    complete = read(root / 'complete.json')
    check(set(complete['seeds']) == set(SEEDS) and set(complete['arms']) == set('ABCDE'), 'Ancient Tombs matched grid')
    heldout = set(protocol['heldout'])
    references = {frame: sha(root / f'source_{frame:06}.png') for frame in protocol['role_frames']['score']}
    scores, room, budgets, failures = [], [], [], []
    for seed in SEEDS:
        folder = root / f'seed{seed}'
        prefix = read(folder / 'prefix.json')
        with np.load(folder / 'allocation.npz') as data:
            allocation = dict(data)
        instance = {'dataset': 'real', 'condition': 'ancient_tombs', 'seed': seed}
        receipts = {}
        for arm in 'ABCDE':
            base = {**instance, 'arm': arm}
            path = folder / arm
            if (path / 'failure.json').exists():
                failures.append({**base, 'reason': read(path / 'failure.json')['reason']})
                continue
            receipt = read(path / 'receipt.json')
            receipts[arm] = receipt
            check(receipt['source_checkpoint_sha256'] == prefix['checkpoint_sha256'], f'{path} matched prefix')
            check(receipt['growth']['after'] == 120064 and receipt['growth']['split'] == 64 and
                  not receipt['growth']['pruned'] and not receipt['growth']['duplicated'], f'{path} matched population')
            extras = [entry for entry in receipt['exposures'] if entry['role'] != 'initial']
            expected = 100 if arm in 'CDE' else 0
            check(sum(row['updates'] for row in receipt['exposures']) == 1000
                  and sum(row['updates'] for row in extras) == expected and all(row['updates'] == 50 for row in extras),
                  f'{path} matched exposure counts')
            if expected:
                group = 'wide' if arm == 'E' else 'targeted'
                check(sorted(row['frame'] for row in extras) == sorted(protocol['role_frames'][group]), f'{path} photo package')
            if arm in 'BD':
                check(receipt['added'] == allocation['pool'][:16].tolist()
                      and receipt['displaced'] == allocation['displaced'].tolist(), f'{path} rank allocation')
            else:
                check(not receipt['added'] and not receipt['displaced'], f'{path} native split selection')
            detail_rows = read_csv(path / 'detail.csv')
            check(len(detail_rows) == 8 and {(int(row['horizon']), int(row['frame'])) for row in detail_rows}
                  == {(step, frame) for step in (0, 100, 500, 1000) for frame in references}, f'{path} score views')
            for row in detail_rows:
                frame, horizon = int(row['frame']), int(row['horizon'])
                check(row['reference_crop_sha256'] == references[frame]
                      and sha(path / f'{horizon:04}_{frame:06}.png') == row['render_sha256'], f'{path} crop integrity')
                scores.append({**base, **row, 'view': str(frame), 'detail': '0'})
            rooms = read_csv(path / 'room.csv')
            check({int(row['frame']) for row in rooms} == heldout and len(rooms) == len(heldout), f'{path} room holdout')
            room.extend({**base, **row, 'horizon': '1000', 'off_target_psnr': row['off_target_psnr_db']} for row in rooms)
            budgets.append({**base, 'updates': 1000, 'initial_updates': 1000 - expected, 'photo_updates': expected,
                            'unique_photos': len(extras), 'splits': 64, 'redirected_slots': 16 if arm in 'BD' else 0,
                            'final_gaussians': 120064, 'wall_seconds': receipt['wall_seconds'],
                            'peak_vram_bytes': receipt['peak_vram_allocated_bytes'], 'final_effective_board_contributors': ''})
        for arm_group in ('AB', 'CD'):
            check(len({receipts[arm]['camera_order_sha256'] for arm in arm_group if arm in receipts}) == 1,
                  f'Tombs {seed} camera streams {arm_group}')
    return scores, room, budgets, failures


def qualities(rows):
    results = {}
    for name, field in QUALITY.items():
        vals = [float(row[field]) for row in rows if row[field] != '']
        if vals:
            results[name] = 1 - mean(vals) if name == 'stroke_f1' else -mean(vals) if name == 'negative_cer' else mean(vals)
    return results


def effects(scores, budgets):
    details = defaultdict(list)
    cost = {(row['dataset'], row['condition'], row['seed'], row['arm']): row for row in budgets}
    for row in qualified_rows(scores):
        details[row['dataset'], row['condition'], int(row['seed']), int(row['detail']), int(row['horizon'])].append(row)
    contrast_rows, paired, arm_rows = [], [], []
    for key, rows in sorted(details.items()):
        dataset, condition, seed, detail, horizon = key
        ids = {'dataset': dataset, 'condition': condition, 'seed': seed, 'detail': detail, 'horizon': horizon}
        by_arm = {arm: [row for row in rows if row['arm'] == arm] for arm in sorted({row['arm'] for row in rows})}
        means = {arm: qualities(items) for arm, items in by_arm.items()}
        pair = {**ids, 'reference_hashes': ' '.join(sorted({row.get('reference_crop_sha256', row.get('reference_sha256', ''))
                                                          for row in rows})),
                'pose_failure': '', 'captures': 'archived' if dataset == 'real' else 'synthetic'}
        for arm in 'ABCDEFGH':
            for metric in QUALITY:
                pair[f'{arm}_{metric}'] = means.get(arm, {}).get(metric, '')
            receipt = cost.get((dataset, condition, seed, arm), {})
            for resource in ('redirected_slots', 'unique_photos', 'wall_seconds', 'peak_vram_bytes'):
                pair[f'{arm}_{resource}'] = receipt.get(resource, '')
        for arm, metrics in means.items():
            arm_rows.append({**ids, 'arm': arm, 'views': len(by_arm[arm]), **{field: metrics.get(field, '') for field in QUALITY}})
        for contrast, terms in EXPERIMENT_CONTRASTS.items():
            common = sorted(set.intersection(*(set(row['view'] for row in by_arm.get(arm, [])) for arm in terms)))
            used = {arm: qualities([row for row in by_arm.get(arm, []) if row['view'] in common]) for arm in terms}
            for metric in QUALITY:
                value = sum(weight * used[arm][metric] for arm, weight in terms.items()) if all(metric in used[arm] for arm in terms) else ''
                pair[f'{contrast}_{metric}'] = value
                if value != '':
                    contrast_rows.append({**ids, 'contrast': contrast, 'metric': metric, 'signed_gain': value, 'paired_views': len(common)})
        if horizon == 1000:
            paired.append(pair)
    return contrast_rows, paired, arm_rows


def aggregate_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        for metric in QUALITY:
            if row[metric] != '':
                groups[row['dataset'], row['condition'], row['arm'], row['horizon'], metric].append(row[metric])
    return [{'dataset': dataset, 'condition': condition, 'arm': arm, 'horizon': horizon, 'metric': metric,
             'mean': mean(values), 'min': min(values), 'max': max(values), 'detail_seed_rows': len(values)}
            for (dataset, condition, arm, horizon, metric), values in sorted(groups.items())]


def room_effects(room):
    baseline = {(row['dataset'], row['condition'], row['seed'], row['horizon'], row['frame']): float(row['off_target_psnr'])
                for row in room if row['arm'] == 'A' and row['off_target_psnr'] != ''}
    out = []
    for row in room:
        key = (row['dataset'], row['condition'], row['seed'], row['horizon'], row['frame'])
        if key in baseline and row['off_target_psnr'] != '':
            out.append({'dataset': row['dataset'], 'condition': row['condition'], 'seed': row['seed'], 'horizon': row['horizon'],
                        'frame': row['frame'], 'arm': row['arm'], 'off_target_psnr': row['off_target_psnr'],
                        'off_target_delta_db': float(row['off_target_psnr']) - baseline[key]})
    return out


def display_ceiling(condition, scores, room, budgets, widest):
    # One physical decision unit, with seeds aggregated before choosing any action.
    limits = {'max_photos': 2, 'max_redirected_slots': 16, 'max_gaussians': 120064,
              'max_seconds_on_current_gpu': 120., 'min_mean_room_change_db': -.10, 'min_view_change_db': -.5}
    eligible, measured = {}, {}
    native_by_seed = {row['seed']: row['recognition'] for row in scores if row['condition'] == condition
                      and row['arm'] == 'A' and row['horizon'] == 1000}
    for arm in 'ABCDE':
        endpoints = [row for row in scores if row['condition'] == condition and row['arm'] == arm and row['horizon'] == 1000]
        cuts = [row['off_target_delta_db'] for row in room if row['condition'] == condition and row['arm'] == arm and row['horizon'] == '1000']
        costs = [row for row in budgets if row['condition'] == condition and row['arm'] == arm]
        if not endpoints or not cuts:
            continue
        gain = [row['recognition'] - native_by_seed[row['seed']] for row in endpoints]
        measured[arm] = {'exact': mean(row['recognition'] for row in endpoints), 'ssim': mean(row['ssim'] for row in endpoints),
                         'exact_gain_by_seed': gain, 'exact_gain_count': sum(value > 0 for value in gain),
                         'exact_tie_count': sum(value == 0 for value in gain), 'exact_harm_count': sum(value < 0 for value in gain),
                         'worst_wall_seconds': max(row['wall_seconds'] for row in costs),
                         'mean_room_delta_db': mean(cuts), 'worst_room_delta_db': min(cuts),
                         'harms_over_point1_db': sum(x < -.1 for x in cuts), 'scored_seed_views': len(cuts),
                         'paired_seeds': len(endpoints), 'max_unique_photos': max(row['unique_photos'] for row in costs),
                         'max_redirected_slots': max(row['redirected_slots'] for row in costs),
                         'max_population': max(row['final_gaussians'] for row in costs)}
        result = measured[arm]
        if (result['paired_seeds'] == len(SEEDS) and result['max_unique_photos'] <= limits['max_photos']
                and result['max_population'] <= limits['max_gaussians'] and result['max_redirected_slots'] <= limits['max_redirected_slots']
                and result['worst_wall_seconds'] <= limits['max_seconds_on_current_gpu']
                and result['mean_room_delta_db'] >= limits['min_mean_room_change_db']
                and result['worst_room_delta_db'] >= limits['min_view_change_db']):
            eligible[arm] = result
    check('A' in eligible, f'{condition} continuation baseline feasibility')
    best = max(eligible, key=lambda arm: (eligible[arm]['exact'], -eligible[arm]['max_unique_photos'], -eligible[arm]['max_redirected_slots']))
    coverage_choice = 'C' if widest < 2.0 else 'B'
    fallback = coverage_choice if coverage_choice in eligible else 'A'
    return {'status': 'single-panel retrospective bound', 'limits': limits, 'physical_decision_units': 1,
            'shared_cost_outside_bound': 'pre-fork reconstruction, archive processing and pose validation; actual acquisition time unavailable',
            'measurements': measured, 'feasible_arms': list(eligible), 'best_exact_arm_with_minimum_intervention_tiebreak': best,
            'best_exact_share': eligible[best]['exact'], 'exact_ties': [a for a in eligible if eligible[a]['exact'] == eligible[best]['exact']],
            'coverage_only_nomination': coverage_choice, 'coverage_fallback_for_room_gate': fallback,
            'best_qualified_constant_rule': best, 'best_versus_coverage_exact_headroom': eligible[best]['exact'] - eligible[fallback]['exact'],
            'max_supported_initial_stroke_px': widest, 'joint_multi_artifact_room_replay': 'pending independent qualified artifacts',
            'prospective_capture_budget_comparison': 'unmeasured'}


def two_display_ceiling(ceilings):
    common = {}
    for arm in 'ABCDE':
        actions = {name: arm if arm in values['feasible_arms'] else 'A' for name, values in ceilings.items()}
        common[arm] = {'mean_exact': mean(ceilings[name]['measurements'][action]['exact'] for name, action in actions.items()),
                       'actions': actions}
    winners = {name: values['best_exact_arm_with_minimum_intervention_tiebreak'] for name, values in ceilings.items()}
    average_best = mean(ceilings[name]['measurements'][arm]['exact'] for name, arm in winners.items())
    coverage = mean(values['measurements'][values['coverage_fallback_for_room_gate']]['exact'] for values in ceilings.values())
    best = max(common, key=lambda arm: common[arm]['mean_exact'])
    return {'status': 'two archived display decisions with the same per-display constraints', 'oracle_actions': winners,
            'oracle_average_exact': average_best, 'coverage_only_with_fallback_average_exact': coverage,
            'mean_absolute_headroom_over_coverage': average_best - coverage,
            'best_development_constant_rule': best, 'mean_absolute_headroom_over_best_constant': average_best - common[best]['mean_exact'],
            'constants_with_fallback': common, 'display_bounds': ceilings,
            'joint_room_replay': 'pending a shared room with multiple qualified actions', 'capture_pass_minutes': 'unmeasured'}


def advancement_thresholds(contrast_rows):
    replay = read_csv(STAGE3 / 'replay_checks.csv')
    replay_deltas = [abs(float(row['ssim_difference'])) for row in replay if row.get('ssim_difference')]
    real_gains = defaultdict(list)
    for row in contrast_rows:
        if row['dataset'] == 'real' and row['horizon'] == 1000 and row['contrast'] == 'B-C' and row['metric'] == 'ssim':
            real_gains[row['condition']].append(row['signed_gain'])
    replay_limit = 2 * max(replay_deltas, default=.001)
    variability = {condition: {'paired_seeds': len(values), 'within_artifact_sd': float(np.std(values, ddof=1))}
                   for condition, values in real_gains.items() if len(values) > 1}
    largest_sd = max((x['within_artifact_sd'] for x in variability.values()), default=0.)
    return {'recognition_gain': 'At least one additional exact reference line for an artifact, '
                                'with the gain in at least two of three paired seeds on the common score views.',
            'secondary_b_vs_c_ssim_floor': max(.02, replay_limit, largest_sd),
            'twice_largest_verified_replay_ssim_gap': replay_limit,
            'paired_b_minus_c_seed_variability': variability,
            'room_preservation': 'No more than 0.10 dB average loss and no view losing more than 0.50 dB '
                                 'on the matched panel-excluded room score.',
            'threshold_status': 'Pilot-derived development thresholds for the next artifact round'}


def contact(path, rows, width, height, sharp=False, arms='ABCDEFGH'):
    labels = ['Reference', *arms]
    if sharp:
        labels.append('C sharp')
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 18)
    canvas = Image.new('RGB', (120 + len(labels) * (width + 8), 48 + len(rows) * (height + 10)), '#202830')
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(labels):
        draw.text((124 + (width + 8) * col, 8), label, fill='white', font=font)
    for i, (label, files) in enumerate(rows):
        y = 40 + i * (height + 10)
        draw.text((8, y + 4), label, fill='white', font=font)
        for col, file in enumerate(files):
            if file.is_file():
                with Image.open(file) as im:
                    tile = im.convert('RGB')
                    tile.thumbnail((width, height), Image.Resampling.LANCZOS)
                    canvas.paste(tile, (120 + (width + 8) * col + (width - tile.width) // 2, y))
    canvas.save(path)


def synthetic_chart(output, arms):
    from matplotlib import pyplot as plt

    conditions = ('S1', 'S2', 'S3', 'S4')
    labels = ('S1  High / restricted', 'S2  Low / generous', 'S3  Low / restricted', 'S4  High / generous')
    metrics = ('recognition', 'ssim')
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.8), layout='constrained')
    for ax, metric, title in zip(axes, metrics, ('Exact OCR count', 'Mean text SSIM')):
        series = [[row[metric] for row in arms if row['dataset'] == 'synthetic' and row['condition'] == name
                   and row['horizon'] == 1000 and row['arm'] == arm and row['recognition'] != '']
                  for name in conditions for arm in 'ABCDEFGH']
        values = np.asarray([mean(group) if group else np.nan for group in series]).reshape(4, 8)
        heat = ax.imshow(values, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        ax.set(xticks=range(8), xticklabels=list('ABCDEFGH'), yticks=range(4),
               yticklabels=labels if metric == 'recognition' else conditions, xlabel='Arm', title=title)
        ax.tick_params(axis='both', length=0)
        for i, j in np.ndindex(values.shape):
            value = values[i, j]
            label = 'NA' if np.isnan(value) else f'{round(value * 12)}/12' if metric == 'recognition' else f'{value:.3f}'
            ax.text(j, i, label, ha='center', va='center', fontsize=9, color='white' if value > .64 else '#192637')
        heat.set_interpolation('nearest')
    fig.suptitle('Synthetic text after 1,000 continuation updates', fontweight='bold')
    fig.savefig(output / 'synthetic_endpoints.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic', type=Path, default=SYNTHETIC)
    parser.add_argument('--booth', type=Path, default=BOOTH)
    parser.add_argument('--tombs', type=Path, default=BOOTH.with_name('stage4_tombs_candidate_20261130'))
    parser.add_argument('--tombs-paired', type=Path, default=TOMBS_PAIRED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    syn_score, syn_rooms, syn_cost, syn_fails, supports, replay = synthetic_results(args.synthetic)
    real_score, real_rooms, real_cost, real_fails = booth_results(args.booth)
    second_paired = (args.tombs_paired / 'complete.json').exists()
    if second_paired:
        additional_score, additional_room, additional_cost, additional_fails = tombs_results(args.tombs_paired)
        real_score.extend(additional_score)
        real_rooms.extend(additional_room)
        real_cost.extend(additional_cost)
        real_fails.extend(additional_fails)
    budgets = syn_cost + real_cost
    contrasts, endpoints, arms = effects(syn_score + real_score, budgets)
    room = room_effects(syn_rooms + real_rooms)
    initial = qualified_rows(read_csv(args.booth / 'initial_readability.csv'))
    booth_width = max(float(row['median_projected_stroke_px']) for row in initial)
    ceiling = display_ceiling('english_poster', arms, room, budgets, booth_width)
    if second_paired:
        metric_audit = args.booth / 'archive_screen/metric_flow_expanded/screen.csv'
        if not metric_audit.exists():
            metric_audit = BOOTH / 'archive_screen/metric_flow_expanded/screen.csv'
        anchor = next(row for row in read_csv(metric_audit) if row['frame'] == '1864')
        tombs_width = float(anchor['title_stroke_px'])
        second = display_ceiling('ancient_tombs', arms, room, budgets, tombs_width)
        write(output / 'two_display_oracle.json', two_display_ceiling({'english_poster': ceiling, 'ancient_tombs': second}))
    for file, rows in {'paired_details.csv': endpoints, 'paired_contrasts.csv': contrasts, 'arm_details.csv': arms,
                       'aggregate.csv': aggregate_rows(arms), 'room_deltas.csv': room, 'budgets.csv': budgets,
                       'contributor_support.csv': supports, 'synthetic_replay.csv': replay}.items():
        csv_rows(output / file, rows)
    tombs_path = args.tombs / 'native_control/receipt.json'
    tombs = read(tombs_path) if tombs_path.exists() else None
    second_artifact = 'A second physical artifact has no paired intervention outcomes'
    if tombs and not tombs['title_weak_at_end']:
        second_artifact = 'The second archive title reached exact OCR in native continuation and did not qualify as a weak detail'
    failures = syn_fails + real_fails
    if not second_paired:
        failures.append({'dataset': 'real', 'condition': 'second_artifact', 'seed': '', 'arm': '', 'reason': second_artifact})
    failures.append({'dataset': 'real', 'condition': 'joint_room', 'seed': '', 'arm': '',
                     'reason': 'The independent artifacts come from different archived captures; joint room actions and prospective capture costs are unmeasured'})
    csv_rows(output / 'failure_ledger.csv', failures)
    write(output / 'single_display_oracle.json', ceiling)
    write(output / 'development_thresholds.json', advancement_thresholds(contrasts))
    synthetic_chart(output, arms)
    synthetic_contact = []
    for name in CONDITIONS:
        for detail in (0, 1, 2):
            crop = f's0_detail{detail}.png'
            synthetic_contact.append((f'{name} ' + ('motifs' if detail == 2 else f'line {detail + 1}'),
                                      [args.synthetic / 'scene' / crop] + [args.synthetic / f'{name}_43' / arm / f'1000_{crop}'
                                                                          for arm in 'ABCDEFGH']))
    # The motif crop has a different aspect; fit all rows inside the common contact cell.
    contact(output / 'synthetic_seed43.png', synthetic_contact, 169, 32)
    real_contact = [(f'Seed {seed}', [STAGE3 / 'source_crop.png'] + [
        ((STAGE3 / arm) if seed == 43 and arm in 'ABCDE' else args.booth / f'seed{seed}' / arm) / 'crop_1000.png'
        for arm in (*'ABCDEFGH', 'C_sharp')]) for seed in SEEDS]
    contact(output / 'booth_crops.png', real_contact, 220, 20, sharp=True)
    if second_paired:
        for seed in SEEDS:
            rows = [(f'View {frame}', [args.tombs_paired / f'source_{frame:06}.png'] + [
                args.tombs_paired / f'seed{seed}' / arm / f'1000_{frame:06}.png' for arm in 'ABCDE'])
                    for frame in (7800, 7980)]
            contact(output / f'tombs_seed{seed}.png', rows, 180, 24, arms='ABCDE')
    protocol = read(args.synthetic / 'protocol.json')
    texture = cv2.imread(str(args.synthetic / 'scene/board.png'), cv2.IMREAD_GRAYSCALE)
    resolution_rows = []
    for i, (x0, y0, x1, y1) in enumerate(TEXT_BOXES):
        binary = (texture[y0:y1, x0:x1] < 100).astype(np.uint8)
        distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        skeleton = (distance == cv2.dilate(distance, np.ones((3, 3), np.uint8))) & (distance > 0)
        width = 2 * float(np.median(distance[skeleton]))
        for view in protocol['views']:
            resolution_rows.append({'detail': i, 'view': view['name'], 'role': view['role'],
                                    'canonical_ridge_width_texture_px': width,
                                    'projected_ridge_width_px_at_board_scale': width * view['board_width_px'] / BOARD[0]})
    csv_rows(output / 'synthetic_sampling.csv', resolution_rows)
    files = sorted(path for path in output.iterdir() if path.is_file() and path.name not in ('verification.json', 'README.md')
                   and path.suffix != '.log')
    write(output / 'verification.json', {'synthetic_grid_verified': True, 'booth_receipts_verified': True,
                                         'synthetic_completed_branches': len(syn_cost),
                                         'booth_completed_branches': sum(row['condition'] == 'english_poster' for row in real_cost),
                                         'tombs_completed_branches': sum(row['condition'] == 'ancient_tombs' for row in real_cost),
                                         'staged_scores': len(syn_score) + len(real_score), 'paired_contrasts': len(contrasts),
                                         'synthetic_replay_max_gray_error': max(row['maximum_gray_error'] for row in replay),
                                         'synthetic_replay_mean_gray_error': max(row['mean_gray_error'] for row in replay),
                                         'synthetic_replay_max_abs_ssim_delta': max(row['absolute_ssim_delta'] for row in replay),
                                         'synthetic_replay_all_exact_ocr_agree': all(row['exact_ocr_agrees'] for row in replay),
                                         'independent_real_artifacts_with_paired_arms': 2 if second_paired else 1,
                                         'second_artifact_native_control_sha256': sha(tombs_path) if tombs else None,
                                         'payload_sha256': {path.name: sha(path) for path in files}})
    print(f'Verified {len(syn_cost)} synthetic and {len(real_cost)} real branches, {len(contrasts)} paired metric contrasts.')


if __name__ == '__main__':
    main()
