"""Fit the Stage 5 ridge on Newscan and test once on the independent gallery."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import sys

import measure_split_or_rescan_stage5_features as measure
from prepare_split_or_rescan_exposure import OUTPUT as GALLERY_SCAN
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_panel_reserve import OUTPUT as GALLERY_START
from run_split_or_rescan_stage5_matrix import CASES
import run_split_or_rescan_stage5 as policy


ROOT = policy.ROOT
BOOTH_RESULT = ROOT / 'stage5_booth_matrix_20261201'
GALLERY_RESULT = ROOT / 'stage5_gallery_matrix_20261201'
ROOMS = {'booth': (BOOTH_RESULT, ('left', 'right')), 'gallery': (GALLERY_RESULT, ('tombs', 'mummy'))}


def feature_specs():
    booth = measure.read(measure.BOOTH / 'input_freeze.json')['panels']
    gallery = measure.read(GALLERY_SCAN / 'preparation.json')['panels']
    for side, panel in booth.items():
        yield ('matched', 'booth', side, measure.BOOTH, measure.BOOTH,
               panel['quads_world']['line'], panel['roles']['fit'], 'body_line')
    for name, panel in gallery.items():
        yield ('matched', 'gallery', name, GALLERY_SCAN, GALLERY_START,
               panel['title_world'], panel['fit'], 'title')


def feature_prefix(run, seed):
    if run == measure.BOOTH:
        return ORIGINAL_PREFIX(run, seed)
    parent = run / f'seed{seed}/reserved'
    path = parent / 'state.pt'
    expected = measure.read(parent / 'receipt.json')['state_sha256']
    if measure.digest(path) != expected:
        raise ValueError(f'Changed pre-action checkpoint {path}')
    return parent, path, expected


ORIGINAL_PREFIX = measure.prefix


def features(path):
    with patch.object(measure, 'specs', feature_specs), patch.object(measure, 'prefix', feature_prefix), \
            patch.object(sys, 'argv', [str(Path(measure.__file__)), '--output', str(path)]):
        measure.main()


def read_matrix(session):
    folder, names = ROOMS[session]
    verification = policy.read(folder / 'verification.json')['sha256']
    for file in ('per_seed.csv', 'room_pairs.csv', 'text_scores.csv'):
        if policy.sha(folder / file) != verification[file]:
            raise ValueError(f'Changed matrix metric {folder / file}')
    records = policy.unique(policy.rows(folder / 'per_seed.csv'), 'seed', 'case')
    labels = []
    for seed in map(str, sorted(policy.SEEDS)):
        base = records[seed, 'AA']
        for case in CASES:
            row = records[seed, case]
            arm_dir = folder / f'seed{seed}' / case
            if policy.sha(arm_dir / 'receipt.json') != verification[f'seed{seed}/{case}/receipt.json']:
                raise ValueError(f'Changed receipt {arm_dir}')
            receipt = policy.read(arm_dir / 'receipt.json')
            capture = receipt.get('capture', receipt)
            side = 0 if case[1] == 'A' else 1
            selected = names[side:side+1] if case != 'AA' else names
            for name in selected:
                arm = case[names.index(name)]
                labels.append(policy.label(
                    'matched', session, name, seed, arm, int(row[f'{name}_exact']), int(base[f'{name}_exact']),
                    2, float(row[f'{name}_cer']),
                    (float(row['room_mean_delta_db']), float(row['room_worst_delta_db']), row['room_pass'] == 'True'),
                    120064, 16 if arm in 'BD' else 0, 2 if arm in 'CDE' else 0,
                    float(row['seconds']), float(capture.get('archive_seconds', 0.))))
    return labels, records


def gallery_choices(out, model, feature_rows):
    gallery = [r for r in feature_rows if r['session'] == 'gallery']
    panel_profiles = {}
    for name in ROOMS['gallery'][1]:
        rows = [r for r in gallery if r['artifact'] == name]
        if {r['seed'] for r in rows} != policy.SEEDS or len(rows) != len(policy.SEEDS):
            raise ValueError(f'Missing pre-action gallery features for {name}')
        panel_profiles[name] = {
            field: mean(r[field] for r in rows) if all(r[field] is not None for r in rows) else None
            for field in (*policy.FULL, 'best_width_fraction')
        }
    forecasts, eligible, raw, limits = [], {}, {}, []
    names = ROOMS['gallery'][1]
    earlier = min(names, key=lambda panel: panel_profiles[panel]['best_width_fraction'])

    def case(name, arm):
        return arm + 'A' if name == names[0] else 'A' + arm

    for name, profile in panel_profiles.items():
        predictions, domain = policy.predict(model, profile)
        safe = policy.gained(predictions, model, domain)
        for arm, gain in predictions.items():
            forecasts.append({'panel': name, 'case': case(name, arm), 'prediction': gain, 'in_domain': domain})
            if gain >= policy.MIN_GAIN:
                raw[case(name, arm)] = gain
            if arm in safe:
                eligible[case(name, arm)] = safe[arm]
        limits.append({'panel': name, 'in_domain': domain})
    choices = {'native': 'AA', 'fixed_split': case(earlier, 'B'), 'fixed_targeted': case(earlier, 'C'),
               'fixed_combined': case(earlier, 'D'), 'fixed_wide': case(earlier, 'E'),
               'frequency_rule': case(earlier, policy.optical_rule(panel_profiles[earlier])),
               'ridge_raw': max(raw, key=raw.get, default='AA'), 'ridge_guarded': max(eligible, key=eligible.get, default='AA')}
    freeze(out / 'frozen_transfer.json', {'training_room': 'Newscan booth', 'test_room': 'Ancient Tombs gallery',
           'ridge': model, 'choices': choices, 'gallery_calibration': limits, 'predictions': forecasts,
           'runner_sha256': policy.sha(Path(__file__)), 'ridge_implementation_sha256': policy.sha(Path(policy.__file__)),
           'features_sha256': policy.sha(out / 'features.json'),
           'booth_labels_sha256': policy.sha(BOOTH_RESULT / 'per_seed.csv')})
    return choices, forecasts


def transfer(out):
    packet = policy.read(out / 'features.json')
    for filename, digest in packet['input_sha256'].items():
        if policy.sha(Path(filename)) != digest:
            raise ValueError(f'Changed pre-action feature input {filename}')
    labels, _ = read_matrix('booth')
    model = policy.ridge(policy.join_features(labels, packet['features']))
    choices, forecasts = gallery_choices(out, model, packet['features'])
    test, records = read_matrix('gallery')
    names = ROOMS['gallery'][1]
    cases = {}
    base_total = sum(int(records[str(seed), 'AA'][f'{p}_exact']) for seed in policy.SEEDS for p in names)
    for case in CASES:
        observed = [records[str(seed), case] for seed in sorted(policy.SEEDS)]
        valid = all(r['room_pass'] == 'True' and r['time_pass'] == 'True' for r in observed)
        count = sum(int(r[f'{p}_exact']) for r in observed for p in names)
        cases[case] = {'case': case, 'exact': count, 'exact_gain': count - base_total,
                       'room_and_time_pass': valid, 'guarded_exact_gain': count - base_total if valid else 0,
                       'worst_room_view_db': min(float(r['room_worst_delta_db']) for r in observed)}
    cases_ranked = [c for c in cases.values() if c['room_and_time_pass']]
    oracle = max(cases_ranked, key=lambda row: row['exact_gain'])['case']
    fixed = {f'best_fixed_{arm}_measured': max(
        [r for r in cases_ranked if r['case'] == 'AA' or arm in r['case']], key=lambda row: row['exact_gain'])['case']
        for arm in 'BCDE'}
    scores = [{'policy': p, **cases[c]} for p, c in {**choices, **fixed, 'measured_oracle': oracle}.items()]
    expected = {r['case']: r['prediction'] for r in forecasts}
    actual = policy.join_features(test, packet['features'])
    errors = [{'panel': r['artifact'], 'case': c, 'predicted_gain': v, 'actual_gain': r['gain'][c[names.index(r['artifact'])]]}
              for r in actual for c, v in expected.items() if c[names.index(r['artifact'])] in policy.RIDGE_ACTIONS]
    policy.table(out / 'gallery_policy.csv', scores)
    policy.table(out / 'gallery_cases.csv', list(cases.values()))
    policy.table(out / 'gallery_prediction_errors.csv', errors)
    policy.table(out / 'matched_labels.csv', labels + test)
    policy.write(out / 'decision.json', {
        'training_rooms': 1, 'test_rooms': 1, 'training_panels': model['train_units'],
        'stage5_frozen_transfer_executed': True, 'formal_stage5_complete': False, 'stage6_ready': False,
        'reason': 'One independent training room cannot support the existing multiple-room positive-evidence rule.',
        'gallery_base_exact': base_total, 'gallery_eligible_cases': [r['case'] for r in cases_ranked],
        'gallery_oracle': oracle, 'gallery_oracle_exact_gain': cases[oracle]['exact_gain'],
        'best_measured_fixed': fixed,
        'gallery_ridge_raw': cases[choices['ridge_raw']], 'gallery_ridge_guarded': cases[choices['ridge_guarded']],
        'gallery_mae_by_action': {arm: mean(abs(r['predicted_gain'] - r['actual_gain']) for r in errors if arm in r['case'])
                                 for arm in policy.RIDGE_ACTIONS},
        'gallery_outcome_sha256': policy.sha(GALLERY_RESULT / 'per_seed.csv')})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('phase', choices=['features', 'transfer'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == 'features':
        features(args.output / 'features.json')
    else:
        transfer(args.output)
