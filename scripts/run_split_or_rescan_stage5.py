"""Run the artifact-grouped Stage 5 development benchmark on verified archives."""

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
from math import ceil
from statistics import NormalDist, mean
import time

import numpy as np


ROOT = Path('results/split_or_rescan')
MECHANISMS = ROOT / 'stage4_mechanisms_20261130'
GALLERY = ROOT / 'stage4_joint_room_20261130'
BOOTH = ROOT / 'stage4_booth_joint_20261130'
FINAL = ROOT / 'stage4_booth_right_final_20261201'
SEEDS = {43, 71, 101}
ACTIONS = 'ABCDE'
RIDGE_ACTIONS = 'BCD'
FULL = ('stroke_px', 'visible_directions', 'sharpness', 'footprint_over_stroke',
        'large_weight_share', 'residual', 'absgrad', 'eligible_share')
FOREGROUND = 'foreground_weight_share'
STAGE5_COLUMNS = ('stroke_px', 'sharpness', 'residual', FOREGROUND)
STAGE5_ALPHA = 1.
STAGE5_Z_LIMIT = 2.
BUDGET = dict(gaussians=120064, redirected_slots=16, passes=1, photos=2,
              archive_seconds=4., action_seconds=180., room_mean_db=-.10, room_worst_db=-.50)
MIN_GAIN = .25


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def table(path, data):
    fields = list(dict.fromkeys(key for row in data for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(data)


def group(data, *keys):
    result = defaultdict(list)
    for row in data:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def unique(data, *keys):
    groups = group(data, *keys)
    if any(len(records) != 1 for records in groups.values()):
        raise ValueError(f'Duplicate records for {keys}')
    return {key: records[0] for key, records in groups.items()}


def verify(folder, key):
    manifest = folder / 'verification.json'
    files = read(manifest)[key]
    for name, expected in files.items():
        if sha(folder / name) != expected:
            raise ValueError(f'Changed Stage 4 payload: {folder / name}')
    return {manifest.as_posix(): sha(manifest), **{(folder / f).as_posix(): h for f, h in files.items()}}


def paired_room(data, key, expected):
    series = {}
    for identity, records in group(data, 'seed', key).items():
        frames = {r['frame'] for r in records}
        if len(records) != expected or len(frames) != expected:
            raise ValueError(f'Incomplete or duplicated room views: {identity}')
        delta = [float(r.get('delta_db', r.get('off_target_delta_db'))) for r in records]
        avg, worst = mean(delta), min(delta)
        series[identity] = (avg, worst, avg >= BUDGET['room_mean_db'] and worst >= BUDGET['room_worst_db'])
    if any(len({r['frame'] for r in records}) != expected for records in group(data, 'seed').values()):
        raise ValueError('Room arms must share the same score cameras')
    return series


def label(recipe, session, artifact, seed, arm, exact, baseline, count, cer, room,
          gaussians, slots, photos, seconds, archive):
    return dict(recipe=recipe, session=session, artifact=artifact, seed=int(seed), action=arm,
                exact=exact, native_exact=baseline, n_views=count, gain=(exact - baseline) / count,
                cer=cer, room_mean_delta_db=room[0], room_worst_delta_db=room[1], room_pass=room[2],
                gaussians=gaussians, redirected_slots=slots, photos=photos, archive_seconds=archive,
                action_seconds=seconds, time_pass=seconds is not None and seconds <= BUDGET['action_seconds'])


def load_isolated():
    pairs = [r for r in rows(MECHANISMS / 'paired_details.csv') if r['dataset'] == 'real' and r['horizon'] == '1000']
    budget = unique([r for r in rows(MECHANISMS / 'budgets.csv') if r['dataset'] == 'real'], 'condition', 'seed', 'arm')
    deltas = [r for r in rows(MECHANISMS / 'room_deltas.csv') if r['dataset'] == 'real' and r['horizon'] == '1000']
    output = []
    for (condition,), cohort in group(pairs, 'condition').items():
        session, artifact, n_room = {'ancient_tombs': ('gallery', 'tombs', 9),
                                     'english_poster': ('booth', 'left_body', 76)}[condition]
        if len(cohort) != 3 or {int(r['seed']) for r in cohort} != SEEDS:
            raise ValueError(f'Incomplete seed pairing: {condition}')
        guard = paired_room([r for r in deltas if r['condition'] == condition], 'arm', n_room)
        for row in cohort:
            seed = row['seed']
            count = len(row['reference_hashes'].split())
            for arm in ACTIONS:
                cost = budget[condition, seed, arm]
                if (int(cost['updates']), int(cost['photo_updates']), int(cost['redirected_slots']),
                    int(cost['unique_photos']), int(cost['final_gaussians'])) != (
                        1000, 100 if arm in 'CDE' else 0, 16 if arm in 'BD' else 0,
                        2 if arm in 'CDE' else 0, BUDGET['gaussians']):
                    raise ValueError(f'Unmatched isolated intervention dose: {condition}/{seed}/{arm}')
                output.append(label(
                    'isolated', session, artifact, seed, arm, round(float(row[f'{arm}_recognition']) * count),
                    round(float(row['A_recognition']) * count), count, -float(row[f'{arm}_negative_cer']),
                    guard[seed, arm], int(cost['final_gaussians']), int(cost['redirected_slots']),
                    int(cost['unique_photos']), float(cost['wall_seconds']), 0. if arm in 'AB' else None,
                ))
    return output


def load_gallery():
    scores = group(rows(GALLERY / 'paired_details.csv'), 'seed', 'case', 'artifact')
    run = rows(GALLERY / 'paired_runs.csv')
    protocol = read(GALLERY / 'protocol.json')
    room = paired_room(rows(GALLERY / 'room_deltas.csv'), 'case', 29)
    panels = protocol['panels_in_case_order']
    output, joint = [], []
    for record in run:
        seed, case = record['seed'], record['case']
        cost = (int(record['final_gaussians']), int(record['redirected_slots']), int(record['accepted_photos']),
                float(record['wall_seconds']) + float(record['archive_pass_seconds']), float(record['archive_pass_seconds']))
        guard = room[seed, case]
        if guard[2] != (record['room_pass'] == 'True'):
            raise ValueError('Gallery room guard changed')
        for idx, artifact in enumerate(panels):
            current = scores[seed, case, artifact]
            original = scores[seed, 'AA', artifact]
            reference = lambda rr: {(r['frame'], r['reference_crop_sha256']) for r in rr}
            if len(current) != 2 or len(original) != 2 or reference(current) != reference(original):
                raise ValueError('Gallery references changed between arms')
            item = label('joint_gallery', 'gallery', artifact, seed, case[idx],
                         sum(int(r['ocr_exact']) for r in current), sum(int(r['ocr_exact']) for r in original),
                         len(current), mean(float(r['cer']) for r in current), guard, *cost)
            joint.append(dict(case=case, **item))
            if case[1 - idx] == 'A':
                output.append(item)
    return output, joint, protocol


def final_booth():
    if not read(FINAL / 'decision.json')['stage5_gate_met']:
        raise ValueError('Missing passing booth qualification')
    protocol = read(FINAL / 'final_protocol.json')
    prior = ROOT / 'stage4_booth_right_combined_dev_20261201'
    for key, expected in protocol['endpoint_sha256'].items():
        seed, arm = key.split('/')
        if sha(prior / f'seed{seed}' / arm / 'model.pt') != expected:
            raise ValueError(f'Final booth endpoint changed: {key}')
    room = paired_room(rows(FINAL / 'room_pairs.csv'), 'arm', 76)
    text = group(rows(FINAL / 'heldout_text_pairs.csv'), 'seed', 'side', 'text')
    result = []
    for record in rows(FINAL / 'heldout_per_seed.csv'):
        seed = record['seed']
        for side in ('left', 'right'):
            a = int(record[f'{side}_line_orig_exact'])
            c = int(record[f'{side}_line_photo_exact'])
            body = text[seed, side, 'line']
            photo_exact = sum(int(r['exact']) for r in body)
            control_exact = photo_exact - sum(int(r['exact_gain']) for r in body)
            if len({r['frame'] for r in body}) != 2 or (len(body), control_exact, photo_exact) != (2, a, c):
                raise ValueError(f'Final booth text totals changed: {seed}/{side}')
            result.append(label('booth_right_refit', 'booth', f'{side}_body', seed,
                                'right_refit' if side == 'right' else 'spillover_from_right_refit',
                                c, a, 2, float(record['right_line_photo_cer']) if side == 'right' else None,
                                room[seed, 'photos'], protocol['gaussians'], 0, 2,
                                float(record['action_with_archive_s']), protocol['archive_seconds']))
    if any(not r['room_pass'] or not r['time_pass'] for r in result):
        raise ValueError('Booth qualification no longer reproduces')
    return result


def join_features(labels, features):
    lookup = unique(features, 'recipe', 'session', 'artifact', 'seed')
    result = []
    for identity, subset in group(labels, 'recipe', 'session', 'artifact').items():
        if {(r['seed'], r['action']) for r in subset} != set(itertools.product(SEEDS, ACTIONS)):
            raise ValueError(f'Incomplete action matrix: {identity}')
        feature_rows = [lookup[(*identity, seed)] for seed in sorted(SEEDS)]
        observed = {name: mean(r[name] for r in feature_rows) if all(r.get(name) is not None for r in feature_rows) else None
                    for name in (*FULL, FOREGROUND, 'best_width_fraction')}
        result.append(dict(zip(('recipe', 'session', 'artifact'), identity), features=observed,
                           costs={arm: [r for r in subset if r['action'] == arm] for arm in ACTIONS},
                           roi=feature_rows[0]['roi'], seeds=sorted(SEEDS),
                           feature_seconds=max(r['feature_seconds'] for r in feature_rows),
                           gain={arm: mean(r['gain'] for r in subset if r['action'] == arm) for arm in ACTIONS}))
    return result


def ridge(train, *, columns=None, actions=None, alpha=1., z_limit=None):
    # A physical detail gets equal weight even when it has multiple archived recipes.
    multiplicity = group(train, 'session', 'artifact')
    weight = np.array([1 / len(multiplicity[r['session'], r['artifact']]) for r in train])
    cols = [name for name in (columns or FULL) if all(r['features'].get(name) is not None for r in train)]
    x = np.array([[r['features'][name] for name in cols] for r in train], dtype=float)
    mu = np.average(x, axis=0, weights=weight)
    sd = np.sqrt(np.average((x - mu)**2, axis=0, weights=weight))
    valid = sd > 1e-9
    cols = [name for name, keep in zip(cols, valid) if keep]
    mu, sd = mu[valid], sd[valid]
    z = (x[:, valid] - mu) / sd
    if z_limit is not None:
        z = np.clip(z, -z_limit, z_limit)
    matrix = z.T @ (weight[:, None] * z) + alpha * np.eye(len(cols))
    arms = {}
    for arm in (actions or RIDGE_ACTIONS):
        y = np.array([r['gain'][arm] for r in train])
        intercept = float(np.average(y, weights=weight))
        coef = np.linalg.solve(matrix, z.T @ (weight * (y - intercept)))
        fit_error = float(np.max(np.abs(y - intercept - z @ coef)))
        arms[arm] = dict(intercept=intercept, weights=coef.tolist(), training_max_abs_error=fit_error,
                         positive_training_sessions=len({r['session'] for r in train if r['gain'][arm] > 0}))
    model = dict(columns=cols, center=mu.tolist(), scale=sd.tolist(), alpha=alpha, arms=arms,
                 train_sessions=sorted({r['session'] for r in train}), train_units=len(multiplicity))
    if z_limit is not None:
        model['z_limit'] = z_limit
    return model


def predict(model, features):
    values = [features.get(name) for name in model['columns']]
    if any(value is None for value in values):
        return {}, False
    z = (np.array(values) - model['center']) / model['scale']
    # One-group folds mostly have no varying predictors. Keep those predictions visible.
    in_domain = len(z) > 0 and bool(np.all(np.isfinite(z)) and np.all(np.abs(z) <= 3.))
    if 'z_limit' in model:
        limit = model['z_limit']
        in_domain = len(z) > 0 and bool(np.all(np.isfinite(z)) and np.linalg.norm(z) <= 6.)
        z = np.clip(z, -limit, limit)
    raw = {arm: float(np.clip(row['intercept'] + z @ row['weights'], -1., 1.))
           for arm, row in model['arms'].items()}
    return raw, in_domain


def feasible(option, feature_seconds=0.):
    """Check the proposed plan using pass IDs and pre-action budgets only."""
    captures = {}
    for capture in option['passes']:
        if capture['id'] in captures and captures[capture['id']] != capture:
            raise ValueError(f'Conflicting ledger entries for pass {capture["id"]}')
        captures[capture['id']] = capture
    return (option['pose_plan_feasible'] and option['gaussians'] <= BUDGET['gaussians']
            and option['slots'] <= BUDGET['redirected_slots'] and len(captures) <= BUDGET['passes']
            and sum(p['photos'] for p in captures.values()) <= BUDGET['photos']
            and sum(p['seconds'] for p in captures.values()) <= BUDGET['archive_seconds']
            and option['compute_seconds'] + feature_seconds + sum(p['seconds'] for p in captures.values())
            <= BUDGET['action_seconds'])


def take_options(options, gain, feature_seconds=0.):
    """Select one joint action plan. Charge a shared capture pass once per plan."""
    candidates = []
    for option in options:
        if not feasible(option, feature_seconds):
            continue
        actions = option['actions']
        expected = sum(gain.get((detail, arm), 0. if arm == 'A' else -np.inf) for detail, arm in actions.items())
        if expected <= 0:
            continue
        capture = sum({p['id']: p['seconds'] for p in option['passes']}.values())
        efficiency = expected / (capture / 60) if capture else float('inf')
        candidates.append((expected, efficiency, -option['slots'], -len(option['passes']), option['id']))
    if candidates:
        return max(candidates)[-1]
    return next(o['id'] for o in options if all(arm == 'A' for arm in o['actions'].values()))


def plan(name, actions, seconds=4., slots=None):
    photos = any(arm in 'CDE' for arm in actions.values())
    if slots is None:
        slots = 16 if any(arm in 'BD' for arm in actions.values()) else 0
    return dict(id=name, actions=actions, gaussians=120064, slots=slots, pose_plan_feasible=True,
                compute_seconds=175. if photos else (179. if slots else 0.),
                passes=[dict(id='planned_revisit', photos=2, seconds=seconds)] if photos else [])


def gained(raw, model, in_domain):
    if not in_domain or len(model['train_sessions']) < 2:
        return {}
    return {arm: gain for arm, gain in raw.items()
            if model['arms'][arm]['positive_training_sessions'] >= 2
            and gain - model['arms'][arm]['training_max_abs_error'] >= MIN_GAIN}


def optical_rule(features):
    # Simple decision boundary at two observed pixels per stroke on the fixed 960 px raster.
    width = features['stroke_px']
    widen = features['footprint_over_stroke']
    if width is None or widen is None:
        return 'A'
    if width < 2.:
        return 'C'
    return 'B' if widen > 1. else 'A'


def evaluate(data, feature_charge, scope):
    predictions, folds = [], {}
    sessions = {r['session'] for r in data}
    for session in sorted(sessions):
        train = [r for r in data if r['session'] != session]
        test = [r for r in data if r['session'] == session]
        if {(r['session'], r['artifact']) for r in train} & {(r['session'], r['artifact']) for r in test}:
            raise ValueError('Physical artifact leaked across development folds')
        model = ridge(train)
        folds[session] = model
        for row in test:
            artifact = row['artifact']
            raw, in_domain = predict(model, row['features'])
            options = [plan(arm, {artifact: arm}) for arm in 'ABCD']
            free = take_options(options, {(artifact, arm): val for arm, val in raw.items() if val >= MIN_GAIN},
                                feature_charge)
            safe = take_options(options, {(artifact, arm): val for arm, val in gained(raw, model, in_domain).items()},
                                feature_charge)
            measured = {
                'native': 'A', 'fixed_split': 'B', 'fixed_targeted': 'C', 'fixed_wide': 'E',
                'frequency_rule': optical_rule(row['features']), 'ridge_raw': free, 'ridge_fallback': safe,
            }
            valid = [arm for arm, values in row['costs'].items() if all(r['room_pass'] and r['time_pass'] for r in values)]
            oracle = max(valid, key=lambda arm: (row['gain'][arm], -ACTIONS.index(arm)))
            measured['room_oracle'] = oracle
            measured['fixed_targeted_offline_guard'] = 'C' if 'C' in valid else 'A'
            measured['fixed_wide_offline_guard'] = 'E' if 'E' in valid else 'A'
            for name, arm in measured.items():
                check = row['costs'][arm]
                raw_gain = row['gain'][arm]
                room_pass = all(r['room_pass'] and r['time_pass'] for r in check)
                predictions.append(dict(scope=scope, held_session=session, recipe=row['recipe'], artifact=artifact,
                                        roi=row['roi'], policy=name, choice=arm, raw_gain=raw_gain,
                                        room_pass=room_pass,
                                        guarded_gain=raw_gain if room_pass else 0.,
                                        archive_time_known=all(r['archive_seconds'] is not None for r in check),
                                        gain_prediction=raw.get(arm), pred_B=raw.get('B'), pred_C=raw.get('C'),
                                        pred_D=raw.get('D'), actual_B=row['gain']['B'], actual_C=row['gain']['C'],
                                        actual_D=row['gain']['D'], in_domain=in_domain,
                                        min_room_delta_db=min(r['room_worst_delta_db'] for r in check),
                                        oracle_regret=row['gain'][oracle] - (raw_gain if room_pass else 0.)))
    return predictions, folds


def compare_gallery(joint, profiles, fold, protocol, charge):
    panels = protocol['panels_in_case_order']
    options = []
    for (case,), values in group(joint, 'case').items():
        seconds = max(r['archive_seconds'] for r in values)
        options.append(plan(case, dict(zip(panels, case)), seconds, max(r['redirected_slots'] for r in values)))
    raw, safe = {}, {}
    for row in profiles:
        if row['recipe'] != 'joint_gallery':
            continue
        pred, domain = predict(fold, row['features'])
        raw.update({(row['artifact'], arm): value for arm, value in pred.items() if value >= MIN_GAIN})
        safe.update({(row['artifact'], arm): value for arm, value in gained(pred, fold, domain).items()})
    coverage = min(panels, key=protocol['coverage_proxy'].__getitem__)
    fixed_photo = ''.join('C' if panel == coverage else 'A' for panel in panels)
    fixed_mixed = ''.join('C' if panel == coverage else 'B' for panel in panels)
    measured = {}
    for (case,), values in group(joint, 'case').items():
        guard = all(r['room_pass'] and r['time_pass'] for r in values) and next(
            feasible(option, charge) for option in options if option['id'] == case)
        exact = sum(r['exact'] for r in values)
        measured[case] = dict(exact=exact, possible=sum(r['n_views'] for r in values), room_pass=guard,
                              worst_db=min(r['room_worst_delta_db'] for r in values))
    oracle = max((case for case in measured if measured[case]['room_pass']),
                 key=lambda case: (measured[case]['exact'], case == 'AA'))
    return [dict(policy=name, case=case, **measured[case]) for name, case in {
        'native': 'AA', 'fixed_coverage_photo': fixed_photo, 'fixed_coverage_mixed': fixed_mixed,
        'ridge_raw': take_options(options, raw, charge), 'ridge_fallback': take_options(options, safe, charge),
        'room_oracle': oracle,
    }.items()]


def summarize(policies):
    summary = []
    for (scope, policy), selected in group(policies, 'scope', 'policy').items():
        captures = group(selected, 'held_session')
        summary.append(dict(scope=scope, policy=policy, session_groups=len(captures), measured_units=len(selected),
                            mean_raw_gain=mean(mean(r['raw_gain'] for r in group_rows) for group_rows in captures.values()),
                            mean_room_guarded_gain=mean(mean(r['guarded_gain'] for r in group_rows) for group_rows in captures.values()),
                            room_failures=sum(not r['room_pass'] for r in selected),
                            unknown_capture_cost=sum(not r['archive_time_known'] for r in selected),
                            regret=mean(r['oracle_regret'] for r in selected)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    if (out / 'decision.json').exists():
        raise FileExistsError('Use a fresh directory for a repeat run')
    out.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    feature_packet = read(args.features)
    extractor = Path(__file__).with_name('measure_split_or_rescan_stage5_features.py')
    if feature_packet['extractor_sha256'] != sha(extractor):
        raise ValueError('Feature extractor hash differs from the feature receipt')
    inputs = {args.features.as_posix(): sha(args.features)}
    for directory, key in ((MECHANISMS, 'payload_sha256'), (GALLERY, 'sha256'), (BOOTH, 'sha256'), (FINAL, 'sha256')):
        inputs.update(verify(directory, key))
    for name, value in feature_packet['input_sha256'].items():
        if sha(Path(name)) != value:
            raise ValueError(f'Feature input changed: {name}')
    features = feature_packet['features']
    feature_charge = max(r['feature_seconds'] for r in features)
    isolated = load_isolated()
    gallery, joint, protocol = load_gallery()
    qualified = final_booth()
    profiles = join_features(isolated + gallery, features)
    primary_profiles = [r for r in profiles if r['recipe'] == 'isolated']
    primary, primary_folds = evaluate(primary_profiles, feature_charge, 'primary_isolated')
    sensitivity, sensitivity_folds = evaluate(profiles, feature_charge, 'including_joint_gallery')
    joint_charge = sum(r['feature_seconds'] for r in profiles if r['recipe'] == 'joint_gallery')
    joint_policy = compare_gallery(joint, profiles, primary_folds['gallery'], protocol, joint_charge)
    summary = summarize(primary + sensitivity)
    for filename, records in (
        ('paired_labels.csv', isolated + gallery), ('grouped_predictions.csv', primary + sensitivity),
        ('policy_scores.csv', summary), ('joint_gallery_policy.csv', joint_policy), ('booth_photo_audit.csv', qualified),
    ):
        table(out / filename, records)
    write(out / 'development_weights.json', dict(status='development_candidate',
          primary_folds=primary_folds, sensitivity_folds=sensitivity_folds, fitted_all_primary=ridge(primary_profiles)))
    write(out / 'protocol.json', dict(budgets=BUDGET, feature_columns=FULL, prediction_threshold=MIN_GAIN,
          grouped_by='Entire physical room and capture session, with all repeated artifacts, recipes and seeds nested',
          candidate_scope='1000 updates with a 100-update RGB substitution, 16 redirected slots, 2 RGB frames',
          diagnostics='No endpoint features, no holdout OCR input, fixed ridge alpha, no hyperparameter search',
          uncertainty='Require two positive training sessions and in-domain standardized features, then apply gain threshold minus maximum training residual',
          legacy_capture_cost='Pass time is missing in the isolated archive. Historical comparisons cap accepted photo count and use measured training and room metrics. The prospective test must time the entire pass.',
          feature_charge_s=feature_charge, joint_gallery_feature_charge_s=joint_charge,
          feature_cost_scope='Maximum measured per-artifact extraction time after loading RGB and camera metadata, summed for joint action plans. Initialization reported separately.',
          preview_oracle='Uses measured room score for optimistic offline fallback. Prospective selectors do not receive endpoint room outcomes.',
          alternatives='Synthetic fixtures, earlier joint booth and final booth photo-refit are outside the trained response matrix',
          room_planning_sensitivity=[dict(assumed_room_gain_sd=sd, target_room_gain=.25, approximate_rooms=ceil(
              ((NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.8)) * sd / .25)**2))
              for sd in (.25, .40, .50)]))
    primary_summary = {r['policy']: r for r in summary if r['scope'] == 'primary_isolated'}
    fixed = max(('fixed_split', 'fixed_targeted_offline_guard', 'fixed_wide_offline_guard'),
                key=lambda name: primary_summary[name]['mean_room_guarded_gain'])
    oracle = primary_summary['room_oracle']['mean_room_guarded_gain']
    regressed = {arm: mean(abs(r[f'pred_{arm}'] - r[f'actual_{arm}']) for r in primary if r['policy'] == 'ridge_raw')
                 for arm in RIDGE_ACTIONS}
    write(out / 'decision.json', dict(
        development_run_complete=True, formal_stage5_complete=False, stage6_ready=False,
        primary_capture_groups=2, primary_artifacts=2, sensitivity_artifacts=3,
        final_booth_matched_candidate_arms=['control', 'right_photo_refit'], final_booth_matched_split_arm=False,
        primary_grouped_gain_mae=regressed,
        primary_best_fixed_with_offline_room_guard=fixed,
        primary_oracle_headroom_over_best_fixed_with_offline_room_guard=oracle - primary_summary[fixed]['mean_room_guarded_gain'],
        blockers=['Each primary fold trains on one physical artifact and has no varying feature column.',
                  'The room-filtered oracle has no headroom over the room-filtered fixed-photo rule.',
                  'The qualifying booth photo refit lacks matched same-start split and joint labels and timed live visits.'],
    ))
    write(out / 'verification.json', dict(inputs=inputs, feature_inputs=feature_packet['input_sha256'],
          runner_sha256=sha(Path(__file__)), files={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()},
          elapsed_seconds=time.perf_counter() - started, numpy=np.__version__))
    print(json.dumps(read(out / 'decision.json'), indent=2))


if __name__ == '__main__':
    main()
