"""Replay the sealed selector and evaluate one whole-room development rule."""

from argparse import ArgumentParser
from importlib.metadata import version
from math import fsum, isclose, isfinite
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import run_split_or_rescan_stage5_panel_v2 as panel


folds = panel.folds
policy = folds.policy
BASE = policy.ROOT
ARCHIVE = BASE / 'stage5_observation_confirmation_20261203'
OUT = BASE / 'stage5_recovery_step3_20261203'
ROOTS = {
    'full_weight': BASE / 'stage5_recovery_step1_joint_20261203',
    'half_weight': BASE / 'stage5_recovery_step2_half_20261203',
}
ROOMS = ('beverage_aisle', 'dinosaur_display')
CASES = tuple(folds.CASES)
SEEDS = sorted(policy.SEEDS)
COLUMNS = ('stroke_px', 'sharpness', 'residual')
CANDIDATE = 'sampling_residual'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, expected):
    require(policy.sha(path) == expected, f'Hash mismatch for {path}')
    return policy.read(path)


def initial(room):
    folder = ARCHIVE / room / 'confirmation'
    protocol = policy.read(folder / 'protocol.json')
    names = tuple(protocol['roles'])
    choices = policy.read(folder / 'choices.json')
    features = checked(folder / 'features.json', choices['features_sha256'])
    require({(row['artifact'], row['seed']) for row in features} ==
            {(name, seed) for name in names for seed in SEEDS} and len(features) == 6,
            f'Unexpected feature rows in {room}')
    for seed in SEEDS:
        warm = policy.read(folder / f'seed{seed}' / 'warm.json')['checkpoint_sha256']
        for row in (row for row in features if row['seed'] == seed):
            require(row['session'] == room and row['roi'] == 'fit_only_svd' and
                    row['checkpoint_sha256'] == warm and
                    {view['frame'] for view in row['per_view']} <= set(protocol['fit']),
                    f'Invalid fit-only provenance in {room}/{seed}')
    folds.ROOMS[room] = (folder, names)
    profiles = folds.profiles(features, room)
    require(profiles == choices['profiles'], f'Profiles did not reproduce in {room}')
    return folder, names, features, choices, profiles


def sampling_rule(profiles, cutoffs):
    names = tuple(profiles)
    if cutoffs is None or any(row.get(key) is None or not isfinite(row[key])
                              for row in profiles.values() for key in COLUMNS):
        return 'AA', 'missing feature'
    stroke, sharpness, residual = (cutoffs[key] for key in COLUMNS)
    photo = [name for name in names if profiles[name]['stroke_px'] <= stroke and
             profiles[name]['sharpness'] <= sharpness]
    split = [name for name in names if profiles[name]['stroke_px'] > stroke and
             profiles[name]['sharpness'] > sharpness and profiles[name]['residual'] >= residual]
    if photo:
        target = min(photo, key=lambda name: (profiles[name]['stroke_px'], profiles[name]['sharpness']))
        return folds.case_for(names, target, 'C'), 'low stroke width and sharpness'
    if split:
        target = max(split, key=lambda name: (profiles[name]['residual'], profiles[name]['stroke_px']))
        return folds.case_for(names, target, 'B'), 'sampled stroke with high residual'
    return 'AA', 'no qualifying target'


def seal():
    frozen = checked(panel.MODEL_PATH, panel.MODEL_SHA)
    data = {room: initial(room) for room in ROOMS}
    code = (Path(__file__), Path(panel.__file__), Path(folds.__file__), Path(policy.__file__))
    packet = {
        'exploratory': True, 'case_order': CASES, 'design_sha256': policy.sha(OUT / 'design.md'),
        'model_sha256': panel.MODEL_SHA, 'code_sha256': {str(p.resolve()): policy.sha(p) for p in code},
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'numpy': version('numpy'), 'torch': version('torch')},
        'fixed_comparators': folds.BASELINES, 'folds': {},
    }
    for room, (folder, names, features, archived, profiles) in data.items():
        require(archived['frozen_model_sha256'] == panel.MODEL_SHA, 'Changed archived model')
        _, selected, forecasts = folds.ridge_choices(room, profiles, frozen['model'])
        fixed = folds.baseline_cases(room, profiles)
        require(forecasts == archived['forecasts'] and
                {'frozen_predictor': selected, **fixed} == archived['cases'],
                f'Archived forecasts or choices did not reproduce in {room}')

        training_room = next(other for other in ROOMS if other != room)
        training_profiles = data[training_room][4]
        cutoffs = {key: median(row[key] for row in training_profiles.values()) for key in COLUMNS}
        started = perf_counter()
        candidate, reason = sampling_rule(folds.profiles(features, room), cutoffs)
        decision_seconds = perf_counter() - started
        ranked = sorted(forecasts, key=lambda case: forecasts[case]['gain'], reverse=True)
        ranks = []
        for case in ranked:
            arm = frozen['model']['arms'][case.strip('A')]
            ranks.append({'case': case, **forecasts[case],
                          'positive_training_rooms': arm['positive_training_sessions'],
                          'gain_after_training_error': forecasts[case]['gain'] - arm['training_max_abs_error']})
        packet['folds'][room] = {
            'training_room': training_room, 'test_words': names, 'training_profiles': training_profiles,
            'test_profiles': profiles, 'cutoffs': cutoffs, 'rule_reason': reason,
            'cases': {**archived['cases'], CANDIDATE: candidate}, 'archived_ranking': ranks,
            'decision_seconds': {**archived['decision_seconds'], CANDIDATE: decision_seconds},
            'choices_sha256': policy.sha(folder / 'choices.json'), 'features_sha256': archived['features_sha256'],
        }
    with (OUT / 'choices_seal.json').open('x', encoding='utf-8') as handle:
        import json
        json.dump(packet, handle, allow_nan=False, indent=2)
        handle.write('\n')


def evaluate_case(metrics, case, names, online, decision_seconds, native):
    rows = []
    for seed in SEEDS:
        row = metrics[seed, case]
        mean_db = float(row['mean_context_delta_db'])
        worst_db = float(row['worst_context_delta_db'])
        replay = float(row['replay_seconds'])
        charge = fsum((replay, online[seed], decision_seconds))
        split_ok = row['split_failed'] == 'False' and int(row['realized_splits']) == (16 if 'B' in case or 'D' in case else 0)
        context_ok = isfinite(mean_db) and isfinite(worst_db) and mean_db >= -.1 and worst_db >= -.5
        require(context_ok == (row['guard_pass'] == 'True'), 'Context guard mismatch')
        rows.append({'seed': seed, 'eligible': context_ok and split_ok and isfinite(charge) and 0 <= charge <= 180,
                     'context_ok': context_ok, 'split_ok': split_ok, 'compute_seconds': charge,
                     'online_feature_seconds': online[seed], 'replay_seconds': replay,
                     'mean_db': mean_db, 'worst_db': worst_db,
                     'exact_by_word': {word: int(row[f'{word}_exact']) for word in names}})
    counts = {word: sum(row['exact_by_word'][word] for row in rows) for word in names}
    passed = all(row['eligible'] for row in rows)
    return {'case': case, 'raw_exact': sum(counts.values()), 'raw_by_word': counts,
            'guarded_exact': sum(counts.values()) if passed else native, 'all_selected_guards': passed,
            'seeds': rows}


def score():
    seal_path = OUT / 'choices_seal.json'
    packet = policy.read(seal_path)
    checked_design = policy.sha(OUT / 'design.md')
    require(packet['design_sha256'] == checked_design, 'Changed design')
    for path, digest in packet['code_sha256'].items():
        require(policy.sha(Path(path)) == digest, f'Changed sealed code: {path}')
    archive_index = policy.read(ARCHIVE / 'decision.json')['rooms']
    report = {'choices_seal_sha256': policy.sha(seal_path), 'evaluation': {}, 'exploratory': True}
    flat = []
    for recipe in ('historical', *ROOTS):
        room_results = {}
        step2_path = BASE / 'stage5_recovery_step2_20261203' / f'{recipe}_headroom.json'
        step2 = policy.read(step2_path) if recipe in ROOTS else None
        for room, fold in packet['folds'].items():
            archived = ARCHIVE / room / 'confirmation'
            checked(archived / 'choices.json', fold['choices_sha256'])
            features = checked(archived / 'features.json', fold['features_sha256'])
            historical = recipe == 'historical'
            folder = archived if historical else ROOTS[recipe] / room
            decision_name = 'confirmation_decision.json' if historical else 'development_policy_decision.json'
            decision_path = folder / decision_name
            saved = checked(decision_path, archive_index[room]['decision_sha256']) if historical else policy.read(decision_path)
            if historical:
                audit = checked(folder / 'matrix_audit.json', saved['matrix_audit_sha256'])
                checked(folder / 'protocol.json', saved['protocol_sha256'])
                require(fold['choices_sha256'] == saved['choices_sha256'], 'Archived decision uses different choices')
            else:
                audit = step2[room]['audit']
                require(step2[room]['source_seal_valid'] and
                        audit['decision_sha256'] == policy.sha(folder / 'decision.json'), 'Changed Step 2 decision')
            require(audit['audited_endpoints'] == 27, 'Missing endpoint audit')
            scores_path = folder / 'per_seed.csv'
            require(policy.sha(scores_path) == policy.read(folder / 'decision.json')['scores_sha256']['per_seed.csv'],
                    f'Changed outcome table: {scores_path}')
            metrics = {(int(row['seed']), row['case']): row for row in policy.rows(scores_path)}
            require(set(metrics) == {(seed, case) for seed in SEEDS for case in CASES}, 'Incomplete scores')
            names = fold['test_words']
            native = sum(int(metrics[s, 'AA'][f'{word}_exact']) for s in SEEDS for word in names)
            feature_seconds = {field: {seed: fsum(row[field] for row in features if row['seed'] == seed)
                                       for seed in SEEDS} for field in ('feature_seconds', 'width_seconds')}
            policies = {}
            for name, case in fold['cases'].items():
                if historical and name == CANDIDATE:
                    continue
                field = ('feature_seconds' if name in panel.FULL_FEATURE_POLICIES or name == CANDIDATE
                         else 'width_seconds' if name in panel.WIDTH_POLICIES else None)
                online = feature_seconds[field] if field else dict.fromkeys(SEEDS, 0.)
                result = evaluate_case(metrics, case, names, online, fold['decision_seconds'][name], native)
                policies[name] = result
                if name in saved['policies']:
                    original = saved['policies'][name]
                    require(all(result[key] == original[key] for key in
                                ('case', 'raw_exact', 'guarded_exact', 'all_selected_guards')) and
                            all(a['seed'] == b['seed'] and a['eligible'] == b['eligible'] and
                                isclose(a['compute_seconds'], b['compute_seconds'], abs_tol=1e-8)
                                for a, b in zip(result['seeds'], original['seeds'], strict=True)),
                            f'Archived comparator mismatch in {recipe}/{room}/{name}')

            strongest = max(policies[name]['guarded_exact'] for name in folds.BASELINES)
            winners = archive_index[room]['best_feasible_cases'] if historical else step2[room]['winners']
            ranking = fold['archived_ranking']
            above_support = [row for row in ranking if row['in_domain'] and row['positive_training_rooms'] >= 2]
            supported_leader = above_support[0]['case'] if above_support else 'AA'
            # Even below the original margin, an accepted winner must outrank any higher-raw
            # supported action which also has at least as large an adjusted gain.
            threshold_supported = any(row['case'] in winners and not any(
                prior['gain_after_training_error'] >= row['gain_after_training_error'] for prior in above_support[:i])
                for i, row in enumerate(above_support))
            room_results[room] = {
                'native': native, 'strongest_fixed': strongest, 'eligible_winners': winners, 'policies': policies,
                'archive_diagnostic': {'raw_forecast_leader': ranking[0]['case'], 'support_eligible_leader': supported_leader,
                                       'winner_raw_ranks': {row['case']: i + 1 for i, row in enumerate(ranking) if row['case'] in winners},
                                       'abstained': policies['frozen_predictor']['case'] == 'AA',
                                       'threshold_variant_supported': threshold_supported and
                                       policies['frozen_predictor']['case'] == 'AA' and
                                       ranking[0]['case'] in winners},
                'input_sha256': {str(p): policy.sha(p) for p in (scores_path, decision_path)},
            }
            if step2:
                require(step2[room]['strongest_fixed'] == strongest and step2[room]['native'] == native,
                        'Step 2 headroom does not match the re-evaluation')
                room_results[room]['input_sha256'][str(step2_path)] = policy.sha(step2_path)
            for name, result in policies.items():
                flat.append({'recipe': recipe, 'room': room, 'policy': name, 'case': result['case'],
                             'raw_exact': result['raw_exact'], 'guarded_exact': result['guarded_exact'],
                             'vs_native': result['guarded_exact'] - native,
                             'vs_strongest_fixed': result['guarded_exact'] - strongest,
                             'all_selected_guards': result['all_selected_guards'],
                             'max_charged_seconds': max(row['compute_seconds'] for row in result['seeds'])})
        report['evaluation'][recipe] = room_results
    report['readiness'] = {}
    for recipe in ROOTS:
        rooms = report['evaluation'][recipe]
        leads = {room: row['policies'][CANDIDATE]['guarded_exact'] - row['strongest_fixed'] for room, row in rooms.items()}
        guards = all(row['policies'][CANDIDATE]['all_selected_guards'] for row in rooms.values())
        report['readiness'][recipe] = {'room_leads': leads, 'summed_lead': sum(leads.values()),
                                       'every_fold_guarded': guards,
                                       'meets_gate': max(leads.values()) >= 1 and sum(leads.values()) >= 0 and guards}
    report['confirmation_policy_frozen'] = False
    report['formal_stage5_complete'] = False
    report['stage6_ready'] = False
    policy.write(OUT / 'decision.json', report)
    policy.table(OUT / 'policy_by_room.csv', flat)
    for recipe, result in report['readiness'].items():
        print(recipe, result)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('seal', 'score'))
    {'seal': seal, 'score': score}[parser.parse_args().phase]()
