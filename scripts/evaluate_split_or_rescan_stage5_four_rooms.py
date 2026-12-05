"""Evaluate the follow-up preregistered branch after the fourth full-weight matrix."""

from collections import Counter
from math import fsum
from pathlib import Path
from time import perf_counter

import run_split_or_rescan_stage5_floral as floral


shared = floral.shared
step3, folds, policy = shared.step3, shared.step3.folds, shared.step3.policy
read, sha, freeze = floral.read, floral.sha, floral.freeze
require = floral.require
OUT = floral.OUT / 'followup'
TOY = shared.ROOT / 'stage5_recovery_step3_toy_20261203/matrix'
FLORAL = floral.OUT / 'matrix'
ROOMS = {room: (step3.ROOTS['full_weight'] / room, step3.ARCHIVE / room / 'confirmation')
         for room in step3.ROOMS}
ROOMS.update(toy_display=(TOY, TOY), floral_display=(FLORAL, FLORAL))


def outcomes(room):
    score, _ = ROOMS[room]
    protocol = read(score / 'protocol.json')
    for path, digest in protocol['source_sha256'].items():
        floral.replay.matrix.check_file(Path(path), digest)
    report = read(score / 'decision.json')
    for name in ('per_seed.csv', 'text_scores.csv'):
        floral.replay.matrix.check_file(score / name, report['scores_sha256'][name])
    rows = floral.replay.read_csv(score / 'per_seed.csv')
    metrics = {(int(row['seed']), row['case']): row for row in rows}
    require(len(rows) == 27 and set(metrics) == {(s, c) for s in step3.SEEDS for c in step3.CASES},
            f'{room}: incomplete matrix')
    return metrics, tuple(protocol['roles'])


def diagnose():
    contrasts = {}
    for room, (score, _) in ROOMS.items():
        metrics, words = outcomes(room)
        by_case = {}
        for row in floral.replay.read_csv(score / 'text_scores.csv'):
            key = (int(row['seed']), row['target'], int(row['frame']))
            by_case.setdefault(row['case'], {})[key] = row
        require(all(set(by_case[case]) == set(by_case['AA']) and len(by_case[case]) == 12 for case in step3.CASES),
                f'{room}: unpaired score views')
        findings = {}
        for word in words:
            cases = {arm: folds.case_for(words, word, arm) for arm in 'ABCDE'}
            word_results = {}
            for after, before in ('BA', 'CA', 'DA', 'EA', 'DC', 'DB', 'CE'):
                added, lost = [], []
                cer = Counter()
                for key, baseline in by_case[cases[before]].items():
                    now = by_case[cases[after]][key]
                    diff = int(now['exact']) - int(baseline['exact'])
                    cer[key[1]] += float(now['cer']) - float(baseline['cer'])
                    if diff:
                        (added if diff > 0 else lost).append({
                            'seed': key[0], 'fixture': key[1], 'frame': key[2],
                            'before': baseline['ocr'], 'after': now['ocr'],
                        })
                word_results[f'{after}_minus_{before}'] = {
                    'cases': [cases[after], cases[before]], 'added': added, 'lost': lost,
                    'exact_delta': len(added) - len(lost),
                    'mean_cer_delta_per_word': {target: cer[target] / 6 for target in words},
                    'split_failures': {
                        case: [s for s in step3.SEEDS if metrics[s, case]['split_failed'] == 'True']
                        for case in (cases[after], cases[before])
                    },
                    'preservation_failures': {
                        case: [s for s in step3.SEEDS if metrics[s, case]['guard_pass'] == 'False']
                        for case in (cases[after], cases[before])
                    },
                }
            findings[word] = word_results
        contrasts[room] = findings
    freeze(OUT / 'intervention_read_changes.json', {
        'paired_by': ['room', 'seed', 'fixture', 'score_frame'],
        'arm_legend': {'A': 'Native', 'B': 'Split', 'C': 'Targeted', 'D': 'Combined', 'E': 'Wide'},
        'room_contrasts': contrasts, 'selector_tested': False, 'stage6_ready': False,
    })


def initial(room):
    _, folder = ROOMS[room]
    protocol = read(folder / 'protocol.json')
    words = tuple(protocol['roles'])
    choices = read(folder / 'choices.json')
    features = step3.checked(folder / 'features.json', choices['features_sha256'])
    require(len(features) == 6 and {(r['artifact'], r['seed']) for r in features} ==
            {(word, seed) for word in words for seed in step3.SEEDS}, f'{room}: missing initial features')
    for row in features:
        warm = read(folder / f"seed{row['seed']}" / 'warm.json')
        require(row['session'] == room and row['roi'] == 'fit_only_svd' and
                row['checkpoint_sha256'] == warm['checkpoint_sha256'] and
                {view['frame'] for view in row['per_view']} <= set(protocol['fit']),
                f'{room}: features are not initial fit only')
    folds.ROOMS[room] = (folder, words)
    return words, features


def train_units(room, features):
    metrics, words = outcomes(room)
    profiles = folds.profiles(features, room)
    native = sum(int(metrics[s, 'AA'][f'{w}_exact']) for s in step3.SEEDS for w in words)
    no_overhead = dict.fromkeys(step3.SEEDS, 0.)
    units = []
    for word in words:
        gain = {}
        for arm in 'BCDE':
            case = folds.case_for(words, word, arm)
            observed = step3.evaluate_case(metrics, case, words, no_overhead, 0., native)
            gain[arm] = (observed['guarded_exact'] - native) / 12
        units.append({'session': room, 'artifact': word, 'features': profiles[word], 'gain': gain})
    return units


def select(model, room, words, features):
    profiles = folds.profiles(features, room)
    ranks = {'AA': 0.}
    for word in words:
        forecasts, domain = policy.predict(model, profiles[word])
        for arm, value in forecasts.items():
            if domain and model['arms'][arm]['positive_training_sessions'] >= 1 and value >= 1 / 12:
                ranks[folds.case_for(words, word, arm)] = value
    return max((case for case in step3.CASES if case in ranks), key=ranks.get), ranks


def seal():
    spec = {
        'fit': 'One ridge model, alpha=4, z_limit=2, B/C/D/E, absolute fit-only profiles',
        'columns': step3.COLUMNS,
        'labels': 'Per-room guarded whole-room exact-read gain over Native divided by 12',
        'fallback': 'Native if no in-domain action has >=1 predicted read and positive training support',
        'tie_break': step3.CASES,
        'validation': 'Leave one physical room out, with all its fixtures, seeds and score views',
        'development_only': True,
    }
    freeze(OUT / 'candidate_spec.json', spec)
    for test in ROOMS:
        train = [room for room in ROOMS if room != test]
        _, fit = ROOMS[test]
        path = OUT / f'{test}_choice.json'
        identity = {
            'room': test, 'training_rooms': train, 'features_sha256': sha(fit / 'features.json'),
            'training_scores_sha256': {r: sha(ROOMS[r][0] / 'per_seed.csv') for r in train},
            'candidate_spec_sha256': sha(OUT / 'candidate_spec.json'),
            'implementation_sha256': sha(Path(__file__)),
        }
        if path.exists():
            prior = read(path)
            require(all(prior[k] == value for k, value in identity.items()), f'{test}: changed sealed inputs')
            continue
        units = [unit for room in train for unit in train_units(room, initial(room)[1])]
        model = policy.ridge(units, columns=step3.COLUMNS, actions='BCDE', alpha=4., z_limit=2.)
        words, features = initial(test)
        started = perf_counter()
        case, ranks = select(model, test, words, features)
        decision_time = perf_counter() - started
        freeze(path, {
            **identity, 'model': model, 'case': case, 'eligible_predictions': ranks,
            'decision_seconds': decision_time,
        })


def score_selector():
    previous = read(TOY / 'development_decision.json')
    fourth = read(FLORAL / 'development_decision.json')
    baselines = {room: row['strongest_fixed'] for room, row in previous['folds'].items()}
    baselines['floral_display'] = fourth['strongest_fixed']
    result = {}
    for test in ROOMS:
        packet = read(OUT / f'{test}_choice.json')
        _, fit = ROOMS[test]
        features = step3.checked(fit / 'features.json', packet['features_sha256'])
        require(packet['implementation_sha256'] == sha(Path(__file__)) and
                packet['candidate_spec_sha256'] == sha(OUT / 'candidate_spec.json'), 'Changed selector definition')
        for room, digest in packet['training_scores_sha256'].items():
            floral.replay.matrix.check_file(ROOMS[room][0] / 'per_seed.csv', digest)
        metrics, words = outcomes(test)
        online = {s: fsum(r['feature_seconds'] for r in features if r['seed'] == s) for s in step3.SEEDS}
        native = sum(int(metrics[s, 'AA'][f'{w}_exact']) for s in step3.SEEDS for w in words)
        scored = step3.evaluate_case(metrics, packet['case'], words, online, packet['decision_seconds'], native)
        result[test] = {**scored, 'native': native, 'strongest_fixed': baselines[test],
                        'lead': scored['guarded_exact'] - baselines[test],
                        'vs_native': scored['guarded_exact'] - native}
    leads = [row['lead'] for row in result.values()]
    guards = all(row['all_selected_guards'] for row in result.values())
    freeze(OUT / 'selector_decision.json', {
        'rooms': result, 'summed_lead': sum(leads), 'has_room_win': max(leads) >= 1, 'all_selected_guards': guards,
        'step3_passed': max(leads) >= 1 and sum(leads) >= 0 and guards,
        'confirmation_policy_frozen': False, 'formal_stage5_complete': False, 'stage6_ready': False,
    })


if __name__ == '__main__':
    decision = read(FLORAL / 'development_decision.json')
    require(decision['headroom'] is not None, 'Fourth-room headroom is undetermined')
    OUT.mkdir(exist_ok=True)
    if decision['headroom'] > 0:
        seal()
        score_selector()
    else:
        diagnose()
