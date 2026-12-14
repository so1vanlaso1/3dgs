"""Prospective independent confirmation of the frozen Stage 5 predictor on Bookstores."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import evaluate_split_or_rescan_stage5_room_folds as folds
import evaluate_split_or_rescan_stage5_room_transfer as transfer
import run_split_or_rescan_stage5 as policy
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage5_matrix import CASES


ROOT = policy.ROOT
FROZEN_DIR = ROOT / 'stage5_frozen_20261202'
VALIDATED_FEATURES = ROOT / 'stage5_whole_room_validated_20261202'
PATIO_MATRIX = ROOT / 'stage5_courtyard_patio_replay_20261202'
BOOKSTORE_MATRIX = ROOT / 'stage5_dl3dv_bookstore_replay_20261202'
BOOKSTORE_FEATURES = ROOT / 'stage5_dl3dv_bookstore_features_20261202.json'
OUT = ROOT / 'stage5_dl3dv_bookstore_confirmation_20261202'
EXPECTED_FROZEN_MODEL_SHA256 = '3119f1c31a8e7b73ecff50f60d266af25c8f476027c49bc018c2bfad40eb2e65'


def verified_matrix_check(folder):
    verification = policy.read(folder / 'verification.json')
    audit = policy.read(folder / 'matrix_audit.json')
    for rel, digest in verification['sha256'].items():
        if policy.sha(folder / rel) != digest:
            raise ValueError(f'Edited matrix artifact: {folder / rel}')
    return {
        str(folder / 'verification.json'): policy.sha(folder / 'verification.json'),
        str(folder / 'matrix_audit.json'): policy.sha(folder / 'matrix_audit.json'),
        'branches': verification['branches'],
        'audited_branches': sum(v['branches'] for v in audit.values()),
    }


def load_bookstore_features(matrix_dir, feature_path):
    packet = policy.read(feature_path)
    extractor = Path(__file__).with_name('measure_split_or_rescan_stage5_dl3dv_features.py')
    if packet['extractor_sha256'] != policy.sha(extractor):
        raise ValueError('Bookstores feature extractor SHA-256 mismatch')
    for name, digest in packet['input_sha256'].items():
        if policy.sha(Path(name)) != digest:
            raise ValueError(f'Edited Bookstores feature input: {name}')
    rows = packet['features']
    for row in rows:
        state = matrix_dir / f"seed{row['seed']}" / 'state.pt'
        if row['roi'] != 'initial_fit_manual' or row['checkpoint_sha256'] != policy.sha(state):
            raise ValueError(f'Bookstores feature checkpoint mismatch: {state}')
    return rows, {str(feature_path): policy.sha(feature_path)}


def verify_prior_frozen():
    frozen_ver = policy.read(FROZEN_DIR / 'verification.json')['sha256']
    for name, digest in frozen_ver.items():
        if policy.sha(FROZEN_DIR / name) != digest:
            raise ValueError(f'Edited frozen Stage 5 file: {FROZEN_DIR / name}')
    model_path = FROZEN_DIR / 'frozen_model.json'
    model_sha = policy.sha(model_path)
    if model_sha != EXPECTED_FROZEN_MODEL_SHA256:
        raise ValueError(f'Frozen model digest changed: {model_sha}')
    return policy.read(model_path), model_sha


def configure_rooms(bookstore_dir):
    transfer.ROOMS['courtyard'] = (PATIO_MATRIX, ('visit_map', 'movers'))
    folds.ROOMS['courtyard'] = (PATIO_MATRIX, ('visit_map', 'movers'))
    folds.ROOMS.pop('counter', None)
    folds.ROOMS['bookstore'] = (bookstore_dir, ('coins', 'house'))


def run(bookstore_dir, bookstore_feature_path, out):
    if (out / 'decision.json').exists():
        raise FileExistsError(f'Use a fresh output directory: {out}')
    out.mkdir(parents=True, exist_ok=True)
    frozen_packet, frozen_model_sha = verify_prior_frozen()
    frozen_decision = policy.read(FROZEN_DIR / 'decision.json')
    configure_rooms(bookstore_dir)
    matrix_digest = verified_matrix_check(bookstore_dir)

    # Load all pre-existing 3-room validated features + new Bookstores initial_fit_manual features
    base_features, base_digests = folds.feature_data(
        VALIDATED_FEATURES / 'features.json',
        VALIDATED_FEATURES / 'patio.json',
    )
    bs_features, bs_digests = load_bookstore_features(bookstore_dir, bookstore_feature_path)
    all_features = list(base_features) + list(bs_features)
    all_digests = {**base_digests, **bs_digests}

    # Build 3-room reduced optical ridge ONLY on prior rooms for matched diagnostic comparison
    prior_rooms = ('booth', 'gallery', 'courtyard')
    prior_labels = [r for room in prior_rooms for r in folds.outcomes(room)[0]]
    prior_units = policy.join_features(prior_labels, base_features)
    prior_optical = policy.ridge(prior_units, actions='BCDE', columns=folds.OPTICAL)
    prior_train_totals = {name: 0 for name in folds.BASELINES}
    for room in prior_rooms:
        _, room_cases = folds.outcomes(room)
        for name, choice in folds.baseline_cases(room, folds.profiles(base_features, room)).items():
            prior_train_totals[name] += folds.guarded_reads(room_cases, choice)
    prior_best_simple = max(folds.BASELINES, key=prior_train_totals.get)

    # Freeze strictly prospective Bookstores choices BEFORE loading Bookstores outcomes
    profile = folds.profiles(bs_features, 'bookstore')
    choices = folds.baseline_cases('bookstore', profile)
    raw_case, safe_case, raw_preds = folds.ridge_choices('bookstore', profile, frozen_packet['model'])
    opt_raw, opt_safe, opt_preds = folds.ridge_choices('bookstore', profile, prior_optical)
    choices.update(
        train_selected_simple=choices[prior_best_simple],
        ridge_raw=raw_case,
        ridge_guarded=safe_case,
        optical_ridge_raw=opt_raw,
        optical_ridge_guarded=opt_safe,
    )
    prospective_packet = {
        'test_room': 'bookstore',
        'train_rooms': list(prior_rooms),
        'prospective_frozen_model_sha256': frozen_model_sha,
        'prior_training_baseline_exact': prior_train_totals,
        'chosen_simple_from_prior': prior_best_simple,
        'test_profiles': profile,
        'choices': choices,
        'frozen_ridge': frozen_packet['model'],
        'prior_optical_ridge': prior_optical,
        'predictions': {'full': raw_preds, 'optical': opt_preds},
        'feature_sha256': bs_digests,
        'runtime_fallback': 'use native after room/run guard violation',
        'capture_scope': 'dl3dv video.mp4 packet pts_time',
    }
    freeze(out / 'holdout_bookstore.json', prospective_packet)
    holdout_bs_sha = policy.sha(out / 'holdout_bookstore.json')

    # Unblind held-out Bookstores scores AFTER holdout_bookstore.json is frozen
    _, bs_cases = folds.outcomes('bookstore')
    bs_oracle = max((c for c in CASES if folds.eligible(bs_cases[c])), key=lambda c: bs_cases[c]['exact'])
    bs_timed_oracle = max(
        (c for c in CASES if folds.eligible(bs_cases[c]) and bs_cases[c]['capture_budget_pass']),
        key=lambda c: bs_cases[c]['exact'],
    )
    bs_table = []
    pred_rows = []
    for name, choice in {**choices, 'oracle': bs_oracle, 'timed_oracle': bs_timed_oracle}.items():
        effective = folds.guarded_reads(bs_cases, choice)
        bs_table.append({
            'room': 'bookstore',
            'policy': name,
            **bs_cases[choice],
            'guarded_exact': effective,
            'exact_gain_vs_native': effective - bs_cases['AA']['exact'],
            'oracle_regret': bs_cases[bs_oracle]['exact'] - effective,
            'timed_oracle_regret': bs_cases[bs_timed_oracle]['exact'] - effective,
            'exact_gain_vs_train_selected_simple': effective - folds.guarded_reads(bs_cases, choices['train_selected_simple']),
        })
        if name in ('ridge_raw', 'optical_ridge_raw'):
            src = raw_preds if name == 'ridge_raw' else opt_preds
            for opt_case, forecast in src.items():
                pred_rows.append({
                    'room': 'bookstore',
                    'predictor': name,
                    'case': opt_case,
                    **forecast,
                    'measured_room_read_gain': bs_cases[opt_case]['exact'] - bs_cases['AA']['exact'],
                })
    policy.table(out / 'bookstore_policy_by_room.csv', bs_table)
    policy.table(out / 'prediction_errors.csv', pred_rows)

    # Build combined 4-room prospective summary (3 frozen LORO folds + strictly prospective Bookstores)
    prior_rows = [r for r in policy.rows(FROZEN_DIR / 'policy_by_room.csv')
                  if r['policy'] not in ('occlusion_ridge_raw', 'occlusion_ridge_guarded',
                                         'matched_ridge_raw', 'matched_ridge_guarded')]
    combined_rows = prior_rows + [{k: str(v) for k, v in row.items()} for row in bs_table]
    policy.table(out / 'combined_4room_policy_by_room.csv', combined_rows)
    grouped = policy.group(combined_rows, 'policy')
    combined_summary = [{
        'policy': name,
        'exact_total': sum(int(r['guarded_exact']) for r in grp),
        'exact_gain_vs_native': sum(int(r['exact_gain_vs_native']) for r in grp),
        'worst_room_loss_reads': min(int(r['exact_gain_vs_native']) for r in grp),
        'rooms_selected_pass': sum(r['room_pass'] == 'True' and r['runtime_pass'] == 'True' for r in grp),
        'capture_budget_known_rooms': sum(r['capture_time_known'] == 'True' for r in grp),
        'total_oracle_regret': sum(int(r['oracle_regret']) for r in grp),
    } for (name,), grp in grouped.items()]
    policy.table(out / 'combined_4room_policy_summary.csv', combined_summary)

    # Also compute 4-room LORO sensitivity check in a subfolder (frozen_model.json remains untouched)
    loro_out = out / 'loro_4room_sensitivity'
    loro_tables, loro_folds, loro_cases = [], {}, {}
    for test in folds.ROOMS:
        train = [r for r in folds.ROOMS if r != test]
        training = {r: folds.outcomes(r) for r in train}
        units = policy.join_features([row for r in train for row in training[r][0]], all_features)
        model = policy.ridge(units, actions='BCDE', columns=policy.STAGE5_COLUMNS,
                             alpha=policy.STAGE5_ALPHA, z_limit=policy.STAGE5_Z_LIMIT)
        reduced = policy.ridge(units, actions='BCDE', columns=folds.OPTICAL)
        train_totals = {name: 0 for name in folds.BASELINES}
        for r in train:
            rcases = training[r][1]
            for name, ch in folds.baseline_cases(r, folds.profiles(all_features, r)).items():
                train_totals[name] += folds.guarded_reads(rcases, ch)
        best_base = max(folds.BASELINES, key=train_totals.get)
        prof = folds.profiles(all_features, test)
        ch = folds.baseline_cases(test, prof)
        r_raw, r_safe, r_p = folds.ridge_choices(test, prof, model)
        o_raw, o_safe, o_p = folds.ridge_choices(test, prof, reduced)
        ch.update(train_selected_simple=ch[best_base], ridge_raw=r_raw, ridge_guarded=r_safe,
                  optical_ridge_raw=o_raw, optical_ridge_guarded=o_safe)
        loro_folds[test] = {'chosen_simple': best_base, 'choices': ch, 'model': model}
        _, tcases = folds.outcomes(test)
        loro_cases[test] = tcases
        orc = max((c for c in CASES if folds.eligible(tcases[c])), key=lambda c: tcases[c]['exact'])
        torc = max((c for c in CASES if folds.eligible(tcases[c]) and tcases[c]['capture_budget_pass']),
                   key=lambda c: tcases[c]['exact'])
        for pname, pchoice in {**ch, 'oracle': orc, 'timed_oracle': torc}.items():
            eff = folds.guarded_reads(tcases, pchoice)
            loro_tables.append({
                'room': test, 'policy': pname, **tcases[pchoice],
                'guarded_exact': eff,
                'exact_gain_vs_native': eff - tcases['AA']['exact'],
                'oracle_regret': tcases[orc]['exact'] - eff,
                'timed_oracle_regret': tcases[torc]['exact'] - eff,
                'exact_gain_vs_train_selected_simple': eff - folds.guarded_reads(tcases, ch['train_selected_simple']),
            })
    loro_out.mkdir(exist_ok=True, parents=True)
    policy.table(loro_out / 'policy_by_room.csv', loro_tables)
    loro_grp = policy.group(loro_tables, 'policy')
    loro_summary = [{
        'policy': name,
        'exact_total': sum(r['guarded_exact'] for r in grp),
        'exact_gain_vs_native': sum(r['exact_gain_vs_native'] for r in grp),
        'worst_room_loss_reads': min(r['exact_gain_vs_native'] for r in grp),
        'rooms_selected_pass': sum(folds.eligible(r) for r in grp),
        'capture_budget_known_rooms': sum(r['capture_time_known'] for r in grp),
        'total_oracle_regret': sum(r['oracle_regret'] for r in grp),
    } for (name,), grp in loro_grp.items()]
    policy.table(loro_out / 'policy_summary.csv', loro_summary)
    policy.write(loro_out / 'folds.json', loro_folds)

    bs_by_name = {r['policy']: r for r in bs_table}
    bs_strongest = max((*folds.BASELINES, 'train_selected_simple'), key=lambda n: bs_by_name[n]['guarded_exact'])
    bs_ridge = bs_by_name['ridge_guarded']
    bs_gain_check = bs_ridge['guarded_exact'] >= bs_by_name[bs_strongest]['guarded_exact'] + folds.MIN_READS
    bs_guards = folds.eligible(bs_ridge) and bs_ridge['capture_budget_pass']
    bs_no_harm = bs_ridge['exact_gain_vs_native'] >= 0

    c_by_name = {r['policy']: r for r in combined_summary}
    c_strongest = max((*folds.BASELINES, 'train_selected_simple'), key=lambda n: c_by_name[n]['exact_total'])
    c_ridge = c_by_name['ridge_guarded']
    c_selected_rows = [r for r in combined_rows if r['policy'] == 'ridge_guarded']
    c_gain_check = c_ridge['exact_total'] >= c_by_name[c_strongest]['exact_total'] + folds.MIN_READS
    c_guards = all(r['room_pass'] == 'True' and r['runtime_pass'] == 'True' and r['capture_budget_pass'] == 'True'
                   for r in c_selected_rows)
    c_no_harm = c_ridge['worst_room_loss_reads'] >= 0

    bs_protocol = policy.read(bookstore_dir / 'protocol.json')
    dev_only = bool(bs_protocol['development_only']) or bool(frozen_decision.get('courtyard_development_only', False))
    prior_bookstore_retired = (ROOT / 'stage5_dl3dv_bookstore_matrix_20261202/decision.json').exists()
    single_room_complete = bool(
        bs_gain_check and bs_guards and bs_no_harm and not dev_only and not prior_bookstore_retired
    )
    loro_by_name = {r['policy']: r for r in loro_summary}
    loro_strongest = max((*folds.BASELINES, 'train_selected_simple'), key=lambda n: loro_by_name[n]['exact_total'])

    decision = {
        'rooms': ['booth', 'gallery', 'courtyard', 'bookstore'],
        'physical_text_targets': 8,
        'prospective_room': 'bookstore',
        'frozen_model_sha256': frozen_model_sha,
        'frozen_prior_decision_sha256': policy.sha(FROZEN_DIR / 'decision.json'),
        'holdout_bookstore_sha256': holdout_bs_sha,
        'bookstore_matrix_audit': matrix_digest,
        'bookstore_development_only': bool(bs_protocol['development_only']),
        'prior_bookstore_scored_and_retired': prior_bookstore_retired,
        'bookstore_prospective_result': {
            'ridge_guarded': {
                'case': bs_ridge['case'],
                'guarded_exact': bs_ridge['guarded_exact'],
                'exact_gain_vs_native': bs_ridge['exact_gain_vs_native'],
                'room_pass': bs_ridge['room_pass'],
                'runtime_pass': bs_ridge['runtime_pass'],
                'capture_budget_pass': bs_ridge['capture_budget_pass'],
                'worst_view_db': bs_ridge['worst_view_db'],
                'mean_delta_db': bs_ridge['mean_delta_db'],
                'case_seconds': bs_ridge['case_seconds'],
                'oracle_regret': bs_ridge['oracle_regret'],
            },
            'strongest_simple_on_bookstore': bs_strongest,
            'strongest_simple_result': {
                'case': bs_by_name[bs_strongest]['case'],
                'guarded_exact': bs_by_name[bs_strongest]['guarded_exact'],
                'exact_gain_vs_native': bs_by_name[bs_strongest]['exact_gain_vs_native'],
            },
            'oracle_exact': bs_by_name['oracle']['guarded_exact'],
            'oracle_case': bs_by_name['oracle']['case'],
            'gain_check_on_bookstore_alone': bs_gain_check,
            'guard_check_on_bookstore': bs_guards,
            'no_text_loss_against_native_on_bookstore': bs_no_harm,
        },
        'combined_4room_prospective': {
            'strongest_simple_measured': c_strongest,
            'strongest_simple_result': c_by_name[c_strongest],
            'prespecified_guarded_ridge': c_ridge,
            'reduced_ridge_diagnostic': c_by_name['optical_ridge_guarded'],
            'gain_check': c_gain_check,
            'every_guard_check': c_guards,
            'no_text_loss_against_native': c_no_harm,
        },
        'loro_4room_sensitivity': {
            'strongest_simple_measured': loro_strongest,
            'strongest_simple_result': loro_by_name[loro_strongest],
            'prespecified_guarded_ridge': loro_by_name['ridge_guarded'],
            'reduced_ridge_diagnostic': loro_by_name['optical_ridge_guarded'],
        },
        'gain_check': bs_gain_check,
        'combined_4room_gain_check': c_gain_check,
        'every_guard_check': c_guards,
        'no_text_loss_against_native': c_no_harm,
        'formal_stage5_complete': single_room_complete,
        'stage6_ready': single_room_complete,
        'runner_sha256': policy.sha(Path(__file__)),
    }
    policy.write(out / 'decision.json', decision)
    policy.write(out / 'bookstore_cases.json', bs_cases)
    policy.write(out / 'verification.json', {
        'sha256': {
            p.relative_to(out).as_posix(): policy.sha(p)
            for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'verification.json'
        }
    })
    print(decision, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, default=BOOKSTORE_MATRIX)
    parser.add_argument('--features', type=Path, default=BOOKSTORE_FEATURES)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.matrix, args.features, args.output)
