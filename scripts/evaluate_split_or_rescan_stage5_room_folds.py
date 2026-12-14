"""Freeze whole-room development folds and compare paired allocation policies."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import evaluate_split_or_rescan_stage5_room_transfer as transfer
import run_split_or_rescan_stage5 as policy
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage5_matrix import CASES


ROOT = policy.ROOT
COUNTER = ROOT / 'stage5_counter_matrix_20261201'
OUT = ROOT / 'stage5_whole_room_folds_20261201'
ROOMS = {**transfer.ROOMS, 'counter': (COUNTER, ('carton','jar'))}
BASELINES = ('native', 'split', 'targeted', 'combined', 'wide', 'frequency', 'coverage',
             'residual_targeted')
OPTICAL = ('stroke_px', 'footprint_over_stroke', 'residual')
OCCLUSION_COLUMNS = ('stroke_px', 'sharpness', 'residual', policy.FOREGROUND)
MIN_READS = 1


def case_for(names, detail, arm):
    return 'AA' if arm == 'A' else arm+'A' if detail == names[0] else 'A'+arm


def outcomes(room, joint=False):
    folder, names = ROOMS[room]
    verification = policy.read(folder/'verification.json')['sha256']
    for file in ('per_seed.csv','room_pairs.csv','text_scores.csv'):
        if policy.sha(folder/file) != verification[file]:
            raise ValueError(f'Edited metric {folder/file}')
    observed = policy.unique(policy.rows(folder/'per_seed.csv'),'seed','case')
    labels, cases = [], {}
    for case in CASES:
        replica = [observed[str(seed),case] for seed in sorted(policy.SEEDS)]
        capture_times = []
        if any(arm in 'CDE' for arm in case):
            for seed in sorted(policy.SEEDS):
                receipt = folder / f'seed{seed}' / case / 'receipt.json'
                key = receipt.relative_to(folder).as_posix()
                if policy.sha(receipt) != verification[key]:
                    raise ValueError(f'Edited capture receipt {receipt}')
                record = policy.read(receipt)
                capture_times.append(record.get('capture', record).get('archive_seconds'))
        cases[case] = {
            'case':case, 'exact':sum(int(row[f'{s}_exact']) for row in replica for s in names),
            'room_pass':all(row['room_pass']=='True' for row in replica),
            'runtime_pass':all(row['time_pass']=='True' for row in replica),
            'worst_view_db':min(float(row['room_worst_delta_db']) for row in replica),
            'mean_delta_db':mean(float(row['room_mean_delta_db']) for row in replica),
            'case_seconds':max(float(row['seconds']) for row in replica),
            'capture_time_known':all(t is not None for t in capture_times),
            'capture_budget_pass':all(t is not None and 0 < t <= policy.BUDGET['archive_seconds'] for t in capture_times),
        }
        for row in replica:
            seed = row['seed']
            base = observed[seed,'AA']
            for j,name in enumerate(names):
                arm = case[j]
                if arm == 'A' and case != 'AA':
                    continue
                observed_exact, native_exact, views = int(row[f'{name}_exact']), int(base[f'{name}_exact']), 2
                if joint:
                    observed_exact = sum(int(row[f'{side}_exact']) for side in names)
                    native_exact = sum(int(base[f'{side}_exact']) for side in names)
                    if not eligible(cases[case]):
                        observed_exact = native_exact
                    views = 4
                labels.append(policy.label('matched',room,name,seed,arm,observed_exact,
                    native_exact,views,float(row[f'{name}_cer']),
                    (float(row['room_mean_delta_db']),float(row['room_worst_delta_db']),row['room_pass']=='True'),
                    120064,16 if arm in 'BD' else 0,2 if arm in 'CDE' else 0,float(row['seconds']),None))
    return labels,cases


def checked_features(source):
    packet = policy.read(source)
    for name, digest in packet['input_sha256'].items():
        if policy.sha(Path(name)) != digest:
            raise ValueError(f'Edited feature input {name}')
    return packet['features']


def feature_data(previous, patio_packet):
    inputs = {str(previous):policy.sha(previous)}
    all_rows = list(checked_features(previous))
    if 'courtyard' in ROOMS:
        patio = ROOMS['courtyard'][0]
        if patio_packet is None:
            raise ValueError('Patio folds require the separately measured initial-fit feature packet')
        patio_rows = checked_features(patio_packet)
        for row in patio_rows:
            state = patio / f"seed{row['seed']}" / 'state.pt'
            if row['roi'] != 'initial_fit_manual' or row['checkpoint_sha256'] != policy.sha(state):
                raise ValueError(f'Patio feature checkpoint mismatch {state}')
        inputs[str(patio_packet)] = policy.sha(patio_packet)
        all_rows.extend(patio_rows)
    if 'counter' not in ROOMS:
        return all_rows, inputs
    for seed in sorted(policy.SEEDS):
        root = COUNTER/f'seed{seed}'
        verified = policy.read(root/'warm.json')['checkpoint_sha256']
        state, source = root/'state.pt', root/'features.json'
        if policy.sha(state) != verified:
            raise ValueError(f'Edited Counter checkpoint {state}')
        rows = policy.read(source)
        if any(row['checkpoint_sha256'] != verified for row in rows):
            raise ValueError(f'Counter feature input mismatch {source}')
        inputs[str(source)] = policy.sha(source)
        all_rows.extend({**dict.fromkeys(policy.FULL), **row} for row in rows)
    return all_rows,inputs


def profiles(features, room):
    results = {}
    for detail in ROOMS[room][1]:
        rows = [r for r in features if r['session']==room and r['artifact']==detail]
        if len(rows)!=3 or {r['seed'] for r in rows}!=policy.SEEDS:
            raise ValueError(f'Incomplete feature data for {room}/{detail}')
        results[detail] = {f:mean(r[f] for r in rows) if all(r.get(f) is not None for r in rows) else None
                           for f in (*policy.FULL,policy.FOREGROUND,'best_width_fraction')}
    return results


def baseline_cases(room, data):
    names = ROOMS[room][1]
    narrow = min(names,key=lambda name:data[name]['best_width_fraction'])
    broad = max(names,key=lambda name:data[name]['best_width_fraction'])
    residual = max(names,key=lambda name:data[name]['residual'] or 0.)
    return {'native':'AA', **{name:case_for(names,narrow,a) for name,a in
                              zip(('split','targeted','combined','wide'),'BCDE')},
            'frequency':case_for(names,narrow,policy.optical_rule(data[narrow])),
            'coverage':case_for(names,broad,'E'),
            'residual_targeted':case_for(names,residual,'C')}


def ridge_choices(room, data, model, exploratory=False):
    names = ROOMS[room][1]
    raw, guard, forecasts = {},{},{}
    for detail,row in data.items():
        predictions, domain = policy.predict(model,row)
        if exploratory:
            acceptable = {arm: gain for arm, gain in predictions.items()
                          if domain and row[policy.FOREGROUND] is not None
                          and model['arms'][arm]['positive_training_sessions'] > 0 and gain >= policy.MIN_GAIN}
        else:
            acceptable = policy.gained(predictions,model,domain)
        for arm,gain in predictions.items():
            case = case_for(names,detail,arm)
            forecasts[case] = {'gain':gain,'in_domain':domain}
            if gain>=policy.MIN_GAIN:
                raw[case] = gain
            if arm in acceptable:
                guard[case] = acceptable[arm]
    return max(raw,key=raw.get,default='AA'), max(guard,key=guard.get,default='AA'),forecasts


def eligible(observed):
    return observed['room_pass'] and observed['runtime_pass']


def guarded_reads(cases, case):
    return cases[case]['exact'] if eligible(cases[case]) else cases['AA']['exact']


def run(out, joint_ablation=False, *, feature_packet=None, patio_packet=None, occlusion=False):
    out.mkdir(exist_ok=True,parents=True)
    features,digests = feature_data(feature_packet or ROOT/'stage5_room_transfer_20261201/features.json', patio_packet)
    tables, frozen, predictions = [],{},[]
    all_cases = {}
    for test in ROOMS:
        train = [room for room in ROOMS if room != test]
        training = {room:outcomes(room,joint=joint_ablation) for room in train}
        labels = [r for room in train for r in training[room][0]]
        units = policy.join_features(labels,features)
        actions = 'BCDE' if joint_ablation or 'courtyard' in ROOMS else 'BCD'
        use_stage5 = all(r['features'].get(policy.FOREGROUND) is not None for r in units)
        model = (policy.ridge(units, actions=actions, columns=policy.STAGE5_COLUMNS,
                              alpha=policy.STAGE5_ALPHA, z_limit=policy.STAGE5_Z_LIMIT)
                 if use_stage5 else policy.ridge(units, actions=actions))
        reduced = policy.ridge(units, actions=actions, columns=OPTICAL)
        train_totals = {name:0 for name in BASELINES}
        for room in train:
            cases = training[room][1]
            for name,choice in baseline_cases(room,profiles(features,room)).items():
                train_totals[name] += guarded_reads(cases,choice)
        baseline = max(BASELINES,key=train_totals.get)
        profile = profiles(features,test)
        choices = baseline_cases(test,profile)
        raw,safe,raw_preds = ridge_choices(test,profile,model)
        reduced_raw,reduced_safe,reduced_preds = ridge_choices(test,profile,reduced)
        choices.update(train_selected_simple=choices[baseline],ridge_raw=raw,ridge_guarded=safe,
                       optical_ridge_raw=reduced_raw,optical_ridge_guarded=reduced_safe)
        packet = {'test_room':test, 'train_rooms':train, 'joint_room_gain_response':joint_ablation, 'train_labels_sha256':
                  {room:policy.sha(ROOMS[room][0]/'per_seed.csv') for room in train},
                  'chosen_simple':baseline,'training_baseline_exact':train_totals,'test_profiles':profile,
                  'choices':choices, 'full_ridge':model,'optical_ridge':reduced,
                  'predictions':{'full':raw_preds,'optical':reduced_preds},'feature_sha256':digests,
                  'runtime_fallback':'use native after room/run guard violation',
                  'counter_scope':'archived pool, capture seconds unverified'}
        if occlusion:
            # The Counter archive has no compatible foreground measurements.
            # Keep its labels in the main sensitivity folds and exclude missing rows from this ablation.
            supported = [row for row in units if row['features'].get(policy.FOREGROUND) is not None]
            for prefix, columns in (('occlusion_ridge', OCCLUSION_COLUMNS),
                                    ('matched_ridge', OCCLUSION_COLUMNS[:-1])):
                candidate = policy.ridge(supported, actions='BCDE', columns=columns, alpha=2., z_limit=2.)
                candidate_profile = {name: row for name, row in profile.items() if row.get(policy.FOREGROUND) is not None}
                raw_case, safe_case, forecasts = ridge_choices(test, candidate_profile, candidate, exploratory=True)
                choices.update({f'{prefix}_raw': raw_case, f'{prefix}_guarded': safe_case})
                packet.update({prefix: candidate, f'{prefix}_predictions': forecasts})
        freeze(out/f'holdout_{test}.json',packet)
        frozen[test] = policy.sha(out/f'holdout_{test}.json')
        # Held-out scores enter this fold only after its choices are frozen.
        _,cases = outcomes(test)
        all_cases[test] = cases
        oracle = max((c for c in CASES if eligible(cases[c])),key=lambda c:cases[c]['exact'])
        timed_oracle = max((c for c in CASES if eligible(cases[c]) and cases[c]['capture_budget_pass']),
                           key=lambda c:cases[c]['exact'])
        for name,choice in {**choices,'oracle':oracle,'timed_oracle':timed_oracle}.items():
            raw_count = cases[choice]['exact']
            effective = guarded_reads(cases,choice)
            tables.append({'room':test,'policy':name,**cases[choice],'guarded_exact':effective,
                           'exact_gain_vs_native':effective-cases['AA']['exact'],'oracle_regret':cases[oracle]['exact']-effective,
                           'timed_oracle_regret':cases[timed_oracle]['exact']-effective,
                           'exact_gain_vs_train_selected_simple':effective-guarded_reads(cases,choices['train_selected_simple'])})
            if name in ('ridge_raw','optical_ridge_raw','occlusion_ridge_raw','matched_ridge_raw'):
                source = {'ridge_raw': raw_preds, 'optical_ridge_raw': reduced_preds}
                if occlusion:
                    source.update(occlusion_ridge_raw=packet['occlusion_ridge_predictions'],
                                  matched_ridge_raw=packet['matched_ridge_predictions'])
                for option, forecast in source[name].items():
                    predictions.append({'room':test,'predictor':name,'case':option,**forecast,
                                        'measured_room_read_gain':cases[option]['exact']-cases['AA']['exact']})
    policy.table(out/'policy_by_room.csv',tables)
    policy.table(out/'prediction_errors.csv',predictions)
    grouped = policy.group(tables,'policy')
    summary = [{'policy':name,'exact_total':sum(r['guarded_exact'] for r in rows),
                'exact_gain_vs_native':sum(r['exact_gain_vs_native'] for r in rows),
                'worst_room_loss_reads':min(r['exact_gain_vs_native'] for r in rows),
                'rooms_selected_pass':sum(eligible(r) for r in rows),
                'capture_budget_known_rooms':sum(r['capture_time_known'] for r in rows),
                'total_oracle_regret':sum(r['oracle_regret'] for r in rows)} for (name,),rows in grouped.items()]
    policy.table(out/'policy_summary.csv',summary)
    by_name = {row['policy']:row for row in summary}
    strongest = max((*BASELINES,'train_selected_simple'),key=lambda name:by_name[name]['exact_total'])
    advanced = by_name['ridge_guarded']
    meets_gain = advanced['exact_total'] >= by_name[strongest]['exact_total']+MIN_READS
    selected = [r for r in tables if r['policy']=='ridge_guarded']
    all_guards = all(eligible(r) and r['capture_budget_pass'] for r in selected)
    no_harm = advanced['worst_room_loss_reads']>=0
    development_only = 'courtyard' in ROOMS and policy.read(ROOMS['courtyard'][0]/'protocol.json')['development_only']
    complete = meets_gain and all_guards and no_harm and not joint_ablation and not development_only
    decision = {'rooms':list(ROOMS),'physical_text_targets':sum(len(x[1]) for x in ROOMS.values()),
                'frozen_folds':frozen,'strongest_simple_measured':strongest,'strongest_simple_result':by_name[strongest],
                'prespecified_guarded_ridge':advanced,'reduced_ridge_diagnostic':by_name['optical_ridge_guarded'],
                'gain_check':meets_gain,'every_guard_check':all_guards,'no_text_loss_against_native':no_harm,
                'formal_stage5_complete':complete,
                'courtyard_development_only':development_only,
                'exploratory_joint_room_gain_response':joint_ablation,
                'stage6_ready':complete,'policy_runs_tested':len(tables),'runner_sha256':policy.sha(Path(__file__)),
                'ridge_implementation_sha256':policy.sha(Path(policy.__file__))}
    if complete:
        all_units = policy.join_features([r for room in ROOMS for r in outcomes(room, joint=joint_ablation)[0]], features)
        frozen_model = policy.ridge(
            all_units, actions='BCDE' if 'courtyard' in ROOMS else 'BCD',
            columns=policy.STAGE5_COLUMNS, alpha=policy.STAGE5_ALPHA, z_limit=policy.STAGE5_Z_LIMIT,
        )
        freeze(out/'frozen_model.json', {
            'model': frozen_model, 'min_gain': policy.MIN_GAIN, 'budgets': policy.BUDGET, 'rooms': list(ROOMS),
            'feature_sha256': digests, 'labels_sha256': {r: policy.sha(ROOMS[r][0]/'per_seed.csv') for r in ROOMS},
            'runner_sha256': policy.sha(Path(__file__)), 'ridge_implementation_sha256': policy.sha(Path(policy.__file__)),
        })
        decision['frozen_model_sha256'] = policy.sha(out/'frozen_model.json')
    if occlusion:
        candidate = by_name['occlusion_ridge_guarded']
        candidate_rows = [r for r in tables if r['policy']=='occlusion_ridge_guarded']
        decision['exploratory_occlusion'] = {
            **candidate,
            'gain_check':candidate['exact_total'] >= by_name[strongest]['exact_total']+MIN_READS,
            'every_guard_check':all(eligible(r) and r['capture_budget_pass'] for r in candidate_rows),
            'no_text_loss_against_native':candidate['worst_room_loss_reads']>=0,
        }
    policy.write(out/'decision.json',decision)
    policy.write(out/'room_cases.json',all_cases)
    policy.write(out/'verification.json',{'sha256':{p.name:policy.sha(p) for p in out.iterdir()
                                                   if p.is_file() and p.name!='verification.json'}})
    print(decision,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--repaired-counter',action='store_true')
    parser.add_argument('--joint-room-response',action='store_true')
    parser.add_argument('--courtyard', type=Path)
    parser.add_argument('--feature-packet', type=Path)
    parser.add_argument('--patio-feature-packet', type=Path)
    parser.add_argument('--occlusion', action='store_true')
    args=parser.parse_args()
    if args.repaired_counter:
        ROOMS['counter'] = (COUNTER.with_name('stage5_counter_repaired_matrix_20261201'),ROOMS['counter'][1])
    elif args.courtyard:
        ROOMS.pop('counter')
    if args.courtyard:
        ROOMS['courtyard'] = (args.courtyard, ('visit_map', 'movers'))
    if args.occlusion and not args.feature_packet:
        parser.error('--occlusion requires a measured --feature-packet')
    if args.courtyard and not args.patio_feature_packet:
        parser.error('--courtyard requires --patio-feature-packet')
    run(args.output,args.joint_room_response,feature_packet=args.feature_packet,
        patio_packet=args.patio_feature_packet,occlusion=args.occlusion)
