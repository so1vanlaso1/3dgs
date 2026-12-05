"""Finish and audit runnable endpoints when the locked timed placement is infeasible."""

from math import isclose
from pathlib import Path
import re
from statistics import mean

import cv2

import run_split_or_rescan_stage5_panel_v2 as timed
import run_split_or_rescan_stage5_timed_confirmation as confirmation
from register_split_or_rescan_stage2 import read, sha
from run_split_or_rescan_exposure import freeze
from score_split_or_rescan_stage3 import read_csv


def run():
    root = confirmation.OUT
    reg = read(root / 'registration.json')
    check = timed.matrix.require
    verify = timed.matrix.check_file
    check(reg['timed_engine_registration_sha256'] == timed.verify_registration(), 'Changed timed engine')
    verify(Path(confirmation.__file__), reg['wrapper_sha256'])
    toy, floral = reg['rooms']
    toy_decision = root / toy['room_slug'] / 'confirmation_decision.json'
    check(read(toy_decision)['formal_stage5_complete'] is False, 'Reconcile toy decision first')
    decision_path = verify(Path(floral['qualification']), floral['qualification_sha256'])
    out = root / floral['room_slug']
    protocol_path = out / 'protocol.json'
    protocol = read(protocol_path)
    check(protocol['confirmation_registration_sha256'] == sha(root / 'registration.json'), 'Changed registration')
    for path, digest in protocol['script_sha256'].items():
        verify(Path(path), digest)
    room = timed.QualifiedRoom(decision_path.parent, load_fit_images=True)
    choices_path = out / 'choices.json'
    choices = read(choices_path)
    features = read(verify(out / 'features.json', choices['features_sha256']))
    check(choices['frozen_model_sha256'] == timed.MODEL_SHA, 'Changed frozen model')

    failures, receipts = {}, {}
    for seed in timed.matrix.SEEDS:
        seed_root = out / f'seed{seed}'
        warm = read(seed_root / 'warm.json')
        state = verify(seed_root / 'state.pt', warm['checkpoint_sha256'])
        verify(seed_root / 'warm.csv', warm['schedule_sha256'])
        check(all(int(r['frame']) in room.fit for r in read_csv(seed_root / 'warm.csv')), 'Non-fit warm frame')
        schedule = read(seed_root / 'schedule.json')
        check(set(schedule['core'] + schedule['extra']) <= set(room.fit), 'Non-fit replay frame')
        rng = timed.np.random.default_rng(seed + 500)
        for case in timed.matrix.CASES:
            branch = seed_root / case
            key = f'{seed}/{case}'
            try:
                timed.replay_branch(room, seed_root, seed, case, state, schedule, rng)
            except ValueError as exc:
                match = re.fullmatch(r'Insufficient split parents: (\d+)/(\d+)', str(exc))
                if not match:
                    raise
                available, required = map(int, match.groups())
                check(available < required == timed.matrix.SPLITS, 'Unexpected allocation failure')
                check(not (branch / 'receipt.json').exists(), 'Infeasible arm has an endpoint receipt')
                failures[key] = {'eligible_parents': available, 'required_parents': required,
                                 'start_sha256': sha(state), 'reason': str(exc)}
                print(f'{key} infeasible: {exc}', flush=True)
                continue
            rec = read(branch / 'receipt.json')
            index = 0 if case[1] == 'A' else 1
            word, arm = room.names[index], case[index]
            frames = room.roles[word]['wide' if arm == 'E' else 'targeted'] if arm in 'CDE' else []
            check(rec['frames'] == frames and rec['gaussians'] == timed.matrix.CAP, 'Branch frames or cap changed')
            expected = room.capture[f'{word}_{"wide" if arm == "E" else "targeted"}']['archive_seconds'] if frames else 0.0
            check(isclose(rec['capture']['archive_seconds'], expected) and
                  (0 < expected <= 4 if frames else expected == 0), 'Unexpected capture charge')
            timed.matrix.verify_timeline(read_csv(branch / 'updates.csv'), schedule, frames, timed.WARM)
            ids = rec['split'].get('parent_ids', []) + rec['split'].get('donor_ids', [])
            check(len(ids) == len(set(ids)) == (32 if arm in 'BD' else 0), 'Bad split receipt')
            receipts[key] = rec

    check(bool(failures) and len(receipts) + len(failures) == 27, 'Reconcile branch dispositions')
    release_path = out / 'infeasible_score_release.json'
    freeze(release_path, {'protocol_sha256': sha(protocol_path), 'choices_sha256': sha(choices_path),
                          'runner_sha256': sha(Path(__file__)), 'infeasible': failures,
                          'model_sha256': {key: rec['sha256']['model.pt'] for key, rec in receipts.items()}})
    room.load_scores()
    observed = {}
    for key, rec in receipts.items():
        seed, case = key.split('/')
        branch = out / f'seed{seed}' / case
        model = verify(branch / 'model.pt', rec['sha256']['model.pt'])
        params = timed.torch.load(model, map_location='cuda', weights_only=True)
        timed.matrix.score_endpoint(branch, room, params)
        del params
        native = {r['frame']: r for r in read_csv(branch.parent / 'AA/room.csv')}
        actual = {r['frame']: r for r in read_csv(branch / 'room.csv')}
        check(set(map(int, actual)) == set(map(int, native)) == set(room.room) and len(actual) == 25 and
              all(actual[f]['valid_pixels'] == native[f]['valid_pixels'] for f in actual), 'Context mask changed')
        deltas = [float(r['off_target_psnr_db']) - float(native[f]['off_target_psnr_db']) for f, r in actual.items()]
        rows = read_csv(branch / 'detail.csv')
        for word in room.names:
            word_rows = [r for r in rows if r['side'] == word]
            check(len(word_rows) == 2 and {int(r['frame']) for r in word_rows} == set(room.roles[word]['score']),
                  'Text reference frames changed')
            for r in word_rows:
                frame = int(r['frame'])
                check(r['reference_sha256'] == room.records[word][frame]['reference_crop_sha256'], 'Crop ref mismatch')
                verify(branch / f'{word}_{frame:04d}.png', r['crop_sha256'])
        observed[key] = {'exact': sum(int(r['ocr_exact']) for r in rows), 'mean_context_db': mean(deltas),
                         'worst_context_db': min(deltas), 'room_pass': mean(deltas) >= -.10 and min(deltas) >= -.50,
                         'room_sha256': sha(branch / 'room.csv'), 'text_sha256': sha(branch / 'detail.csv')}

    def summarize(case, policy):
        keys = [f'{seed}/{case}' for seed in timed.matrix.SEEDS]
        charges = []
        for key in keys:
            if key in receipts:
                seed = int(key.split('/')[0])
                feat = {r['artifact']: r for r in features if int(r['seed']) == seed}
                charges.append(timed.action_charge(receipts[key], feat, choices['decision_seconds'].get(policy, 0), policy))
        eligible = len(charges) == 3 and all(observed[key]['room_pass'] for key in keys) and all(
            charge['charged_seconds'] <= 180 for charge in charges)
        exact = sum(observed[key]['exact'] for key in keys) if len(charges) == 3 else None
        return {'case': case, 'scored_seeds': len(charges), 'passes_all_guards': eligible, 'exact': exact,
                'fallback_exact': exact if eligible else native_exact,
                'max_charged_seconds': max((r['charged_seconds'] for r in charges), default=None)}

    native_exact = sum(observed[f'{seed}/AA']['exact'] for seed in timed.matrix.SEEDS)
    policies = {name: summarize(case, name) for name, case in choices['cases'].items()}
    strongest = max(timed.folds.BASELINES, key=lambda name: policies[name]['fallback_exact'])
    oracle_cases = {case: summarize(case, 'timed_oracle') for case in timed.matrix.CASES}
    oracle = max((p for p in oracle_cases.values() if p['passes_all_guards']), key=lambda p: p['exact'])
    check(choices['cases']['frozen_predictor'] == choices['cases']['native'] == 'AA', 'Unexpected candidate choice')
    decision = out / 'infeasible_matrix_decision.json'
    freeze(decision, {'scheduled_endpoints': 27, 'scored_endpoints': len(receipts),
                      'matrix_complete': False, 'formal_stage5_complete': False, 'infeasible': failures,
                      'score_release_sha256': sha(release_path), 'native_exact': native_exact, 'policies': policies,
                      'strongest_fixed_diagnostic': strongest, 'best_fully_eligible_case': oracle,
                      'all_cases': oracle_cases, 'scored_branches': observed})
    freeze(root / 'decision.json', {'audited_complete_rooms': [toy['room_slug']], 'infeasible_rooms': [floral['room_slug']],
                                   'formal_stage5_complete': False, 'stage6_ready': False,
                                   'room_decisions': {toy['room_slug']: sha(toy_decision), floral['room_slug']: sha(decision)}})
    print(f'Floral scored {len(receipts)}/27, Native {native_exact}/12, best eligible '
          f'{oracle["case"]} {oracle["exact"]}/12; full confirmation infeasible.', flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    run()
