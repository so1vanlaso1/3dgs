"""Run the original one-room Stage 5 gate on the two unused timed candidates."""

from argparse import ArgumentParser
from pathlib import Path

import cv2

import run_split_or_rescan_stage5_panel_v2 as timed
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze
from score_split_or_rescan_stage3 import read_csv


INTAKE = timed.OUT_ROOT / 'stage5_timed_panel_v2_20261202/decision.json'
TRACKER = Path('plan-splitorrescan.md')
OUT = timed.OUT_ROOT / 'stage5_timed_single_room_confirmation_20261203'


def register():
    OUT.mkdir(exist_ok=True, parents=True)
    prior = read(INTAKE)
    rooms = prior['source_qualified_rooms_in_queue_order']
    timed.matrix.require(prior['branches_run'] == 0 and not prior['reconstruction_scores_released'] and len(rooms) == 2,
                         'Timed sources already scored or intake changed')
    timed.matrix.require([r['rank'] for r in rooms] == [1, 51], 'Unexpected prior candidate order')
    for source in rooms:
        q = timed.matrix.check_file(Path(source['qualification']), source['qualification_sha256'])
        doc = read(q)
        timed.matrix.require(doc['qualified'] and doc['scene'] == source['scene'] and len(doc['room']) == 25,
                             f'Unqualified room {source["room_slug"]}')
    rules = {'min_lead_over_best_fixed_exact': 1, 'min_room_gain_vs_native': 0, 'max_photo_seconds': 4,
             'max_action_seconds': 180, 'max_mean_psnr_loss_db': .1, 'max_worst_psnr_loss_db': .5,
             'eligible_seed_count': 3, 'comparator_set': list(timed.folds.BASELINES)}
    freeze(OUT / 'registration.json', {
        'purpose': 'original one-room confirmation; separate from the closed six-room intake',
        'freshness': 'source-screened only; both registered in prior queue order before reconstruction',
        'recipe': 'unchanged pinned timed replay and policy evaluator',
        'score_release': 'one full sealed 27-branch matrix per room, tested independently',
        'success': 'at least one independent room meets every original criterion; report all candidates',
        'source_intake_sha256': sha(INTAKE), 'timed_engine_registration_sha256': timed.verify_registration(),
        'stage5_tracker_sha256_at_registration': sha(TRACKER), 'wrapper_sha256': sha(Path(__file__)),
        'frozen_model_sha256': sha(timed.matrix.check_file(timed.MODEL_PATH, timed.MODEL_SHA)),
        'rules': rules, 'rooms': rooms,
    })
    return rooms


def train(qdir, out):
    # Use the previously locked room engine without the closed panel's six-room activation rule.
    room = timed.QualifiedRoom(qdir, load_fit_images=True)
    out.mkdir(exist_ok=True)
    freeze(out / 'protocol.json', {
        **timed.matrix.PROTOCOL, 'cases': list(timed.matrix.CASES), 'panels': list(room.names),
        'seeds': list(timed.matrix.SEEDS), 'scene': room.scene, 'room_slug': room.slug,
        'roles': room.roles, 'fit': room.fit, 'room': room.room, 'capture': room.capture,
        'size': list(timed.SIZE), 'warm': timed.WARM, 'development_only': False,
        'qualification_sha256': sha(qdir / 'decision.json'), 'frozen_model_sha256': timed.MODEL_SHA,
        'confirmation_registration_sha256': sha(OUT / 'registration.json'),
        'script_sha256': {str(Path(p)): sha(Path(p)) for p in (timed.__file__, __file__, timed.screener.__file__,
                          timed.matrix.__file__, timed.policy.__file__, timed.folds.__file__, timed.features.__file__,
                          timed.courtyard.__file__)},
    })
    initial = room.initial()
    features, state_inputs = [], []
    for seed in sorted(timed.matrix.SEEDS):
        root = out / f'seed{seed}'
        state = timed.warm(room, seed, root, initial)
        rng = timed.np.random.default_rng(seed + 500)
        ordered = timed.sort_fit(rng, room.fit, 1100).tolist()
        schedule = {'core': ordered[:1000], 'extra': ordered[1000:]}
        freeze(root / 'schedule.json', schedule)
        path = root / 'features.json'
        if not path.exists():
            params, optimizers, _ = timed.restore(state, rng)
            write(path, room.measure(state, seed, params))
            del params, optimizers
        features.extend(read(path))
        state_inputs.append((seed, root, state, schedule, rng))
    freeze(out / 'features.json', features)
    timed.freeze_choices(out, features, room, read(timed.MODEL_PATH))
    for seed, root, state, schedule, rng in state_inputs:
        for case in timed.matrix.CASES:
            timed.replay_branch(room, root, seed, case, state, schedule, rng)


def evaluate(out):
    policy_path, audit_path = out / 'policy_scores.csv', out / 'matrix_audit.json'
    rows = {r['policy']: r for r in read_csv(policy_path)}
    model = rows['frozen_predictor']
    strongest = max(timed.folds.BASELINES, key=lambda name: int(rows[name]['guarded_exact']))
    lead = int(model['guarded_exact']) - int(rows[strongest]['guarded_exact'])
    gain = int(model['raw_exact']) - int(model['native_exact'])
    guards = model['every_guard'] == 'True' and int(model['eligible_seeds']) == 3
    timed.matrix.require(read(audit_path)['branches'] == 27, 'Timed matrix audit incomplete')
    data = {'exact_lead': lead, 'native_gain_exact': gain, 'all_selected_guards_pass': guards,
            'candidate': model, 'strongest_fixed': rows[strongest], 'strongest_fixed_name': strongest,
            'oracle': rows['timed_oracle'], 'formal_stage5_complete': lead >= 1 and gain >= 0 and guards,
            'audit_sha256': sha(audit_path), 'policy_scores_sha256': sha(policy_path)}
    freeze(out / 'confirmation_decision.json', data)
    print(f'{out.name}: predictor {model["guarded_exact"]}/12, strongest fixed '
          f'{rows[strongest]["guarded_exact"]}/12, gate pass={data["formal_stage5_complete"]}', flush=True)
    return data


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('seal', 'run'))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    rooms = register()
    if args.mode == 'run':
        decisions = {}
        for source in rooms:
            qdir = Path(source['qualification']).parent
            out = OUT / source['room_slug']
            train(qdir, out)
            timed.score_room(qdir, out)
            decisions[source['room_slug']] = evaluate(out)
        passed = [name for name, decision in decisions.items() if decision['formal_stage5_complete']]
        freeze(OUT / 'decision.json', {'completed_rooms': list(decisions), 'passing_rooms': passed,
                                      'formal_stage5_complete': bool(passed), 'stage6_ready': bool(passed),
                                      'confirmation_sha256': {room: sha(OUT / room / 'confirmation_decision.json')
                                                              for room in decisions}})
