"""Run the preregistered two-room residual-plane panel with a shared score seal."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import cv2

import run_split_or_rescan_stage5_residual_plane as trial


ROOT = Path('results/split_or_rescan/stage5_recovery_step3_residual_plane_two_rooms_20261204')
REGISTRATION = ROOT / 'preregistration.json'
LOCK = ROOT / 'confirmation_lock.json'
SEAL = ROOT / 'panel_choices.json'
require, read, freeze, sha = trial.require, trial.read, trial.freeze, trial.sha


def qualified(registration):
    ranks = []
    for entry in registration['dev_source_order']:
        rank = entry['rank']
        path = ROOT / f'rank{rank:02d}_screen/source_disposition.json'
        if not path.exists():
            break
        if read(path)['qualified']:
            ranks.append(rank)
        if len(ranks) == registration['development_panel_size']:
            break
    return ranks


def room(rank, registration, require_prior_dispositions=True):
    confirmation = rank == registration['reserved_confirmation']['rank']
    if confirmation:
        lock = read(LOCK)
        require(lock['reserved_scene'] == registration['reserved_confirmation']['scene'], 'Wrong reserve')
        for path, digest in lock['sha256'].items():
            trial.replay.matrix.check_file(Path(path), digest)
        entry = registration['reserved_confirmation']
    else:
        entry = next(e for e in registration['dev_source_order'] if e['rank'] == rank)
        prior = registration['dev_source_order'][:registration['dev_source_order'].index(entry)]
        if require_prior_dispositions:
            require(all((ROOT / f"rank{e['rank']:02d}_screen/source_disposition.json").is_file()
                        for e in prior), 'An earlier source rank lacks a disposition')
    base = ROOT / f'rank{rank:02d}_screen'
    revisions = sorted(base.glob('revision*/roles.json'), key=lambda path: int(path.parent.name[8:]))
    if revisions:
        base = revisions[-1].parent
    roles = read(base / 'roles.json')
    spec, tracks = (base / f'source_{name}.json' for name in ('spec', 'tracks'))
    require(read(spec)['scene'] == entry['scene'], 'Wrong physical room')
    source = trial.shared.intake.Source(roles['slug'], base / 'fit_source', spec, tracks,
                                        roles['roles'], set(roles['close_frames']), roles['wide_reference'])
    matrix = (ROOT / ('confirmation' if confirmation else f'development/rank{rank:02d}')) / 'matrix'
    freeze(base / 'input_seal.json', {'sha256': {p.as_posix(): sha(p) for p in
                                                 (spec, tracks, base / 'roles.json', REGISTRATION)}})
    return source, matrix, confirmation


def qualify(rank, source, matrix):
    scene = trial.qualify(source, matrix)
    if source.out.parent.name.startswith('revision'):
        disposition = source.out.parent / 'source_disposition.json'
        freeze(ROOT / f'rank{rank:02d}_screen/source_disposition.json', {
            **read(disposition), 'source_revision': source.out.parent.name,
            'revision_disposition_sha256': sha(disposition),
        })
    return scene


def panel(registration):
    ranks = qualified(registration)
    require(len(ranks) == registration['development_panel_size'], 'Panel needs two qualified rooms')
    choices = {}
    for rank in ranks:
        source, matrix, _ = room(rank, registration)
        choice_path = matrix / 'residual_plane_choices.json'
        trial.seal_choices(qualify(rank, source, matrix), registration)
        choices[choice_path.as_posix()] = sha(choice_path)
    dispositions = {}
    for entry in registration['dev_source_order']:
        rank = entry['rank']
        evidence = ROOT / f'rank{rank:02d}_screen/source_disposition.json'
        dispositions[evidence.as_posix()] = sha(evidence)
        if rank == ranks[-1]:
            break
    freeze(SEAL, {'ranks': ranks, 'choices_sha256': choices,
                  'source_dispositions_sha256': dispositions,
                  'registration_sha256': sha(REGISTRATION), 'panel_runner_sha256': sha(Path(__file__))})
    outcomes = []
    for rank in ranks:
        source, matrix, _ = room(rank, registration)
        for path, digest in read(SEAL)['choices_sha256'].items():
            trial.replay.matrix.check_file(Path(path), digest)
        scene = qualify(rank, source, matrix)
        packet = trial.seal_choices(scene, registration)
        trained = trial.train(scene, packet['cases'], source)
        decision = matrix.parent / 'decision.json'
        # The previous single-room scorer also wrote a freeze on a room win.
        # Only the combined panel decision can authorize the reserve here.
        with patch.object(trial, 'freeze', side_effect=lambda path, data:
                          None if path == LOCK else freeze(path, data)):
            trial.score(scene, packet, trained, registration, False)
        outcomes.append(decision)
    results = [read(path) for path in outcomes]
    leads = [item['lead'] for item in results]
    fresh_sum = sum(leads)
    dev_sum = sum(registration['dev_historical_leads']) + fresh_sum
    freeze_ready = (max(leads) >= 1 and fresh_sum >= 0 and dev_sum >= 0
                    and all(r['policies']['candidate']['raw_exact'] >= r['native']
                            and r['policies']['candidate']['all_selected_guards']
                            and max(r['candidate_seconds_if_each_seed_charges_all_fit_feature_work'].values())
                            <= registration['per_seed_time_limit_seconds'] for r in results))
    evidence = {p.as_posix(): sha(p) for p in outcomes}
    summary = ROOT / 'panel_decision.json'
    freeze(summary, {'ranks': ranks, 'signed_leads': leads, 'fresh_summed_lead': fresh_sum,
                     'development_summed_lead': dev_sum, 'freeze_ready': freeze_ready,
                     'room_decisions_sha256': evidence, 'panel_choices_sha256': sha(SEAL)})
    if freeze_ready:
        runtimes = [read(Path(path))['runtime'] for path in choices]
        require(runtimes[0] == runtimes[1], 'Development runtimes differ')
        dependencies = [Path(name) for name in registration['sha256']] + [
            REGISTRATION, Path(__file__), Path(trial.__file__), Path(trial.replay.__file__),
            Path(trial.shared.__file__), trial.BACKEND, SEAL, summary, *outcomes]
        freeze(LOCK, {'reserved_scene': registration['reserved_confirmation']['scene'],
                      'runtime': runtimes[0], 'sha256': {p.as_posix(): sha(p) for p in dependencies}})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('fit', 'localize', 'qualify', 'panel', 'confirm'))
    parser.add_argument('--rank', type=int)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    registration = read(REGISTRATION)
    for path, digest in registration['sha256'].items():
        trial.replay.matrix.check_file(Path(path), digest)
    trial.replay.matrix.check_file(Path(trial.__file__), registration['existing_runner_sha256'])
    with patch.multiple(trial, ROOT=ROOT, REGISTRATION=REGISTRATION, FREEZE=LOCK):
        if args.phase == 'panel':
            panel(registration)
            return
        source, matrix, confirmation = room(
            args.rank, registration, require_prior_dispositions=args.phase not in ('fit', 'localize'))
        if args.phase == 'fit':
            trial.shared.intake.build_fit(source)
        elif args.phase == 'localize':
            trial.shared.intake.localize(source)
        elif args.phase == 'qualify':
            qualify(args.rank, source, matrix)
        else:
            require(confirmation, 'Confirmation must use the locked reserve')
            scene = qualify(args.rank, source, matrix)
            packet = trial.seal_choices(scene, registration)
            require(packet['runtime'] == read(LOCK)['runtime'], 'Confirmation runtime changed')
            trained = trial.train(scene, packet['cases'], source)
            trial.score(scene, packet, trained, registration, True)


if __name__ == '__main__':
    main()
