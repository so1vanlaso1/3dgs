"""Drive the frozen development-first Stage 5 batch for the two sealed development rooms.

This orchestrator only composes already-verified machinery; it adds no new training code:

  verify   (CPU)  registration seal, green CPU preflight, runner lock, loader parity,
                  manifest/roster consistency and the full batch plan.
  seal     (GPU)  per room: warm-up, feature measurement, allocation and the sealed
                  residual-plane choices via run_split_or_rescan_stage5_residual_plane.
  matrix   (GPU)  per room: the nine ordinary placements via the joint/original branches.
  plane    (GPU)  per room, per direction: the matched single-scale plane Combined controls
                  (plane_DA and plane_AD) via the plane-local allocation recipe.
  score    (GPU)  per room: matrix scoring, plane-endpoint scoring, the generalized two-scale
                  runner's report phase, and the persisted evaluator rows.
  decide   (CPU)  endpoint-matrix evaluation, matched-comparison audit, compute accounting
                  and the frozen development readiness gate.

The two-scale endpoints themselves are trained by
scripts/run_split_or_rescan_stage5_two_scale.py (phase fit), which this orchestrator invokes
as a subprocess so the runner's own registration, pre-score release and report freezes stay
authoritative.

No phase may run before the CPU preflight is green and the amendment is sealed.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import torch

import evaluate_split_or_rescan_stage5_endpoint_matrix as evaluator
import run_split_or_rescan_stage5_residual_plane as trial
import run_split_or_rescan_stage5_two_scale as two_scale_runner
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze


AMEND = two_scale_runner.AMENDMENT
ROOMS = AMEND / 'rooms'
ROOM_ORDER = ('rank04_play_running', 'rank06_seek_undefeated')
REGISTRATION_SCRIPT = Path('scripts/register_split_or_rescan_stage5_development_amendment_20261205.py')
PREFLIGHT_SCRIPT = Path('scripts/preflight_split_or_rescan_stage5_development_rooms.py')
RELEASE_AUDIT_SCRIPT = Path('scripts/audit_split_or_rescan_stage5_correction_released_rank30.py')
CORRECTION = Path('results/split_or_rescan/stage5_development_first_correction_20261206')
PREFLIGHT_OUTPUT = CORRECTION / 'cpu_preflight'
CORRECTION_DOCUMENT = Path('docs/STAGE5_PROTOCOL_CORRECTION_20261206.md')
EXECUTION_PLAN = CORRECTION / 'GPU_EXECUTION_COMMANDS_20261206.md'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def registration():
    return read(AMEND / 'amendment_registration.json')


def require_final_room_ids(room_ids, registered_ids=None):
    registered_ids = tuple(registered_ids or evaluator.REQUIRED_ROOM_IDS)
    require(len(room_ids) == len(registered_ids) and len(set(room_ids)) == len(room_ids)
            and len(set(registered_ids)) == len(registered_ids)
            and set(room_ids) == set(registered_ids),
            f'Final decision requires exactly the registered room identities {registered_ids}')


def selected(args):
    manifest = read(two_scale_runner.MANIFEST)
    ids = [entry['room'] for entry in manifest['rooms']]
    return [args.room] if args.room else ids


def room_scene(room_id, out_directory=None):
    """Rebuild the sealed source handle and (optionally) the CPU loader for one room."""
    directory = ROOMS / room_id
    roles = read(directory / 'roles.json')
    source = trial.shared.intake.Source(roles['slug'], directory / 'fit_source',
                                        directory / 'source_spec.json', directory / 'source_tracks.json',
                                        roles['roles'], set(roles['close_frames']),
                                        roles['wide_reference'])
    scene = None
    if out_directory is not None:
        out_directory.mkdir(parents=True, exist_ok=True)
        scene = trial.shared.confirmation.ConfirmationScene(source, out_directory)
    return source, scene


def batch_plan():
    """Seal both choices before any replay and score only after both rooms finish."""
    py = sys.executable
    plan = [f'{py} scripts/preflight_split_or_rescan_stage5_development_rooms.py --output-dir {PREFLIGHT_OUTPUT.as_posix()}',
            f'{py} scripts/run_split_or_rescan_stage5_development_batch.py verify']
    for room in ROOM_ORDER:
        plan += [f'{py} scripts/run_split_or_rescan_stage5_development_batch.py seal --room {room}']
    plan += [f'{py} scripts/run_split_or_rescan_stage5_development_batch.py verify-choices']
    for room in ROOM_ORDER:
        plan += [f'{py} scripts/run_split_or_rescan_stage5_development_batch.py matrix --room {room}',
                 f'{py} scripts/run_split_or_rescan_stage5_development_batch.py plane --room {room}',
                 f'{py} scripts/run_split_or_rescan_stage5_two_scale.py fit --room {room}']
    for room in ROOM_ORDER:
        plan += [f'{py} scripts/run_split_or_rescan_stage5_development_batch.py score --room {room}']
    plan += [f'{py} scripts/run_split_or_rescan_stage5_development_batch.py decide']
    return plan


def phase_verify(args):
    results = {'amendment': registration()['amendment'], 'checks': []}

    def note(name, ok, detail=''):
        results['checks'].append({'check': name, 'ok': bool(ok), 'detail': str(detail)[:500]})
        require(ok, f'verify failed: {name}: {detail}')

    reg = registration()
    for name, digest in reg['sealed_artifacts_sha256'].items():
        path = AMEND / name
        note(f'seal:{name}', path.is_file() and sha(path) == digest)
    preflight = read(PREFLIGHT_OUTPUT / 'preflight_results.json')
    note('preflight_green', preflight['all_passed']
         and not any(row['status'] != 'pass' for row in preflight['checks']))
    lock = read(PREFLIGHT_OUTPUT / 'amendment_runner_lock.json')
    note('runner_lock_current',
         lock['generalized_runner_sha256'] == sha(Path(two_scale_runner.__file__))
         and lock['registration_script_sha256'] == sha(REGISTRATION_SCRIPT)
         and lock['preflight_script_sha256'] == sha(PREFLIGHT_SCRIPT)
         and lock['evaluator_sha256'] == sha(Path(evaluator.__file__))
         and lock['batch_script_sha256'] == sha(Path(__file__))
         and lock['released_score_audit_sha256'] == sha(RELEASE_AUDIT_SCRIPT)
         and lock['correction_document_sha256'] == sha(CORRECTION_DOCUMENT)
         and lock['execution_plan_sha256'] == sha(EXECUTION_PLAN))
    two_scale_runner.verify_math_unchanged()
    note('two_scale_math_unchanged', True)
    manifest = read(two_scale_runner.MANIFEST)
    note('manifest_rooms', sorted(entry['room'] for entry in manifest['rooms'])
         == sorted(reg['development_rooms_locked']))
    for entry in manifest['rooms']:
        directory, scene = room_scene(entry['room'], ROOMS / entry['room'] / 'matrix')
        note(f'loader_parity:{entry["room"]}',
             list(scene.words) == entry['words_sealed_order'] and len(scene.context) == 25)
        for seed in evaluator.SEEDS:
            slots = {(s['family'], s['case']) for s in manifest['endpoint_slots']
                     if s['room'] == entry['room'] and s['seed'] == seed}
            expected = {('ordinary', case) for case in evaluator.ORDINARY_CASES}
            expected |= {('two_scale_plane', case) for case in evaluator.DIRECTIONS}
            expected |= {('single_scale_plane_control', 'RESIDUAL_SELECTED')}
            note(f'slots:{entry["room"]}/seed{seed}', slots == expected)
    results['plan'] = batch_plan()
    print(json.dumps(results, indent=1))
    return results


def phase_verify_choices(args):
    manifest = read(two_scale_runner.MANIFEST)
    verified = two_scale_runner.verify_choice_seals(manifest)
    checks, dose_failures = [], []
    for entry in manifest['rooms']:
        room = entry['room']
        directory = ROOMS / room / 'matrix'
        packet = read(directory / 'residual_plane_choices.json')
        expected_cases = set(evaluator.DIRECTIONS)
        scene_words = entry['words_sealed_order']
        for seed in evaluator.SEEDS:
            folder = directory / f'seed{seed}'
            allocation = read(folder / 'allocation.json')
            schedule_path, warm_path = folder / 'schedule.json', folder / 'warm.pt'
            require(schedule_path.is_file() and warm_path.is_file(),
                    f'{room}/seed{seed}: schedule or warm state is missing')
            check = {'room': room, 'seed': seed, 'schedule_sha256': sha(schedule_path),
                     'warm_sha256': sha(warm_path), 'allocation_sha256': sha(folder / 'allocation.json'),
                     'words': {}}
            for word in scene_words:
                row = allocation.get(word, {})
                parents, donors = row.get('parents', []), row.get('donors', [])
                realized = int(row.get('realized_splits', min(len(parents), len(donors))))
                check['words'][word] = {'realized_splits': realized,
                                        'parents': len(parents), 'donors': len(donors)}
                if not (realized == evaluator.SPLIT_DOSE
                        and len(parents) == evaluator.SPLIT_DOSE
                        and len(donors) == evaluator.SPLIT_DOSE):
                    dose_failures.append({'room': room, 'seed': seed, 'word': word,
                                          'realized_splits': realized,
                                          'parents': len(parents), 'donors': len(donors)})
            checks.append(check)
        require(packet['cases'].get('candidate') in expected_cases
                and packet['cases'].get('fixed_plane_combined') in expected_cases,
                f'{room}: sealed plane choices do not identify registered fixture directions')
    report = {'amendment': registration()['amendment'], 'verified_choice_seals': verified,
              'checks': checks,
              'allocation_sha256': {f"{row['room']}|{row['seed']}": row['allocation_sha256']
                                   for row in checks},
              'all_allocations_realize_16': not dose_failures,
              'dose_failures': dose_failures}
    freeze(CORRECTION / 'choice_and_dose_preflight.json', report)
    require(not dose_failures,
            f'Allocation dose is infeasible; outcome recorded and no replay started: {dose_failures}')
    print(json.dumps({'verified_rooms': sorted(verified), 'seed_allocations': len(checks),
                      'directions_per_room': sorted(evaluator.DIRECTIONS),
                      'all_allocations_realize_16': True}, indent=1))


def require_dose_preflight(manifest):
    path = CORRECTION / 'choice_and_dose_preflight.json'
    require(path.is_file(), 'Run verify-choices before any replay or outcome access')
    report = read(path)
    expected = {f'{entry["room"]}|{seed}' for entry in manifest['rooms']
                for seed in evaluator.SEEDS}
    actual = report.get('allocation_sha256', {})
    require(report.get('all_allocations_realize_16') is True and set(actual) == expected,
            'Choice and dose preflight is incomplete')
    for key, digest in actual.items():
        room, seed = key.split('|')
        allocation = ROOMS / room / 'matrix' / f'seed{seed}' / 'allocation.json'
        require(allocation.is_file() and sha(allocation) == digest,
                f'{key}: allocation changed after the 16-split dose preflight')
    return report


def phase_seal(args):
    for room_id in selected(args):
        directory = ROOMS / room_id
        source, scene = room_scene(room_id, directory / 'matrix')
        audit_path = directory / 'matrix' / 'source_audit.json'
        seal = read(directory / 'manifest_seal.json')
        freeze(audit_path, {
            'source_protocol_sha256': sha(directory / 'matrix' / 'protocol.json'),
            'qualification_evidence_sha256': seal['evidence_sha256'],
            'fit_cameras': seal['fit_frames'], 'localized_context_cameras': len(seal['context']),
            'word_order_rule': seal['common_reference']['rule'],
            'manifest_seal_sha256': sha(directory / 'manifest_seal.json'),
            'note': 'Evidence index for the sealed development room; source qualification '
                    'was completed at intake and re-verified by the CPU preflight.'})
        registration_view = {'sha256': {(AMEND / name).as_posix(): digest
                                        for name, digest in registration()['sealed_artifacts_sha256'].items()}}
        packet = trial.seal_choices(scene, registration_view)
        print(room_id, 'sealed choices', packet['cases'], flush=True)


def phase_matrix(args):
    manifest = read(two_scale_runner.MANIFEST)
    two_scale_runner.verify_choice_seals(manifest)
    require_dose_preflight(manifest)
    for room_id in selected(args):
        directory = ROOMS / room_id
        source, scene = room_scene(room_id, directory / 'matrix')
        scene.load_cuda()
        for seed in trial.seeds:
            folder = directory / 'matrix' / f'seed{seed}'
            schedule = read(folder / 'schedule.json')
            allocation = read(folder / 'allocation.json')
            for case in evaluator.ORDINARY_CASES:
                branch = folder / case
                timing = branch / 'measured_replay_work.json'
                receipt = branch / 'receipt.json'
                if timing.is_file():
                    require(receipt.is_file()
                            and read(timing).get('receipt_sha256') == sha(receipt),
                            f'{room_id}/{seed}/{case}: existing timing receipt is invalid')
                    continue
                require(not receipt.exists(),
                        f'{room_id}/{seed}/{case}: completed endpoint lacks external timing')
                torch.cuda.synchronize()
                started = perf_counter()
                if case in ('AA', 'BA', 'AB'):
                    trial.shared.original_branch(scene, seed, case, schedule,
                                                 folder / 'warm.pt', allocation)
                else:
                    trial.joint.branch(scene, seed, case)
                torch.cuda.synchronize()
                require(receipt.is_file(), f'{room_id}/{seed}/{case}: branch did not write a receipt')
                elapsed = perf_counter() - started
                require(elapsed >= float(read(receipt)['replay_seconds']),
                        f'{room_id}/{seed}/{case}: external replay timing is shorter than receipt timing')
                freeze(timing, {'timing_boundary': 'synchronized branch call through endpoint receipt',
                                'end_to_end_seconds': elapsed, 'receipt_sha256': sha(receipt)})
        del scene.images
        torch.cuda.empty_cache()


def phase_plane(args):
    manifest = read(two_scale_runner.MANIFEST)
    two_scale_runner.verify_choice_seals(manifest)
    require_dose_preflight(manifest)
    for room_id in selected(args):
        directory = ROOMS / room_id
        matrix = directory / 'matrix'
        source, _ = room_scene(room_id, matrix)
        plane = trial.plane
        words = tuple(read(matrix / 'protocol.json')['roles'])
        for case in evaluator.DIRECTIONS:
            word = two_scale_runner.case_fixture(case, words)[0]
            dest = directory / f'plane_{case}'
            dest.mkdir(parents=True, exist_ok=True)
            plane_scene = trial.shared.confirmation.ConfirmationScene(source, dest)
            require(read(dest / 'protocol.json') == read(matrix / 'protocol.json'),
                    'Plane source changed')
            for seed in trial.seeds:
                for name in ('warm.pt', 'schedule.json', 'allocation.json'):
                    trial.joint.copy_verified(matrix / f'seed{seed}' / name, dest / f'seed{seed}' / name)
            original_branch = trial.joint.branch

            def timed_branch(same_scene, seed, same_case, _dest=dest):
                branch = _dest / f'seed{seed}' / same_case
                timing = branch / 'measured_replay_work.json'
                if timing.exists():
                    trial.replay.matrix.check_file(branch / 'receipt.json',
                                                   read(timing)['receipt_sha256'])
                    return original_branch(same_scene, seed, same_case)
                require(not (branch / 'receipt.json').exists(),
                        'Completed plane branch lacks its direct timing record')
                torch.cuda.synchronize()
                started = perf_counter()
                original_branch(same_scene, seed, same_case)
                torch.cuda.synchronize()
                freeze(timing, {'end_to_end_seconds': perf_counter() - started,
                                'receipt_sha256': sha(branch / 'receipt.json')})

            with (patch.multiple(plane, MATRIX=matrix, OUT=dest, WORD=word, CASE=case),
                  patch.object(trial.joint, 'branch', timed_branch)):
                plane.train(plane_scene)
            del plane_scene.images
            torch.cuda.empty_cache()


def case_target_action(words, case):
    index = two_scale_runner.fixture_index_of(case)
    return words[index], case[index]


def verify_branch_artifacts(room_id, family, case, seed, branch, expected_photo_frames,
                            words, score_release_path, require_scores):
    """Validate one endpoint's actual replay, pair, installation and score provenance."""
    require(branch.is_dir(), f'{room_id}/{family}/{case}/seed{seed}: endpoint directory missing')
    parent = branch.parent
    word, action = case_target_action(words, case)
    required = [parent / 'warm.pt', parent / 'schedule.json', parent / 'allocation.json',
                branch / 'model.pt', branch / 'updates.csv', branch / 'receipt.json',
                branch / 'measured_replay_work.json']
    if family in ('plane_control', 'two_scale'):
        required.append(branch / 'installation.json')
    if require_scores:
        required.extend((branch / 'text.csv', branch / 'context.csv'))
    missing = [path.as_posix() for path in required if not path.is_file()]
    require(not missing, f'{room_id}/{family}/{case}/seed{seed}: missing evidence {missing}')

    receipt_path = branch / 'receipt.json'
    receipt = read(receipt_path)
    schedule_path, warm_path = parent / 'schedule.json', parent / 'warm.pt'
    allocation_path = parent / 'allocation.json'
    require(receipt.get('seed') == seed and receipt.get('case') == case
            and receipt.get('target') == word and receipt.get('action') == action,
            f'{room_id}/{family}/{case}/seed{seed}: receipt identity mismatch')
    require(receipt.get('photo_frames') == list(expected_photo_frames),
            f'{room_id}/{family}/{case}/seed{seed}: receipt photo frames differ from the seal')
    require(receipt.get('start_sha256') == sha(warm_path)
            and receipt.get('schedule_sha256') == sha(schedule_path),
            f'{room_id}/{family}/{case}/seed{seed}: warm state or branch schedule mismatch')
    allocation = read(allocation_path).get(word, {})
    if action in ('B', 'D'):
        split = receipt.get('split') or {}
        require(not split.get('failed') and int(split.get('realized_splits', 0)) == evaluator.SPLIT_DOSE
                and split.get('parents') == allocation.get('parents')
                and split.get('donors') == allocation.get('donors'),
                f'{room_id}/{family}/{case}/seed{seed}: registered split dose or allocation mismatch')
        require(len(allocation.get('parents', [])) == evaluator.SPLIT_DOSE
                and len(allocation.get('donors', [])) == evaluator.SPLIT_DOSE,
                f'{room_id}/{family}/{case}/seed{seed}: allocation did not realize 16 splits')
    require(int(receipt.get('gaussians', -1)) == evaluator.GAUSSIAN_CAP
            and int(receipt.get('optimizer_steps', -1)) == 1100
            and int(receipt.get('forward_renders', -1)) == 1200
            and int(receipt.get('backward_passes', -1)) == 1200,
            f'{room_id}/{family}/{case}/seed{seed}: replay budget differs from the freeze')
    timing_path = branch / 'measured_replay_work.json'
    timing = read(timing_path)
    require(timing.get('receipt_sha256') == sha(receipt_path)
            and float(timing.get('end_to_end_seconds', -1)) >= float(receipt['replay_seconds']),
            f'{room_id}/{family}/{case}/seed{seed}: synchronized timing receipt mismatch')

    files = list(required)
    release_exists = score_release_path.is_file()
    require(release_exists or (family == 'ordinary' and not require_scores),
            f'{room_id}/{family}/{case}/seed{seed}: score release is missing')
    release = read(score_release_path) if release_exists else {}
    if release_exists:
        files.append(score_release_path)
    if family == 'ordinary':
        if release_exists:
            model_digest = release.get('model_sha256', {}).get(f'{seed}/{case}')
            require(model_digest == sha(branch / 'model.pt'),
                    f'{room_id}/{case}/seed{seed}: ordinary score release does not bind model')
    elif family == 'plane_control':
        release_row = release.get(str(seed), {})
        require(release_row, f'{room_id}/{case}/seed{seed}: matched-control release is missing')
        for name, digest in release_row.items():
            trial.replay.matrix.check_file(branch / name, digest)
            files.append(branch / name)
    else:
        release_path = branch.parent.parent / 'pre_score_release.json'
        require(score_release_path == release_path,
                f'{room_id}/{case}/seed{seed}: wrong two-scale release path')
        release_rows = release.get('sha256', {})
        for name in ('model.pt', 'receipt.json', 'updates.csv', 'installation.json',
                     'measured_replay_work.json'):
            path = branch / name
            require(release_rows.get(path.as_posix()) == sha(path),
                    f'{room_id}/{case}/seed{seed}: two-scale pre-score release mismatch for {name}')
            files.append(path)
        width_root = branch.parent.parent
        for name in (f'width_selection_{case}.json', f'width_timing_{case}.json'):
            path = width_root / name
            require(path.is_file(), f'{room_id}/{case}/seed{seed}: {name} is missing')
            files.append(path)
        width_selection = read(width_root / f'width_selection_{case}.json')
        width_timing = read(width_root / f'width_timing_{case}.json')
        require(width_selection.get('case') == case
                and width_timing.get('selection_sha256') == sha(width_root / f'width_selection_{case}.json'),
                f'{room_id}/{case}/seed{seed}: width-selection receipt mismatch')

    for name, digest in receipt.get('sha256', {}).items():
        trial.replay.matrix.check_file(branch / name, digest)
        files.append(branch / name)
    if family in ('plane_control', 'two_scale'):
        install_path = branch / 'installation.json'
        installed = read(install_path).get('row_ids', [])
        split = receipt.get('split') or {}
        expected_ids = set(split.get('parents', [])) | set(split.get('donors', []))
        require(len(installed) == 2 * evaluator.SPLIT_DOSE and len(set(installed)) == len(installed)
                and set(installed) == expected_ids,
                f'{room_id}/{case}/seed{seed}: installation does not match the paired allocation')

    if require_scores:
        text_rows = trial.replay.read_csv(branch / 'text.csv')
        context_rows = trial.replay.read_csv(branch / 'context.csv')
        require(len(text_rows) == 4 and len(context_rows) == 25,
                f'{room_id}/{case}/seed{seed}: score files have the wrong row count')
        files.extend((branch / 'text.csv', branch / 'context.csv'))
    return {'room': room_id, 'family': family, 'case': case, 'seed': seed,
            'target': word, 'action': action, 'photo_frames': list(expected_photo_frames),
            'schedule_path': schedule_path.as_posix(), 'warm_state_path': warm_path.as_posix(),
            'allocation_path': allocation_path.as_posix(),
            'installation_path': (branch / 'installation.json').as_posix()
            if family in ('plane_control', 'two_scale') else None,
            'score_release_path': score_release_path.as_posix(),
            'paths_sha256': {path.resolve().as_posix(): sha(path) for path in sorted(set(files))}}


def verify_endpoint_evidence(evidence, required_keys, scored_rows_ok=True):
    """Return per-endpoint integrity; a missing or changed file never counts as a score."""
    status = {}
    for key in required_keys:
        item = evidence.get(key)
        problems = []
        if not scored_rows_ok:
            problems.append('scored_rows receipt mismatch')
        if not isinstance(item, dict):
            problems.append('endpoint evidence record missing')
        else:
            for name, digest in item.get('paths_sha256', {}).items():
                path = Path(name)
                if not path.is_file():
                    problems.append(f'missing:{name}')
                elif sha(path) != digest:
                    problems.append(f'hash_mismatch:{name}')
        status[key] = {'verified': not problems, 'problems': problems}
    return status


def phase_score(args):
    manifest = read(two_scale_runner.MANIFEST)
    choice_seals = two_scale_runner.verify_choice_seals(manifest)
    require_dose_preflight(manifest)
    for room_id in selected(args):
        directory = ROOMS / room_id
        matrix = directory / 'matrix'
        source, scene = room_scene(room_id, matrix)
        choices = read(matrix / 'residual_plane_choices.json')
        residual_case = choices['cases']['candidate']
        words = list(scene.words)
        score_frames_by_word = {word: list(scene.roles[word]['score']) for word in words}
        entry = next(item for item in manifest['rooms'] if item['room'] == room_id)
        slots = {(slot['family'], slot['case'], slot['seed']): slot
                 for slot in manifest['endpoint_slots'] if slot['room'] == room_id}
        branches = {}
        for seed in trial.seeds:
            for case in evaluator.ORDINARY_CASES:
                slot = slots['ordinary', case, seed]
                branch = matrix / f'seed{seed}' / case
                release = matrix / 'score_release.json'
                verify_branch_artifacts(room_id, 'ordinary', case, seed, branch,
                                        slot['photo_frames'], words, release, False)
                branches['ordinary', case, seed] = (branch, release, slot['photo_frames'])
            for case in evaluator.DIRECTIONS:
                word, _ = case_target_action(words, case)
                expected_frames = list(scene.roles[word]['targeted'])
                control = directory / f'plane_{case}' / f'seed{seed}' / case
                control_release = directory / f'plane_{case}' / 'score_release.json'
                verify_branch_artifacts(room_id, 'plane_control', case, seed, control,
                                        expected_frames, words, control_release, False)
                branches['plane_control', case, seed] = (control, control_release, expected_frames)
                two_branch = directory / 'two_scale' / f'seed{seed}' / case
                two_release = directory / 'two_scale' / 'pre_score_release.json'
                slot = slots['two_scale_plane', case, seed]
                verify_branch_artifacts(room_id, 'two_scale', case, seed, two_branch,
                                        slot['photo_frames'], words, two_release, False)
                branches['two_scale', case, seed] = (two_branch, two_release, slot['photo_frames'])

        scene.load_cuda()
        trial.replay.score(scene)
        native_context = {seed: {row['frame']: float(row['off_target_psnr_db']) for row in
                                 trial.replay.read_csv(matrix / f'seed{seed}' / 'AA' / 'context.csv')}
                          for seed in trial.seeds}
        # All six direction-matched single-scale controls are evidence, even though only the
        # residual-selected direction is a 72-slot policy endpoint.
        for family, case, seed in list(branches):
            if family == 'plane_control':
                trial.replay.score_endpoint(scene, branches[family, case, seed][0])
        subprocess.run([sys.executable, str(Path('scripts/run_split_or_rescan_stage5_two_scale.py')),
                        'report', '--room', room_id], check=True)
        rows = {'room': room_id, 'amendment': manifest['amendment'],
                'choice_seal_sha256': choice_seals[room_id]['sha256'],
                'ordinary': {case: {} for case in evaluator.ORDINARY_CASES},
                'plane_control': {}, 'plane_controls': {case: {} for case in evaluator.DIRECTIONS},
                'two_scale': {case: {} for case in evaluator.DIRECTIONS},
                'width_seconds': {}, 'receipts': {}, 'installation_sha': {}, 'schedule_sha': {},
                'endpoint_evidence': {}}
        matrix_rows = {(int(row['seed']), row['case']): row
                       for row in trial.replay.read_csv(matrix / 'per_seed.csv')}
        for family, case, seed in branches:
            branch, release, expected_frames = branches[family, case, seed]
            evidence = verify_branch_artifacts(room_id, family, case, seed, branch,
                                               expected_frames, words, release, True)
            receipt = read(branch / 'receipt.json')
            timing = read(branch / 'measured_replay_work.json')
            row = evaluator.row_from_scored_artifacts(
                words, score_frames_by_word, trial.replay.read_csv(branch / 'text.csv'),
                trial.replay.read_csv(branch / 'context.csv'), native_context[seed], receipt, timing)
            if family == 'ordinary':
                saved = matrix_rows[seed, case]
                for word in words:
                    require(int(saved[f'{word}_exact']) == row[f'{word}_exact'],
                            f'{room_id}/{case}/seed{seed}: production text aggregation disagrees with per_seed.csv')
                require(saved['guard_pass'] == row['guard_pass']
                        and int(saved['realized_splits']) == int(row['realized_splits'])
                        and abs(float(saved['mean_context_delta_db'])
                                - row['mean_context_delta_db']) < 1e-8
                        and abs(float(saved['worst_context_delta_db'])
                                - row['worst_context_delta_db']) < 1e-8,
                        f'{room_id}/{case}/seed{seed}: production context aggregation disagrees with per_seed.csv')
                row['replay_seconds_inner'] = float(saved['replay_seconds'])
                # All three branch families use the same synchronized end-to-end boundary.
                row['replay_seconds'] = float(timing['end_to_end_seconds'])
                rows['ordinary'][case][str(seed)] = row
            elif family == 'plane_control':
                rows['plane_controls'][case][str(seed)] = row
            else:
                rows['two_scale'][case][str(seed)] = row
            key = f'{family}|{case}|{seed}'
            rows['receipts'][key] = receipt
            rows['installation_sha'][key] = sha(branch / 'installation.json') \
                if (branch / 'installation.json').is_file() else None
            rows['schedule_sha'][key] = sha(branch.parent / 'schedule.json')
            rows['endpoint_evidence'][key] = evidence
        rows['plane_control'] = dict(rows['plane_controls'].get(residual_case, {}))
        for case in evaluator.DIRECTIONS:
            rows['width_seconds'][case] = read(directory / 'two_scale'
                                               / f'width_timing_{case}.json')['seconds']
        scored_path = directory / 'scored_rows.json'
        if scored_path.exists():
            require(read(scored_path) == rows, f'{room_id}: immutable scored rows changed')
        else:
            freeze(scored_path, rows)
        aggregation_receipt = {'correction_version': 2, 'room': room_id,
                               'scored_rows_sha256': sha(scored_path),
                               'endpoint_evidence_count': len(rows['endpoint_evidence']),
                               'required_endpoint_evidence_count': 39}
        receipt_path = directory / 'score_aggregation_receipt.json'
        if receipt_path.exists():
            require(read(receipt_path) == aggregation_receipt,
                    f'{room_id}: immutable aggregation receipt changed')
        else:
            freeze(receipt_path, aggregation_receipt)
        del scene.images
        torch.cuda.empty_cache()
        print(room_id, 'scored', flush=True)


def phase_decide(args):
    manifest = read(two_scale_runner.MANIFEST)
    require(not args.room, 'decide does not accept --room; final decisions require both registered rooms')
    room_ids = [entry['room'] for entry in manifest['rooms']]
    registered_ids = registration()['development_rooms_locked']
    require_final_room_ids(room_ids, registered_ids)
    require_final_room_ids(room_ids, evaluator.REQUIRED_ROOM_IDS)
    choices_verified = two_scale_runner.verify_choice_seals(manifest)
    require_dose_preflight(manifest)

    def keyed(mapping):
        parsed = {}
        for key, value in mapping.items():
            family, case, seed = key.split('|')
            parsed[(family, case, int(seed))] = value
        return parsed

    room_results, integrity_results = {}, {}
    for entry in manifest['rooms']:
        room_id = entry['room']
        directory = ROOMS / room_id
        choices = read(directory / 'matrix' / 'residual_plane_choices.json')
        rows_path = directory / 'scored_rows.json'
        receipt_path = directory / 'score_aggregation_receipt.json'
        if rows_path.is_file():
            rows = read(rows_path)
        else:
            rows = {'ordinary': {}, 'plane_control': {}, 'plane_controls': {}, 'two_scale': {},
                    'width_seconds': {}, 'receipts': {}, 'installation_sha': {}, 'schedule_sha': {},
                    'endpoint_evidence': {}}
        required_evidence = ([f'ordinary|{case}|{seed}' for case in evaluator.ORDINARY_CASES
                              for seed in evaluator.SEEDS]
                             + [f'plane_control|{case}|{seed}' for case in evaluator.DIRECTIONS
                                for seed in evaluator.SEEDS]
                             + [f'two_scale|{case}|{seed}' for case in evaluator.DIRECTIONS
                                for seed in evaluator.SEEDS])
        aggregation_ok = (rows_path.is_file() and receipt_path.is_file()
                          and read(receipt_path).get('scored_rows_sha256') == sha(rows_path)
                          and read(receipt_path).get('endpoint_evidence_count') == 39
                          and set(rows.get('endpoint_evidence', {})) == set(required_evidence))
        integrity = verify_endpoint_evidence(rows.get('endpoint_evidence', {}), required_evidence,
                                             scored_rows_ok=aggregation_ok)
        integrity_results[room_id] = {'all_expected_verified': all(v['verified'] for v in integrity.values()),
                                      'endpoints': integrity}
        valid = {key for key, value in integrity.items() if value['verified']}
        ordinary = {case: {int(seed): row for seed, row in rows.get('ordinary', {}).get(case, {}).items()
                           if f'ordinary|{case}|{seed}' in valid}
                    for case in evaluator.ORDINARY_CASES}
        plane_controls = {case: {int(seed): row for seed, row in rows.get('plane_controls', {}).get(case, {}).items()
                                 if f'plane_control|{case}|{seed}' in valid}
                         for case in evaluator.DIRECTIONS}
        two_scale = {case: {int(seed): row for seed, row in rows.get('two_scale', {}).get(case, {}).items()
                            if f'two_scale|{case}|{seed}' in valid}
                     for case in evaluator.DIRECTIONS}
        plane_control = plane_controls.get(choices['cases']['candidate'], {})

        def valid_keyed(name):
            return {key: value for key, value in keyed(rows.get(name, {})).items()
                    if f'{key[0]}|{key[1]}|{key[2]}' in valid}

        room_results[room_id] = evaluator.evaluate_room(
            entry, ordinary, plane_control, two_scale, choices, rows.get('width_seconds', {}),
            valid_keyed('receipts'), valid_keyed('installation_sha'), valid_keyed('schedule_sha'),
            matched_controls=plane_controls)
    decision = {'amendment': manifest['amendment'], 'correction_version': 2,
                'choice_seals_verified': choices_verified, 'endpoint_integrity': integrity_results,
                'rooms': room_results,
                'readiness': evaluator.readiness_gate(room_results),
                'formal_stage5_complete': False, 'stage6_ready': False,
                'fresh_room_confirmation': False}
    if not all(item['all_expected_verified'] for item in integrity_results.values()):
        out = CORRECTION / 'diagnostics' / 'undetermined_batch_decision.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            require(read(out) == decision, 'Undetermined diagnostic changed')
        else:
            freeze(out, decision)
        print(json.dumps({'status': 'undetermined', 'diagnostic': out.as_posix(),
                          'readiness': decision['readiness']}, indent=1))
        return
    out = CORRECTION / 'batch_decision.json'
    if out.exists():
        require(read(out) == decision, 'Batch decision changed')
    else:
        freeze(out, decision)
    print(json.dumps(decision['readiness'], indent=1))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('verify', 'seal', 'verify-choices', 'matrix', 'plane', 'score', 'decide'))
    parser.add_argument('--room', help='Restrict to one development room')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    {'verify': phase_verify, 'seal': phase_seal, 'verify-choices': phase_verify_choices, 'matrix': phase_matrix,
     'plane': phase_plane, 'score': phase_score, 'decide': phase_decide}[args.phase](args)


if __name__ == '__main__':
    main()
