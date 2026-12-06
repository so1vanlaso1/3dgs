"""CPU-only audit of completed Stage 5 endpoints before any score is opened."""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import torch

import evaluate_split_or_rescan_stage5_endpoint_matrix as evaluator
import run_split_or_rescan_stage5_development_batch_v3 as batch
import run_split_or_rescan_stage5_two_scale as two_scale_runner
from register_split_or_rescan_stage2 import read, sha
from run_split_or_rescan_exposure import freeze


V2_OUTPUT = Path('results/split_or_rescan/stage5_development_first_correction_20261206/cpu_preflight')
V2_REPORT_SHA256 = 'bcfa374468ac736b55daee5041e684bf2521a2ea4636004df9ebac4aff61ddc9'
V2_LOCK_SHA256 = 'd78d476b336c48aaa5939a6ce9eb0b94d68aa1d97b2637562433f3d6aca7d745'
EXPECTED_ROOMS = ('rank04_play_running', 'rank06_seek_undefeated')


def main():
    results = []
    endpoint_evidence = {}

    def check(name, ok, detail=''):
        results.append({'check': name, 'status': 'pass' if ok else 'FAIL',
                        'detail': str(detail)[:2000]})

    v2_report_path = V2_OUTPUT / 'preflight_results.json'
    v2_lock_path = V2_OUTPUT / 'amendment_runner_lock.json'
    v2_report_hash = sha(v2_report_path) if v2_report_path.is_file() else None
    v2_lock_hash = sha(v2_lock_path) if v2_lock_path.is_file() else None
    v2_report = read(v2_report_path) if v2_report_hash else {}
    v2_lock = read(v2_lock_path) if v2_lock_hash else {}
    check('v2_report_preserved_and_green',
          v2_report_hash == V2_REPORT_SHA256 and v2_report.get('all_passed') is True
          and len(v2_report.get('checks', [])) == 72
          and not any(row.get('status') != 'pass' for row in v2_report.get('checks', [])),
          {'sha256': v2_report_hash, 'checks': len(v2_report.get('checks', []))})
    check('v2_lock_preserved',
          v2_lock_hash == V2_LOCK_SHA256
          and v2_lock.get('batch_script_sha256') == sha(Path('scripts/run_split_or_rescan_stage5_development_batch.py')),
          {'sha256': v2_lock_hash})

    registration = read(batch.AMEND / 'amendment_registration.json')
    seal_problems = []
    for name, digest in registration['sealed_artifacts_sha256'].items():
        path = batch.AMEND / name
        if not path.is_file() or sha(path) != digest:
            seal_problems.append(name)
    check('amendment_registration_seals', not seal_problems, seal_problems)

    manifest = read(two_scale_runner.MANIFEST)
    room_ids = [entry['room'] for entry in manifest.get('rooms', [])]
    check('exact_room_roster', len(room_ids) == len(EXPECTED_ROOMS)
          and len(set(room_ids)) == len(room_ids) and set(room_ids) == set(EXPECTED_ROOMS), room_ids)
    try:
        choice_seals = two_scale_runner.verify_choice_seals(manifest)
        check('both_choice_seals_verified', set(choice_seals) == set(EXPECTED_ROOMS))
    except Exception as exc:
        choice_seals = {}
        check('both_choice_seals_verified', False, f'{type(exc).__name__}: {exc}')

    dose_path = batch.CORRECTION / 'choice_and_dose_preflight.json'
    dose = read(dose_path) if dose_path.is_file() else {}
    dose_failures = []
    expected_allocations = {f'{room}|{seed}' for room in EXPECTED_ROOMS
                            for seed in evaluator.SEEDS}
    allocation_hashes = dose.get('allocation_sha256', {})
    if dose.get('all_allocations_realize_16') is not True or set(allocation_hashes) != expected_allocations:
        dose_failures.append('allocation roster or all_allocations_realize_16 is invalid')
    for allocation_key, digest in allocation_hashes.items():
        room, seed = allocation_key.split('|')
        allocation_path = batch.ROOMS / room / 'matrix' / f'seed{seed}' / 'allocation.json'
        if not allocation_path.is_file() or sha(allocation_path) != digest:
            dose_failures.append(f'{allocation_key}: allocation hash mismatch')
            continue
        allocation = read(allocation_path)
        protocol = read(batch.ROOMS / room / 'matrix' / 'protocol.json')
        for word in protocol['roles']:
            row = allocation.get(word, {})
            if not (int(row.get('realized_splits', -1)) == evaluator.SPLIT_DOSE
                    and len(row.get('parents', [])) == evaluator.SPLIT_DOSE
                    and len(row.get('donors', [])) == evaluator.SPLIT_DOSE):
                dose_failures.append(f'{allocation_key}/{word}: dose is not 16/16')
    check('six_allocations_realize_16_for_both_words', not dose_failures, dose_failures)

    slot_map = {(slot['room'], slot['family'], slot['case'], slot['seed']): slot
                for slot in manifest['endpoint_slots']}
    for entry in manifest['rooms']:
        room = entry['room']
        room_dir = batch.ROOMS / room
        matrix = room_dir / 'matrix'
        protocol = read(matrix / 'protocol.json')
        words = list(entry['words_sealed_order'])
        room_evidence = 0

        def audit_endpoint(family, case, seed, branch, frames, release):
            nonlocal room_evidence
            key = f'{room}|{family}|{case}|{seed}'
            try:
                evidence = batch.verify_branch_artifacts(
                    room, family, case, seed, branch, list(frames), words, release, False)
                endpoint_evidence[key] = evidence
                room_evidence += 1
                check(f'endpoint:{key}', True,
                      {'files': len(evidence['paths_sha256']), 'target': evidence['target'],
                       'action': evidence['action']})
            except Exception as exc:
                check(f'endpoint:{key}', False, f'{type(exc).__name__}: {exc}')

        ordinary_release = matrix / 'score_release.json'
        for seed in evaluator.SEEDS:
            for case in evaluator.ORDINARY_CASES:
                slot = slot_map[(room, 'ordinary', case, seed)]
                audit_endpoint('ordinary', case, seed,
                               matrix / f'seed{seed}' / case, slot['photo_frames'],
                               ordinary_release)
            for case in evaluator.DIRECTIONS:
                index = evaluator.fixture_index_of(case)
                word = words[index]
                expected_frames = protocol['roles'][word]['targeted']
                audit_endpoint('plane_control', case, seed,
                               room_dir / f'plane_{case}' / f'seed{seed}' / case,
                               expected_frames, room_dir / f'plane_{case}' / 'score_release.json')
                slot = slot_map[(room, 'two_scale_plane', case, seed)]
                audit_endpoint('two_scale', case, seed,
                               room_dir / 'two_scale' / f'seed{seed}' / case,
                               slot['photo_frames'], room_dir / 'two_scale' / 'pre_score_release.json')

        check(f'endpoint_count:{room}', room_evidence == 39, room_evidence)

    outcome_files = []
    for room in EXPECTED_ROOMS:
        room_dir = batch.ROOMS / room
        for name in ('scored_rows.json', 'score_aggregation_receipt.json', 'decision.json'):
            if (room_dir / name).exists():
                outcome_files.append((room_dir / name).as_posix())
    for name in ('batch_decision.json', 'diagnostics/undetermined_batch_decision.json'):
        if (batch.CORRECTION / name).exists():
            outcome_files.append((batch.CORRECTION / name).as_posix())
    for room in EXPECTED_ROOMS:
        room_dir = batch.ROOMS / room
        for filename in ('text.csv', 'context.csv'):
            outcome_files.extend(path.as_posix() for path in room_dir.rglob(filename))
    check('heldout_scores_and_decisions_still_closed', not outcome_files, outcome_files)
    check('all_78_endpoints_verified', len(endpoint_evidence) == 78, len(endpoint_evidence))

    failures = [row for row in results if row['status'] != 'pass']
    report = {
        'preflight': 'stage5-post-replay-score-readiness',
        'correction_version': 3,
        'amendment': registration['amendment'],
        'v2_report_sha256': v2_report_hash,
        'v2_lock_sha256': v2_lock_hash,
        'dose_receipt_sha256': sha(dose_path) if dose_path.is_file() else None,
        'cpu_only': {'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                     'torch_cuda_available': torch.cuda.is_available(),
                     'cuda_initialized': torch.cuda.is_initialized()},
        'score_blind': not outcome_files,
        'endpoint_count': len(endpoint_evidence),
        'endpoint_evidence': endpoint_evidence,
        'checks': results,
        'all_passed': not failures,
    }
    out_dir = batch.PREFLIGHT_OUTPUT
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / 'preflight_results.json'
    freeze(report_path, report)
    if failures:
        print(json.dumps({'all_passed': False, 'failures': failures,
                          'report': report_path.as_posix()}, indent=2))
        raise SystemExit(1)

    lock = {
        'amendment': registration['amendment'],
        'correction_version': 3,
        'v2_report_sha256': v2_report_hash,
        'v2_lock_sha256': v2_lock_hash,
        'post_replay_preflight_sha256': sha(report_path),
        'generalized_runner_sha256': sha(Path(two_scale_runner.__file__)),
        'registration_script_sha256': sha(batch.REGISTRATION_SCRIPT),
        'preflight_script_sha256': sha(Path(__file__)),
        'evaluator_sha256': sha(Path(evaluator.__file__)),
        'batch_script_sha256': sha(Path(batch.__file__)),
        'released_score_audit_sha256': sha(batch.RELEASE_AUDIT_SCRIPT),
        'correction_document_sha256': sha(batch.CORRECTION_DOCUMENT),
        'execution_plan_sha256': sha(batch.EXECUTION_PLAN),
        'cpu_only': report['cpu_only'],
    }
    freeze(out_dir / 'amendment_runner_lock.json', lock)
    print(json.dumps({'all_passed': True, 'checks': len(results),
                      'endpoints_verified': len(endpoint_evidence),
                      'report_sha256': sha(report_path),
                      'lock_sha256': sha(out_dir / 'amendment_runner_lock.json')}, indent=2))


if __name__ == '__main__':
    main()
