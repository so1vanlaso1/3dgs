"""Run the registered prospective residual-then-plane Stage 5 comparison."""

from argparse import ArgumentParser
import json
from itertools import combinations
from math import fsum, isfinite
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

import run_split_or_rescan_stage5_development_room as shared
import run_split_or_rescan_stage5_floral_plane_allocation as plane


ROOT = Path('results/split_or_rescan/stage5_recovery_step3_residual_plane_20261204')
REGISTRATION = ROOT / 'preregistration.json'
FREEZE = ROOT / 'confirmation_lock.json'
BACKEND = Path('.cache/torch_extensions/gsplat_cuda/gsplat_cuda.pyd')
replay, joint, panel = shared.replay, shared.joint, shared.panel
fixed, seeds = panel.folds.BASELINES, replay.matrix.SEEDS
require, read, freeze, sha = shared.step3.require, shared.read, shared.freeze, shared.sha


def inputs(rank, phase):
    registration = json.loads(REGISTRATION.read_text(encoding='utf-8-sig'))
    for name, digest in registration['sha256'].items():
        replay.matrix.check_file(Path(name), digest)
    is_confirmation = rank == registration['reserved_confirmation']['rank']
    if is_confirmation:
        packet = read(FREEZE)
        require(packet['reserved_scene'] == registration['reserved_confirmation']['scene'], 'Wrong reserve scene')
        for name, digest in packet['sha256'].items():
            replay.matrix.check_file(Path(name), digest)
        entry = registration['reserved_confirmation']
    else:
        entry = next(e for e in registration['dev_source_order'] if e['rank'] == rank)
        for prior in registration['dev_source_order']:
            if prior['rank'] == rank:
                break
            disposition = ROOT / f"rank{prior['rank']:02d}_screen" / 'source_disposition.json'
            require(not read(disposition)['qualified'], f"Earlier rank {prior['rank']} qualifies")
    source_dir = ROOT / f'rank{rank:02d}_screen'
    role_spec = read(source_dir / 'roles.json')
    paths = {key: source_dir / f'source_{key}.json' for key in ('spec', 'tracks')}
    require(read(paths['spec'])['scene'] == entry['scene'], 'Unexpected physical room')
    source = shared.intake.Source(role_spec['slug'], source_dir / 'fit_source', paths['spec'], paths['tracks'],
                                  role_spec['roles'], set(role_spec['close_frames']), role_spec['wide_reference'])
    matrix = ROOT / ('confirmation' if is_confirmation else 'development') / 'matrix'
    if phase in ('fit', 'localize'):
        bindings = {p.as_posix(): sha(p) for p in [*paths.values(), source_dir / 'roles.json', REGISTRATION]}
        freeze(source_dir / 'input_seal.json', {'sha256': bindings})
    return source, matrix, is_confirmation, registration


def qualify(source, matrix):
    for name, digest in read(source.out.parent / 'input_seal.json')['sha256'].items():
        replay.matrix.check_file(Path(name), digest)
    matrix.mkdir(parents=True, exist_ok=True)
    scene = shared.confirmation.ConfirmationScene(source, matrix)
    context = [cv2.imread(str(scene.paths[f])) for f in scene.context]
    tiles = []
    for frame, image in zip(scene.context, context, strict=True):
        require(image is not None, f'Missing context view {frame}')
        tile = cv2.resize(image, (224, 126), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, str(frame), (3, 15), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    sheet = matrix / 'context_source_review.jpg'
    require(cv2.imwrite(str(sheet), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, 25, 5)])),
            'Could not write context source review')
    checks = {}
    require(all(not scene.targets[word]['bright'] for word in scene.words),
            'Registered endpoint OCR uses uninverted crops')
    for key, word in zip(source.roles, scene.words, strict=True):
        roles = scene.roles[word]
        require(len(scene.fit_views(word)) >= 6, f'Insufficient tracked fit views on {word}')
        for frame in roles['targeted'] + roles['score']:
            patch = cv2.imread(str(source.out / f'{key}_{frame:05d}_source.png'), cv2.IMREAD_GRAYSCALE)
            require(patch is not None and replay.transcript(patch, False) == word, 'Source OCR mismatch')
        focus = scene.quads[word].mean(0)
        centers = {f: -p[:, :3].T @ p[:, 3] - focus for f, p in scene.poses.items()}
        held = [f for items in roles.values() for f in items]
        pairs = list(combinations(held, 2)) + [(a, b) for a in held for b in scene.fit_views(word)]
        hashes = {}
        for a, b in pairs:
            u, v = centers[a], centers[b]
            if (np.linalg.norm(u - v) > .04 * min(np.linalg.norm(u), np.linalg.norm(v)) or
                    u @ v < np.linalg.norm(u) * np.linalg.norm(v) * np.cos(np.deg2rad(2))):
                continue
            for f in (a, b):
                if f not in hashes:
                    hashes[f] = replay.pixel_hash(scene.paths[f])
            require(np.count_nonzero(hashes[a] != hashes[b]) > 4, f'{word}: near duplicate {a}/{b}')
        checks[word] = {'fit_visible': len(scene.fit_views(word)), 'nonduplicate_pairs': len(pairs)}
    freeze(matrix / 'source_audit.json', {'protocol_sha256': sha(matrix / 'protocol.json'),
                                        'context_sheet_sha256': sha(sheet), 'fit_cameras': len(scene.frames),
                                        'localized_context_cameras': len(scene.context), 'checks': checks})
    freeze(source.out.parent / 'source_disposition.json', {
        'qualified': True, 'protocol_sha256': sha(matrix / 'protocol.json'),
        'source_audit_sha256': sha(matrix / 'source_audit.json'),
    })
    return scene


def seal_choices(scene, registration):
    path = scene.out / 'residual_plane_choices.json'
    if path.exists():
        packet = read(path)
        for name, digest in packet['sha256'].items():
            replay.matrix.check_file(Path(name), digest)
        return packet
    panel.folds.ROOMS[scene.slug] = (scene.out, scene.names)
    features = []
    overhead = {}
    scene.load_cuda()
    for seed in seeds:
        folder = scene.out / f'seed{seed}'
        folder.mkdir(exist_ok=True)
        slots = replay.order(np.random.default_rng(seed + 500), scene.frames, replay.STEPS)
        schedule = {'warm': replay.order(np.random.default_rng(seed), scene.frames, replay.WARM_UPDATES),
                    'core': slots[:replay.OPS['core_updates']], 'extra': slots[replay.OPS['core_updates']:]}
        freeze(folder / 'schedule.json', schedule)
        state = replay.warm(scene, seed, folder, schedule['warm'])
        started = perf_counter()
        params, optimizers, _ = replay.restore(state, np.random.default_rng(seed + 500))
        torch.cuda.synchronize()
        restore_seconds = perf_counter() - started
        started = perf_counter()
        rows = panel.QualifiedRoom.measure(scene, state, seed, params)
        torch.cuda.synchronize()
        feature_seconds = perf_counter() - started
        started = perf_counter()
        allocation = replay.allocation(scene, params)
        torch.cuda.synchronize()
        allocation_seconds = perf_counter() - started
        freeze(folder / 'allocation.json', allocation)
        del params, optimizers
        features.extend(rows)
        overhead[str(seed)] = {'restore_seconds': restore_seconds, 'feature_seconds': feature_seconds,
                               'allocation_seconds': allocation_seconds,
                               'width_seconds': fsum(r['width_seconds'] for r in rows)}
    freeze(scene.out / 'features.json', features)
    cases, decisions = {}, {}
    for name in fixed:
        started = perf_counter()
        cases[name] = ('AA' if name == 'native' else panel.folds.baseline_cases(
            scene.slug, panel.folds.profiles(features, scene.slug))[name])
        decisions[name] = perf_counter() - started
    for name, comparator in (('candidate', 'residual_targeted'), ('fixed_plane_combined', 'combined')):
        started = perf_counter()
        profiles = panel.folds.profiles(features, scene.slug)
        cases[name] = panel.folds.baseline_cases(scene.slug, profiles)[comparator].replace('C', 'D')
        decisions[name] = perf_counter() - started
    require(all('D' in cases[name] for name in ('candidate', 'fixed_plane_combined')), 'Wrong plane action')
    runtime = {'torch': str(torch.__version__), 'opencv': cv2.__version__, 'numpy': np.__version__,
               'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
               'ocr': subprocess.check_output(['tesseract', '--version'], text=True).splitlines()[0],
               'gsplat_backend_sha256': sha(BACKEND)}
    registered_paths = [Path(p) for p in registration['sha256']] + [
        REGISTRATION, Path(__file__), scene.out / 'protocol.json', scene.out / 'source_audit.json',
        scene.out / 'features.json', Path(replay.__file__), Path(shared.__file__), BACKEND]
    registered_paths.extend(scene.out / f'seed{s}' / name for s in seeds
                            for name in ('warm.json', 'schedule.json', 'allocation.json'))
    packet = {'cases': cases, 'seconds': decisions, 'per_seed_feature_work': overhead,
              'residuals': {name: item['residual'] for name, item in profiles.items()},
              'fixture_order': scene.words, 'runtime': runtime,
              'sha256': {p.as_posix(): sha(p) for p in registered_paths}}
    freeze(path, packet)
    print('Sealed choices', cases, 'residuals', packet['residuals'], flush=True)
    return packet


def train(scene, choices, source):
    matrix = scene.out
    scene.load_cuda()
    for seed in seeds:
        folder = matrix / f'seed{seed}'
        schedule = read(folder / 'schedule.json')
        allocations = read(folder / 'allocation.json')
        for case in replay.matrix.CASES:
            if case in ('AA', 'BA', 'AB'):
                shared.original_branch(scene, seed, case, schedule, folder / 'warm.pt', allocations)
            else:
                joint.branch(scene, seed, case)
    del scene.images
    torch.cuda.empty_cache()
    plane_cases = {}
    for case in sorted(set(choices[name] for name in ('candidate', 'fixed_plane_combined'))):
        word = scene.words[case.index('D')]
        dest = matrix.parent / f'plane_{case}'
        dest.mkdir(exist_ok=True)
        plane_scene = shared.confirmation.ConfirmationScene(source, dest)
        require(read(dest / 'protocol.json') == read(matrix / 'protocol.json'), 'Plane source changed')
        for seed in seeds:
            for name in ('warm.pt', 'schedule.json', 'allocation.json'):
                joint.copy_verified(matrix / f'seed{seed}' / name, dest / f'seed{seed}' / name)

        original_branch = joint.branch

        def timed_branch(same_scene, seed, same_case):
            branch = dest / f'seed{seed}' / same_case
            timing = branch / 'measured_replay_work.json'
            if timing.exists():
                replay.matrix.check_file(branch / 'receipt.json', read(timing)['receipt_sha256'])
                return original_branch(same_scene, seed, same_case)
            require(not (branch / 'receipt.json').exists(), 'Completed plane branch lacks its direct timing record')
            torch.cuda.synchronize()
            start = perf_counter()
            original_branch(same_scene, seed, same_case)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            freeze(timing, {'end_to_end_seconds': elapsed, 'receipt_sha256': sha(branch / 'receipt.json')})

        with (patch.multiple(plane, MATRIX=matrix, OUT=dest, WORD=word, CASE=case),
              patch.object(joint, 'branch', timed_branch)):
            plane.train(plane_scene)
        del plane_scene.images
        torch.cuda.empty_cache()
        plane_cases[case] = dest
    return plane_cases


def score(scene, packet, plane_cases, registration, is_confirmation):
    matrix = scene.out
    score_inputs = [matrix / 'residual_plane_choices.json']
    score_inputs.extend(matrix / f'seed{s}' / c / 'receipt.json' for s in seeds for c in replay.matrix.CASES)
    score_inputs.extend(dest / 'score_release.json' for dest in plane_cases.values())
    freeze(matrix.parent / 'pre_score_release.json', {'sha256': {p.as_posix(): sha(p) for p in score_inputs}})
    replay.score(scene)
    audit = shared.audit.audit(matrix)
    freeze(matrix / 'matrix_audit.json', audit)
    rows = {(int(r['seed']), r['case']): r for r in replay.read_csv(matrix / 'per_seed.csv')}
    exact_native = sum(int(rows[seed, 'AA'][f'{word}_exact']) for seed in seeds for word in scene.words)
    plane_scores, plane_hashes = {}, {}
    for case, dest in plane_cases.items():
        seal = read(dest / 'score_release.json')
        for seed in seeds:
            branch = dest / f'seed{seed}' / case
            for name, value in seal[str(seed)].items():
                replay.matrix.check_file(branch / name, value)
            replay.score_endpoint(scene, branch)
            native_context = {r['frame']: float(r['off_target_psnr_db'])
                              for r in replay.read_csv(matrix / f'seed{seed}/AA/context.csv')}
            context = {r['frame']: float(r['off_target_psnr_db']) for r in replay.read_csv(branch / 'context.csv')}
            require(len(context) == 25 and context.keys() == native_context.keys(), 'Unpaired room contexts')
            delta = [context[f] - native_context[f] for f in context]
            texts = replay.read_csv(branch / 'text.csv')
            expected = {(w, str(f)) for w in scene.words for f in scene.roles[w]['score']}
            require(len(texts) == 4 and {(r['target'], r['frame']) for r in texts} == expected and
                    all(int(r['exact']) == (r['ocr'] == r['target']) for r in texts), 'Invalid paired OCR')
            receipt = read(branch / 'receipt.json')
            runtime = read(branch / 'measured_replay_work.json')
            require(runtime['receipt_sha256'] == sha(branch / 'receipt.json') and
                    runtime['end_to_end_seconds'] >= receipt['replay_seconds'], 'Plane replay timing mismatch')
            mean, worst = fsum(delta) / len(delta), min(delta)
            plane_scores[seed, case] = {
                **{f'{w}_exact': sum(int(r['exact']) for r in texts if r['target'] == w) for w in scene.words},
                'guard_pass': str(isfinite(mean) and isfinite(worst) and mean >= -.1 and worst >= -.5),
                'split_failed': str(receipt['split']['failed']), 'realized_splits': receipt['split']['realized_splits'],
                'mean_context_delta_db': mean, 'worst_context_delta_db': worst,
                'replay_seconds': runtime['end_to_end_seconds'],
            }
            for name in ('text.csv', 'context.csv', 'installation.json', 'receipt.json', 'measured_replay_work.json'):
                p = branch / name
                plane_hashes[p.as_posix()] = sha(p)
    policies = {}
    for name, case in packet['cases'].items():
        online = {}
        for seed in seeds:
            rates = packet['per_seed_feature_work'][str(seed)]
            if name in ('candidate', 'residual_targeted', 'frequency'):
                work = rates['restore_seconds'] + rates['feature_seconds']
            elif name in panel.WIDTH_POLICIES or name == 'fixed_plane_combined':
                work = rates['width_seconds']
            else:
                work = 0.
            if 'B' in case or 'D' in case:
                work += rates['allocation_seconds']
            online[seed] = work
        policies[name] = shared.step3.evaluate_case(
            plane_scores if name in ('candidate', 'fixed_plane_combined') else rows,
            case, scene.words, online, packet['seconds'][name], exact_native)
    strongest = max(fixed, key=lambda name: policies[name]['guarded_exact'])
    candidate = policies['candidate']
    lead = candidate['raw_exact'] - policies[strongest]['guarded_exact']
    summed_lead = sum(registration['dev_historical_leads']) + lead if not is_confirmation else None
    passed = candidate['all_selected_guards'] and lead >= 1 and candidate['raw_exact'] >= exact_native
    if not is_confirmation:
        passed = passed and summed_lead >= 0
    feature_total = fsum(times['restore_seconds'] + times['feature_seconds']
                         for times in packet['per_seed_feature_work'].values())
    full_feature_charge = {
        str(row['seed']): fsum((row['replay_seconds'], feature_total, packet['seconds']['candidate'],
                              packet['per_seed_feature_work'][str(row['seed'])]['allocation_seconds']))
        for row in candidate['seeds']
    }
    result_path = matrix.parent / 'decision.json'
    freeze(result_path, {
        'room': scene.slug, 'confirmation': is_confirmation, 'protocol_sha256': sha(matrix / 'protocol.json'),
        'choices_sha256': sha(matrix / 'residual_plane_choices.json'), 'matrix_audit_sha256': sha(matrix / 'matrix_audit.json'),
        'audited_standard_endpoints': audit['audited_endpoints'], 'scored_plane_endpoints': len(plane_scores),
        'plane_scores_sha256': plane_hashes, 'reads_per_policy': 12, 'policies': policies, 'native': exact_native,
        'strongest_fixed': strongest, 'lead': lead, 'summed_dev_lead': summed_lead,
        'candidate_seconds_if_each_seed_charges_all_fit_feature_work': full_feature_charge,
        'development_gate': passed if not is_confirmation else None, 'formal_stage5_complete': is_confirmation and passed,
        'stage6_ready': is_confirmation and passed,
    })
    if passed and not is_confirmation:
        locked = [Path(p) for p in registration['sha256']] + [REGISTRATION, Path(__file__), result_path,
                  Path(replay.__file__), Path(shared.__file__), BACKEND]
        freeze(FREEZE, {'reserved_scene': registration['reserved_confirmation']['scene'],
                       'runtime': packet['runtime'], 'sha256': {p.as_posix(): sha(p) for p in locked}})
    print(scene.slug, {name: info['raw_exact'] for name, info in policies.items()}, 'lead', lead, 'passed', passed,
          flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('fit', 'localize', 'qualify', 'run'))
    parser.add_argument('--rank', type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    source, matrix, is_confirmation, registration = inputs(args.rank, args.phase)
    if args.phase == 'fit':
        shared.intake.build_fit(source)
    elif args.phase == 'localize':
        shared.intake.localize(source)
    else:
        scene = qualify(source, matrix)
        if args.phase == 'run':
            choices = seal_choices(scene, registration)
            if is_confirmation:
                require(choices['runtime'] == read(FREEZE)['runtime'], 'Confirmation runtime changed')
            trained = train(scene, choices['cases'], source)
            score(scene, choices, trained, registration, is_confirmation)


if __name__ == '__main__':
    main()
