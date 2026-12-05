"""Qualify the released floral display and evaluate the full-weight development replay."""

from argparse import ArgumentParser
from dataclasses import replace
from math import fsum, isclose
from pathlib import Path
import sqlite3
from time import perf_counter

import cv2
import numpy as np
import pycolmap
import torch

import run_split_or_rescan_stage5_development_room as shared
from screen_split_or_rescan_stage5_panel import Archive, triangulate_fit


OUT = shared.ROOT / 'stage5_recovery_step3_floral_20261203'
ROLES = {
    'meats': {'targeted': [23, 180], 'wide': [5, 11], 'score': [21, 184]},
    'oliver': {'targeted': [257, 258], 'wide': [26, 172], 'score': [178, 182]},
}
CLOSE = set(range(17, 25)) | set(range(173, 185)) | set(range(253, 262))
read, sha, freeze = shared.read, shared.sha, shared.freeze
replay, joint = shared.replay, shared.joint
require = shared.step3.require


def source():
    spec_path, tracks_path = OUT / 'source_spec.json', OUT / 'source_tracks.json'
    seal = OUT / 'registration.json'
    if seal.exists():
        packet = read(seal)
        require(packet['spec_sha256'] == sha(spec_path) and packet['tracks_sha256'] == sha(tracks_path) and
                packet['room_registration_sha256'] == sha(OUT / 'room_registration.json'),
                'Changed registered source')
        return shared.intake.Source('floral_display', OUT / 'source', spec_path, tracks_path,
                                    packet['roles'], set(packet['close_and_excluded']), packet['reference'])
    spec, tracks = read(spec_path), read(tracks_path)
    archive = Archive(spec['scene'])
    poses = archive.poses
    centers = {f: -p[:, :3].T @ p[:, 3] for f, p in poses.items()}
    held = {f for roles in ROLES.values() for ids in roles.values() for f in ids}
    hashes = {}
    duplicates = []
    for name, roles in ROLES.items():
        rows = tracks[name]
        focus = triangulate_fit(list(rows.values()), poses, archive.new_k_opencv)[0].mean(0)
        for role, frames in roles.items():
            for a in frames:
                for b in sorted(set(map(int, rows)) - held - CLOSE):
                    u, v = centers[a] - focus, centers[b] - focus
                    if (np.linalg.norm(u - v) > .04 * min(np.linalg.norm(u), np.linalg.norm(v))
                            or u @ v < np.linalg.norm(u) * np.linalg.norm(v) * np.cos(np.deg2rad(2))):
                        continue
                    for frame in (a, b):
                        if frame not in hashes:
                            small = cv2.resize(archive.gray(frame), (32, 32), interpolation=cv2.INTER_AREA)
                            coeff = cv2.dct(small.astype(np.float32))[:8, :8].ravel()[1:]
                            hashes[frame] = coeff > np.median(coeff)
                    distance = int(np.count_nonzero(hashes[a] != hashes[b]))
                    if distance <= 4:
                        duplicates.append({'fixture': name, 'role': role, 'held_out': a,
                                           'excluded_fit': b, 'hash_distance': distance})
    excluded = CLOSE | {row['excluded_fit'] for row in duplicates}
    supports = {name: sorted(set(map(int, rows)) - held - excluded) for name, rows in tracks.items()}
    print('Source fit support', supports, 'fit near duplicates', duplicates, flush=True)
    require(all(len(frames) >= 6 for frames in supports.values()), 'Insufficient source-visible fit support')
    freeze(seal, {'room_registration_sha256': sha(OUT / 'room_registration.json'), 'scene': spec['scene'],
                 'roles': ROLES, 'reference': 187, 'close_and_excluded': sorted(excluded),
                 'close_pass_windows': sorted(CLOSE), 'archived_pose_near_duplicates': duplicates,
                 'candidate_fit_support': supports, 'spec_sha256': sha(spec_path), 'tracks_sha256': sha(tracks_path)})
    return source()


def remap(candidate):
    """Bridge the disconnected fit sweep using additional fit-to-fit image matches."""
    start = perf_counter()
    initial = candidate.out / 'fit_only'
    receipt_path = initial / 'receipt.json'
    receipt = read(receipt_path)
    names = receipt['input_images']
    registered = set(receipt['models'][0]['registered_images'])
    archive = Archive(read(candidate.spec)['scene'])
    poses = {name: archive.poses[int(Path(name).stem)] for name in names}
    centers = {name: -pose[:, :3].T @ pose[:, 3] for name, pose in poses.items()}
    stride = np.median([np.linalg.norm(centers[b] - centers[a]) for a, b in zip(names, names[1:])])
    def view_distance(a, b):
        angle = np.arccos(np.clip(poses[a][2, :3] @ poses[b][2, :3], -1., 1.))
        distance = np.linalg.norm(centers[a] - centers[b])
        return distance / (10 * stride) + 2 * angle

    pairs = sorted({(a, b) for a in set(names) - registered
                    for b in sorted(registered, key=lambda b: (view_distance(a, b), b))[:6]})
    target = OUT / 'source_map_v2'
    target.mkdir(exist_ok=True)
    fit = target / 'fit_only'
    fit.mkdir(exist_ok=True)
    pair_path = target / 'fit_match_pairs.txt'
    pair_path.write_text(''.join(f'{a} {b}\n' for a, b in pairs), encoding='ascii')
    freeze(target / 'source_split.json', read(candidate.out / 'source_split.json'))
    images = target / 'undistorted'
    images.mkdir(exist_ok=True)
    split = read(target / 'source_split.json')
    retained = set(split['fit']) | set(split['context']) | {
        f for roles in split['roles'].values() for ids in roles.values() for f in ids}
    for frame in sorted(retained):
        name = f'{frame:05d}.png'
        if not (images / name).exists():
            (images / name).hardlink_to(candidate.out / 'undistorted' / name)
    database = fit / 'features.db'
    if not database.exists():
        with sqlite3.connect(initial / 'features.db') as old, sqlite3.connect(database) as new:
            old.backup(new)
    with pycolmap.Database.open(database) as db:
        require({image.name for image in db.read_all_images()} == set(names), 'Non-fit image in bridge database')
    pycolmap.match_image_pairs(database, pycolmap.FeatureMatchingOptions(num_threads=5),
                              pycolmap.ImportedPairingOptions(match_list_path=pair_path),
                              device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions(num_threads=5, random_seed=43, multiple_models=False,
                                                ba_refine_focal_length=False, ba_refine_extra_params=False)
    models = pycolmap.incremental_mapping(database, images, fit, options)
    records = []
    for index, model in models.items():
        mapped = sorted(image.name for image in model.images.values() if image.has_pose)
        require(set(mapped) <= set(names), 'Non-fit pose in bridge reconstruction')
        records.append({'index': index, 'registered_images': mapped,
                        'tracks_le_2px': sum(p.error <= 2 for p in model.points3D.values())})
    freeze(fit / 'receipt.json', {
        'input_images': names, 'models': records, 'elapsed_seconds': perf_counter() - start,
        'independent_of_released_poses_and_points': True, 'released_poses_used_for_pair_proposals_only': True,
        'previous_fit_receipt_sha256': sha(receipt_path), 'additional_pairs': len(pairs),
        'pair_list_sha256': sha(pair_path),
    })


def audit_source(scene):
    duplicates = []
    hashes = {}
    for word in scene.words:
        focus = scene.quads[word].mean(0)
        centers = {f: -p[:, :3].T @ p[:, 3] - focus for f, p in scene.poses.items()}
        for role, ids in scene.roles[word].items():
            for a in ids:
                for b in scene.fit_views(word):
                    u, v = centers[a], centers[b]
                    if (np.linalg.norm(u - v) > .04 * min(np.linalg.norm(u), np.linalg.norm(v))
                            or u @ v < np.linalg.norm(u) * np.linalg.norm(v) * np.cos(np.deg2rad(2))):
                        continue
                    for frame in (a, b):
                        if frame not in hashes:
                            hashes[frame] = replay.pixel_hash(scene.paths[frame])
                    if np.count_nonzero(hashes[a] != hashes[b]) <= 4:
                        duplicates.append((word, role, a, b))
    require(not duplicates, f'Fit-localized near duplicates: {duplicates}')
    freeze(scene.out / 'source_audit.json', {
        'source_protocol_sha256': sha(scene.out / 'protocol.json'), 'near_duplicates': duplicates,
        'fit_cameras': len(scene.frames), 'withheld_cameras': 37,
        'fit_views_per_target': {word: len(scene.fit_views(word)) for word in scene.words},
        'context_contact_sheet_sha256': sha(OUT / 'context_source_review.jpg'),
    })


def corrected_crop(candidate):
    corrected = OUT / 'source_spec_crop_v2.json'
    probe_path = OUT / 'oliver_decode_crop_probe.json'
    alternate = next(row for row in read(probe_path) if row['bounds'] == [.05, .1, .95, .9]
                     and row['crop_size'] == [172, 60])
    require(alternate['exact'] == 4, 'OLIVER source OCR did not reproduce on the saved RGB')
    spec = read(candidate.spec)
    spec['targets']['oliver']['crop_size'] = alternate['crop_size']
    freeze(corrected, spec)
    freeze(OUT / 'source_crop_amendment.json', {
        'prior_spec_sha256': sha(candidate.spec), 'amended_spec_sha256': sha(corrected),
        'probe_sha256': sha(probe_path), 'changed_only': 'OLIVER OCR resampling size from 162x57 to 172x60',
        'raw_source_reads': alternate['read'], 'after_reconstruction_score_release': False,
    })
    return replace(candidate, spec=corrected)


def evaluate(scene, matrix_audit):
    out = scene.out
    seed_rows = replay.read_csv(out / 'per_seed.csv')
    metrics = {(int(r['seed']), r['case']): r for r in seed_rows}
    seeds, cases = shared.step3.SEEDS, shared.step3.CASES
    require(len(seed_rows) == 27 and metrics.keys() == {(s, c) for s in seeds for c in cases},
            'Incomplete development matrix')
    choices = read(out / 'choices.json')
    features = shared.step3.checked(out / 'features.json', choices['features_sha256'])
    native = sum(int(metrics[s, 'AA'][f'{w}_exact']) for s in seeds for w in scene.words)
    for (seed, case), row in metrics.items():
        root = out / f'seed{seed}'
        branch = root / case
        receipt = read(branch / 'receipt.json')
        require(receipt['schedule_sha256'] == sha(root / 'schedule.json') and
                receipt['replay_seconds'] == float(row['replay_seconds']),
                f'Schedule or timing mismatch for {seed}/{case}')
        reads = replay.read_csv(branch / 'text.csv')
        require(len(reads) == 4 and all(int(read['exact']) == (read['ocr'] == read['target']) for read in reads),
                f'Invalid exact-read flags for {seed}/{case}')
        for word in scene.words:
            require(sum(read['ocr'] == word for read in reads if read['target'] == word) == int(row[f'{word}_exact']),
                    f'Invalid per-word OCR total for {seed}/{case}/{word}')
        native_views = {r['frame']: float(r['off_target_psnr_db'])
                        for r in replay.read_csv(root / 'AA/context.csv')}
        deltas = [float(r['off_target_psnr_db']) - native_views[r['frame']]
                  for r in replay.read_csv(branch / 'context.csv')]
        require(len(deltas) == 25 and isclose(fsum(deltas) / 25, float(row['mean_context_delta_db']), abs_tol=1e-10) and
                min(deltas) == float(row['worst_context_delta_db']),
                f'Invalid context deltas for {seed}/{case}')
    def evaluate_case(case, name):
        field = ('feature_seconds' if name in shared.panel.FULL_FEATURE_POLICIES else
                 'width_seconds' if name in shared.panel.WIDTH_POLICIES else None)
        seconds = {seed: fsum(row[field] for row in features if row['seed'] == seed) if field else 0.
                   for seed in seeds}
        return shared.step3.evaluate_case(metrics, case, scene.words, seconds, choices['decision_seconds'][name], native)

    fixed = {name: evaluate_case(choices['cases'][name], name) for name in shared.panel.folds.BASELINES}
    placements = {case: evaluate_case(case, 'frozen_predictor') for case in cases}
    strongest = max(row['guarded_exact'] for row in fixed.values())
    eligible = {case: row['raw_exact'] for case, row in placements.items()
                if row['all_selected_guards'] and row['raw_exact'] >= native}
    best = max(eligible.values(), default=None)
    freeze(out / 'development_decision.json', {
        'development_only': True, 'formal_stage5_complete': False, 'stage6_ready': False,
        'protocol_sha256': sha(out / 'protocol.json'), 'choices_sha256': sha(out / 'choices.json'),
        'recovery_recipe_sha256': sha(out / 'recovery_recipe.json'),
        'audit': matrix_audit, 'candidate_overhead': 'archived frozen predictor online features and decision',
        'native': native, 'strongest_fixed': strongest,
        'strongest_fixed_names': [name for name, row in fixed.items() if row['guarded_exact'] == strongest],
        'best_eligible': best, 'best_cases': [case for case, value in eligible.items() if value == best],
        'headroom': None if best is None else best - strongest, 'fixed_rules': fixed, 'placements': placements,
    })
    print(f'Floral display: Native {native}/12, strongest fixed {strongest}/12, best eligible {best}/12', flush=True)


def run(candidate, qualify_only):
    out = OUT / 'matrix'
    out.mkdir(exist_ok=True)
    scene = shared.confirmation.ConfirmationScene(candidate, out)
    audit_source(scene)
    print(f'Qualified {len(scene.frames)} fit cameras and 37 localized held-out views', flush=True)
    if qualify_only:
        return
    for path, digest in read(out / 'protocol.json')['source_sha256'].items():
        replay.matrix.check_file(Path(path), digest)
    freeze(out / 'recovery_recipe.json', {
        'development_only': True, 'original_weight': 1., 'photo_weight': 1.,
        'joint_runner_sha256': sha(joint.RECIPE), 'original_runner_sha256': sha(Path(shared.__file__)),
        'runner_sha256': sha(Path(__file__)), 'source_audit_sha256': sha(out / 'source_audit.json'),
        'registration_sha256': sha(OUT / 'registration.json'), 'torch': str(torch.__version__),
        'numpy': np.__version__, 'opencv': cv2.__version__,
    })
    shared.confirmation.freeze_case_selection(scene)
    replay.matrix.check_file(out / 'features.json', read(out / 'choices.json')['features_sha256'])
    for seed in shared.step3.SEEDS:
        root = out / f'seed{seed}'
        state = root / 'warm.pt'
        allocation = root / 'allocation.json'
        if not allocation.exists():
            params, optimizers, _ = replay.restore(state, np.random.default_rng(seed + 500))
            freeze(allocation, replay.allocation(scene, params))
            del params, optimizers
        schedule = read(root / 'schedule.json')
        allocations = read(allocation)
        for case in shared.step3.CASES:
            if case in ('AA', 'BA', 'AB'):
                shared.original_branch(scene, seed, case, schedule, state, allocations)
            else:
                joint.branch(scene, seed, case)
    del scene.images
    torch.cuda.empty_cache()
    replay.score(scene)
    matrix_audit = shared.audit.audit(out)
    freeze(out / 'matrix_audit.json', matrix_audit)
    evaluate(scene, matrix_audit)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('register', 'fit', 'remap', 'localize', 'qualify', 'run'))
    parser.add_argument('--bridged-map', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    candidate = source()
    if args.bridged_map:
        candidate = corrected_crop(replace(candidate, out=OUT / 'source_map_v2'))
    if args.phase == 'fit':
        shared.intake.build_fit(candidate)
    elif args.phase == 'remap':
        remap(candidate)
    elif args.phase == 'localize':
        shared.intake.localize(candidate)
    elif args.phase in ('qualify', 'run'):
        run(candidate, args.phase == 'qualify')
