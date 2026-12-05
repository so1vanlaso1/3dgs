"""Qualify and replay the released toy display with the Stage 5 recovery recipe."""

from argparse import ArgumentParser
from math import fsum, isclose, isfinite
from pathlib import Path
import sqlite3
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import pycolmap
import torch

import audit_split_or_rescan_stage5_recovery_step1 as audit
import evaluate_split_or_rescan_stage5_recovery_step3 as step3
import qualify_split_or_rescan_stage5_beverage as intake
import run_split_or_rescan_stage5_observation_confirmation as confirmation
import run_split_or_rescan_stage5_recovery_step1 as joint
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze


ROOT = Path('results/split_or_rescan')
OUT = ROOT / 'stage5_recovery_step3_toy_20261203'
PRIOR = ROOT / 'stage5_timed_panel_v2_20261202/rank01'
replay = joint.replay
panel = step3.panel


def register():
    spec_path = PRIOR / 'spec.json'
    tracks_path = PRIOR / 'source_tracks.json'
    spec = read(spec_path)
    close = set(range(224, 241)) | set(range(260, 301)) | set(range(330, 350))
    roles = {name: spec['roles'][name] for name in spec['panels']}
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / 'registration.json', {
        'purpose': 'Step 3 independent physical development room, with previously released timed outcomes',
        'scene': spec['scene'], 'room': 'toy_display', 'roles': roles, 'close_pass': sorted(close),
        'source_spec_sha256': sha(spec_path), 'source_tracks_sha256': sha(tracks_path),
        'recipe': 'full-weight joint original and masked photo loss; same K=2 recovery schedule',
        'rule': 'unchanged sampling/residual rule with medians from beverage and dinosaur fit profiles',
        'primary_outcome': 'eligible room headroom above strongest of eight guarded fixed policies',
        'confirmation_policy_frozen': False, 'formal_stage5_complete': False, 'stage6_ready': False,
    })
    return intake.Source('toy_display', OUT / 'source_v2', spec_path, tracks_path, roles, close,
                         spec['wide_reference_frame'])


def fit(source):
    """Reuse only per-image features and retained-to-retained matches from intake."""
    started = perf_counter()
    original = OUT / 'source'
    split = read(original / 'source_split.json')
    screen_path = OUT / 'released_pose_near_duplicate_screen.json'
    screen = read(screen_path)['near_duplicates_against_target_visible_fit']
    excluded = sorted({row['fit'] for roles in screen.values() for matches in roles.values() for row in matches})
    step3.require(excluded == [29, 124] and set(excluded) <= set(split['fit']), 'Unexpected fit exclusions')
    split['fit'] = sorted(set(split['fit']) - set(excluded))
    source.out.mkdir(exist_ok=True)
    images = source.out / 'undistorted'
    images.mkdir(exist_ok=True)
    retained = set(split['fit']) | set(split['context'])
    retained.update(f for roles in split['roles'].values() for ids in roles.values() for f in ids)
    for frame in sorted(retained):
        name = f'{frame:05d}.png'
        if not (images / name).exists():
            joint.copy_verified(original / 'undistorted' / name, images / name)
    freeze(source.out / 'source_split.json', split)
    freeze(OUT / 'near_duplicate_amendment.json', {
        'excludes_fit_frames': excluded, 'screen_sha256': sha(screen_path),
        'retained_target_and_context_roles': True, 'reconstruction_scores_seen_under_joint_recipe': False,
    })
    fit_root = source.out / 'fit_only'
    fit_root.mkdir(exist_ok=True)
    database = fit_root / 'features.db'
    with sqlite3.connect(database) as dest:
        if not dest.execute("SELECT name FROM sqlite_master WHERE name = 'images'").fetchone():
            with sqlite3.connect(original / 'fit_only' / 'features.db') as prior:
                prior.backup(dest)
        dest.execute('PRAGMA foreign_keys=ON')
        with dest:
            removed = dest.execute('SELECT image_id FROM images WHERE name IN (?, ?)',
                                   tuple(f'{f:05d}.png' for f in excluded)).fetchall()
            for (image_id,) in removed:
                for table in ('matches', 'two_view_geometries'):
                    dest.execute(f'DELETE FROM {table} WHERE pair_id / 2147483647 = ? OR pair_id % 2147483647 = ?',
                                 (image_id, image_id))
                dest.execute('DELETE FROM frames WHERE frame_id IN (SELECT frame_id FROM frame_data WHERE data_id=?)',
                             (image_id,))
                dest.execute('DELETE FROM images WHERE image_id=?', (image_id,))
        names = [f'{f:05d}.png' for f in split['fit']]
        step3.require({row[0] for row in dest.execute('SELECT name FROM images')} == set(names) and
                      not dest.execute('PRAGMA foreign_key_check').fetchall(), 'Invalid fit-only database')
    pycolmap.match_sequential(database, pycolmap.FeatureMatchingOptions(num_threads=5),
                             pycolmap.SequentialPairingOptions(overlap=7), device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions(num_threads=5, random_seed=43, multiple_models=False,
                                                ba_refine_focal_length=False, ba_refine_extra_params=False)
    models = pycolmap.incremental_mapping(database, images, fit_root, options)
    records = []
    for index, model in models.items():
        registered = sorted(image.name for image in model.images.values() if image.has_pose)
        step3.require(set(registered) <= set(names), 'Non-fit views reached the map')
        records.append({'index': index, 'registered_images': registered,
                        'tracks_le_2px': sum(p.error <= 2 for p in model.points3D.values())})
    write(fit_root / 'receipt.json', {
        'input_images': names, 'independent_of_released_poses_and_points': True,
        'excluded_near_duplicate_fit_frames': excluded, 'elapsed_seconds': perf_counter() - started,
        'models': records,
    })


def original_branch(scene, seed, case, schedule, state, allocation):
    root = scene.out / f'seed{seed}'
    branch = root / case
    branch.mkdir(exist_ok=True)
    receipt_path = branch / 'receipt.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
        step3.require(receipt['start_sha256'] == sha(state) and
                      receipt['schedule_sha256'] == sha(root / 'schedule.json'), 'Mismatched resume state')
        for name, digest in receipt['sha256'].items():
            replay.matrix.check_file(branch / name, digest)
        return
    word = scene.words[1 if case == 'AB' else 0]
    split = allocation[word] if case != 'AA' else None
    params, optimizers, _ = replay.restore(state, np.random.default_rng(seed + 500))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = perf_counter()
    if split and split['realized_splits']:
        replay.matrix.install_split(params, optimizers, np.asarray(split['parents']), np.asarray(split['donors']))
    events = []
    for index, (role, frame) in enumerate(replay.schedule_events(schedule, [], replay.OPS)):
        step = replay.WARM_UPDATES + index
        loss = replay.update(step, params, optimizers, scene.sample(frame), scene.size)
        events.append({'step': step, 'role': role, 'frame': frame, 'loss': loss, 'original_frame': frame,
                       'original_loss': loss, 'photo_loss': ''})
    replay.matrix.verify_timeline(events, schedule, [], replay.WARM_UPDATES)
    step3.require(all(isfinite(row['loss']) for row in events) and len(params['means']) == replay.matrix.CAP and
                  all(torch.isfinite(p).all() for p in params.values()), f'Invalid endpoint {seed}/{case}')
    torch.cuda.synchronize()
    seconds = perf_counter() - started
    replay.csv_rows(branch / 'updates.csv', events)
    torch.save({name: param.detach().cpu() for name, param in params.items()}, branch / 'model.pt')
    write(receipt_path, {
        'seed': seed, 'case': case, 'target': word, 'action': 'A' if case == 'AA' else 'B',
        'photo_frames': [], 'replay_seconds': seconds, 'capture_seconds': None,
        'start_sha256': sha(state), 'schedule_sha256': sha(root / 'schedule.json'),
        'recipe_sha256': sha(joint.RECIPE), 'original_runner_sha256': sha(Path(__file__)),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'gaussians': replay.matrix.CAP,
        'split': split, 'optimizer_steps': len(events), 'forward_renders': len(events),
        'backward_passes': len(events), 'supplemental_unique_images': 0,
        'sha256': {name: sha(branch / name) for name in ('updates.csv', 'model.pt')},
    })
    print(f'{scene.name} {seed}/{case} {seconds:.1f}s', flush=True)


def seal_folds(scene):
    path = scene.out / 'development_choices.json'
    sources = {room: step3.initial(room) for room in step3.ROOMS}
    saved = read(scene.out / 'choices.json')
    measured = step3.checked(scene.out / 'features.json', saved['features_sha256'])
    step3.require(len(measured) == 6 and {(row['artifact'], row['seed']) for row in measured} ==
                  {(word, seed) for word in scene.words for seed in step3.SEEDS}, 'Missing initial target features')
    for row in measured:
        warm = read(scene.out / f"seed{row['seed']}" / 'warm.json')
        step3.require(row['session'] == scene.name and row['roi'] == 'fit_only_svd' and
                      row['checkpoint_sha256'] == warm['checkpoint_sha256'] and
                      {view['frame'] for view in row['per_view']} <= set(scene.frames),
                      'Feature measurement included non-fit evidence')
    profiles = {room: source[4] for room, source in sources.items()}
    profiles[scene.name] = saved['profiles']
    inputs = {room: source[0] / 'features.json' for room, source in sources.items()}
    inputs[scene.name] = scene.out / 'features.json'
    hashes = {str(filepath): sha(filepath) for filepath in inputs.values()}
    if path.exists():
        existing = read(path)
        step3.require(existing['features_sha256'] == hashes and
                      existing['archived_choices_sha256'] == sha(scene.out / 'choices.json'),
                      'Changed sealed choice inputs')
        return existing
    folds = {}
    for room in profiles:
        train_rooms = [other for other in profiles if other != room]
        cutoffs = {key: median(row[key] for other in train_rooms for row in profiles[other].values())
                   for key in step3.COLUMNS}
        features = read(inputs[room])
        started = perf_counter()
        case, reason = step3.sampling_rule(panel.folds.profiles(features, room), cutoffs)
        folds[room] = {'training_rooms': train_rooms, 'case': case, 'cutoffs': cutoffs, 'reason': reason,
                       'decision_seconds': perf_counter() - started}
    packet = {'folds': folds, 'features_sha256': hashes,
              'archived_choices_sha256': sha(scene.out / 'choices.json'), 'development_only': True}
    freeze(path, packet)
    return packet


def audit_source(scene):
    counts = {}
    duplicates = []
    hashes = {}
    for word in scene.words:
        fit = scene.fit_views(word)
        focus = scene.quads[word].mean(0)
        counts[word] = len(fit)
        for role, frames in scene.roles[word].items():
            for a in frames:
                pa = scene.poses[a]
                u = -pa[:, :3].T @ pa[:, 3] - focus
                for b in fit:
                    pb = scene.poses[b]
                    v = -pb[:, :3].T @ pb[:, 3] - focus
                    length = np.linalg.norm(u) * np.linalg.norm(v)
                    if np.linalg.norm(u - v) > .04 * min(np.linalg.norm(u), np.linalg.norm(v)):
                        continue
                    if u @ v < length * np.cos(np.deg2rad(2)):
                        continue
                    for frame in (a, b):
                        if frame not in hashes:
                            hashes[frame] = replay.pixel_hash(scene.paths[frame])
                    distance = int(np.count_nonzero(hashes[a] != hashes[b]))
                    if distance <= 4:
                        duplicates.append({'target': word, 'role': role, 'held_out': a, 'fit': b,
                                           'hash_distance': distance})
    result = {'source_protocol_sha256': sha(scene.out / 'protocol.json'),
              'contact_sheet_sha256': sha(OUT / 'context_source_review.jpg'),
              'amendment_sha256': sha(OUT / 'near_duplicate_amendment.json'),
              'fit_cameras': len(scene.frames), 'localized_context_cameras': len(scene.context),
              'fit_views_per_target': counts, 'near_duplicates': duplicates,
              'context_scope': 'toy display, nearby floor and neighboring visible shelves'}
    freeze(scene.out / 'source_audit.json', result)
    step3.require(not duplicates, f'Near duplicates after fit-only localization: {duplicates}')


def evaluate(scene, packet, matrix_audit):
    def inputs(folder, words):
        rows = {(int(r['seed']), r['case']): r for r in replay.read_csv(folder / 'per_seed.csv')}
        step3.require(set(rows) == {(s, c) for s in step3.SEEDS for c in step3.CASES}, 'Incomplete replay')
        native = sum(int(rows[seed, 'AA'][word + '_exact']) for seed in step3.SEEDS for word in words)
        return rows, native

    def feature_time(room, field):
        path = next(Path(path) for path in packet['features_sha256'] if room in Path(path).parts
                    or (room == scene.name and Path(path).parent == scene.out))
        features = step3.checked(path, packet['features_sha256'][str(path)])
        return {seed: fsum(row[field] for row in features if row['seed'] == seed) if field else 0.
                for seed in step3.SEEDS}

    out = scene.out
    rows, native = inputs(out, scene.words)
    for (seed, case), row in rows.items():
        root = out / f'seed{seed}'
        branch = root / case
        receipt = read(branch / 'receipt.json')
        step3.require(receipt['schedule_sha256'] == sha(root / 'schedule.json') and
                      float(row['replay_seconds']) == receipt['replay_seconds'],
                      f'Timing or schedule mismatch for {seed}/{case}')
        reads = replay.read_csv(branch / 'text.csv')
        step3.require(len(reads) == 4 and all(int(r['exact']) == (r['ocr'] == r['target']) for r in reads),
                      f'Invalid exact read flags for {seed}/{case}')
        for word in scene.words:
            step3.require(sum(r['ocr'] == word for r in reads if r['target'] == word) ==
                          int(row[word + '_exact']), f'Invalid exact count for {word} in {seed}/{case}')
        native_views = {r['frame']: float(r['off_target_psnr_db'])
                        for r in replay.read_csv(root / 'AA/context.csv')}
        deltas = [float(r['off_target_psnr_db']) - native_views[r['frame']]
                  for r in replay.read_csv(branch / 'context.csv')]
        step3.require(isclose(fsum(deltas) / 25, float(row['mean_context_delta_db']), abs_tol=1e-10) and
                      min(deltas) == float(row['worst_context_delta_db']),
                      f'Invalid context score summary for {seed}/{case}')
    online = feature_time(scene.name, 'feature_seconds')
    choices = read(out / 'choices.json')
    fixed = {}
    for name, case in choices['cases'].items():
        field = ('feature_seconds' if name in panel.FULL_FEATURE_POLICIES else
                 'width_seconds' if name in panel.WIDTH_POLICIES else None)
        fixed[name] = step3.evaluate_case(rows, case, scene.words, feature_time(scene.name, field),
                                          choices['decision_seconds'][name], native)
    fold = packet['folds'][scene.name]
    placements = {case: step3.evaluate_case(rows, case, scene.words, online, fold['decision_seconds'], native)
                  for case in step3.CASES}
    strongest = max(fixed[name]['guarded_exact'] for name in panel.folds.BASELINES)
    eligible = {case: row['raw_exact'] for case, row in placements.items()
                if row['all_selected_guards'] and row['raw_exact'] >= native}
    best = max(eligible.values(), default=None)
    previous_path = ROOT / 'stage5_recovery_step2_20261203/full_weight_headroom.json'
    previous = read(previous_path)
    tests = {}
    for room, fold in packet['folds'].items():
        if room == scene.name:
            result, baseline, floor = placements[fold['case']], strongest, native
        else:
            folder = step3.ROOTS['full_weight'] / room
            protocol = read(folder / 'protocol.json')
            words = tuple(protocol['roles'])
            for path, digest in protocol['source_sha256'].items():
                replay.matrix.check_file(Path(path), digest)
            old_rows, floor = inputs(folder, words)
            step3.require(previous[room]['source_seal_valid'] and
                          audit.audit(folder) == previous[room]['audit'], f'{room}: archived audit changed')
            result = step3.evaluate_case(old_rows, fold['case'], words, feature_time(room, 'feature_seconds'),
                                         fold['decision_seconds'], floor)
            baseline = previous[room]['strongest_fixed']
        tests[room] = {**result, 'strongest_fixed': baseline, 'native': floor,
                       'lead': result['guarded_exact'] - baseline, 'vs_native': result['guarded_exact'] - floor}
    leads = [r['lead'] for r in tests.values()]
    guards = all(r['all_selected_guards'] for r in tests.values())
    freeze(out / 'development_decision.json', {
        'scope': 'independent physical display scene, object-context preservation',
        'audit': matrix_audit, 'source_protocol_sha256': sha(out / 'protocol.json'),
        'development_choices_sha256': sha(out / 'development_choices.json'),
        'recovery_recipe_sha256': sha(out / 'recovery_recipe.json'),
        'previous_headroom_sha256': sha(previous_path),
        'native': native, 'strongest_fixed': strongest, 'best_eligible': best,
        'strongest_fixed_names': [name for name in panel.folds.BASELINES if fixed[name]['guarded_exact'] == strongest],
        'headroom': None if best is None else best - strongest,
        'best_cases': [case for case, count in eligible.items() if count == best],
        'policies': fixed, 'placements': placements, 'folds': tests,
        'readiness': {'summed_lead': sum(leads), 'every_fold_guarded': guards,
                      'meets_gate': max(leads) >= 1 and sum(leads) >= 0 and guards},
        'confirmation_policy_frozen': False, 'formal_stage5_complete': False, 'stage6_ready': False,
    })
    print(f'{scene.name}: Native {native}/12, strongest fixed {strongest}/12, best eligible {best}/12', flush=True)


def run(source, qualify_only):
    out = OUT / 'matrix'
    out.mkdir(exist_ok=True)
    scene = confirmation.ConfirmationScene(source, out)
    audit_source(scene)
    print(f'{scene.name}: qualified {len(scene.frames)} fit cameras and 37 localized holdouts', flush=True)
    if qualify_only:
        return
    protocol = read(out / 'protocol.json')
    for path, digest in protocol['source_sha256'].items():
        replay.matrix.check_file(Path(path), digest)
    freeze(out / 'recovery_recipe.json', {
        'development_only': True, 'original_weight': 1., 'photo_weight': 1.,
        'joint_runner_sha256': sha(joint.RECIPE), 'runner_sha256': sha(Path(__file__)),
        'stage3_rule_sha256': sha(Path(step3.__file__)), 'audit_sha256': sha(Path(audit.__file__)),
        'source_protocol_sha256': sha(out / 'protocol.json'), 'registration_sha256': sha(OUT / 'registration.json'),
        'source_audit_sha256': sha(out / 'source_audit.json'),
        'torch': str(torch.__version__), 'opencv': cv2.__version__, 'numpy': np.__version__,
    })
    confirmation.freeze_case_selection(scene)
    packet = seal_folds(scene)
    print('Development choices sealed before replay', flush=True)
    for seed in step3.SEEDS:
        root = out / f'seed{seed}'
        state = root / 'warm.pt'
        allocation_path = root / 'allocation.json'
        if not allocation_path.exists():
            params, optimizers, _ = replay.restore(state, np.random.default_rng(seed + 500))
            freeze(allocation_path, replay.allocation(scene, params))
            del params, optimizers
        schedule = read(root / 'schedule.json')
        allocation = read(allocation_path)
        for case in step3.CASES:
            if case in ('AA', 'BA', 'AB'):
                original_branch(scene, seed, case, schedule, state, allocation)
            else:
                joint.branch(scene, seed, case)
    del scene.images
    torch.cuda.empty_cache()
    replay.score(scene)
    matrix_audit = audit.audit(out)
    freeze(out / 'matrix_audit.json', matrix_audit)
    evaluate(scene, packet, matrix_audit)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('fit', 'localize', 'qualify', 'run'))
    phase = parser.parse_args().phase
    cv2.setNumThreads(2)
    source = register()
    if phase in ('fit', 'localize'):
        {'fit': fit, 'localize': intake.localize}[phase](source)
    else:
        run(source, phase == 'qualify')
