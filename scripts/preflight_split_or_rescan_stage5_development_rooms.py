"""Score-blind, CPU-only preflight for the development-first Stage 5 amendment.

Verifies, for both frozen development rooms and both fixture directions:

  1. correct target ordering and intervention case mapping;
  2. sealed source and evaluation frame identities;
  3. the fit-only common reference frame;
  4. camera coordinates and scene normalization;
  5. target crop masks (photo outer/inner masks and context off-target masks);
  6. native and reduced image dimensions;
  7. the fit-only 75th-percentile width calculation;
  8. positive reduced-mask support;
  9. absence of unintended dependencies on released reconstruction scores.

The script never opens a reconstruction score: no model checkpoint, outcome table, text/context
CSV, receipt, decision or release list exists under the sealed amendment directories yet, and
this preflight asserts that absence instead of reading any such file. CUDA is disabled for the
whole process, so every check below runs on CPU tensors only.
"""

import os

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from argparse import ArgumentParser
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
import pycolmap
import torch

sys.path.insert(0, str(Path(__file__).parent))

import run_split_or_rescan_stage5_two_scale as runner
from register_split_or_rescan_stage2 import read, sha
from run_split_or_rescan_exposure import freeze
from score_split_or_rescan_stage3 import room_mask


AMEND = runner.AMENDMENT
CORRECTION = Path('results/split_or_rescan/stage5_development_first_correction_20261206')
CORRECTION_DOCUMENT = Path('docs/STAGE5_PROTOCOL_CORRECTION_20261206.md')
EXECUTION_PLAN = CORRECTION / 'GPU_EXECUTION_COMMANDS_20261206.md'
RELEASE_AUDIT_SCRIPT = Path('scripts/audit_split_or_rescan_stage5_correction_released_rank30.py')
SCORE_ARTIFACTS = {'model.pt', 'text.csv', 'context.csv', 'per_seed.csv', 'updates.csv',
                   'score_release.json', 'decision.json', 'paired_reads.csv', 'training_reads.csv',
                   'receipt.json', 'installation.json', 'warm.pt', 'schedule.json', 'allocation.json',
                   'features.json', 'choices.json', 'development_decision.json',
                   'confirmation_decision.json', 'pre_score_release.json'}
# fit_only/receipt.json documents the reused fit map and is not a reconstruction score.
ALLOWED_UNDER_ROOMS = {'roles.json', 'source_spec.json', 'source_tracks.json', 'manifest_seal.json',
                       'protocol.json', 'receipt.json'}
RELEASED_ROOM_REFERENCES = ('panel.REGISTRATION', 'panel.ROOT', 'panel.LOCK', 'panel.room(',
                            'two_scale_development', 'comparisons.csv', 'RANKS',
                            'stage5_recovery_step3_residual_plane_two_rooms', 'rank19', 'rank30',
                            '(19, 30)')


def registered_utc(path):
    if path.exists():
        saved = read(path)
        return saved.get('registered_utc') or saved.get('verified_utc') or \
            datetime.now(timezone.utc).isoformat(timespec='seconds')
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class Results:
    def __init__(self):
        self.rows = []

    def check(self, name, room, direction, passed, detail=''):
        self.rows.append({'check': name, 'room': room, 'direction': direction,
                          'status': 'pass' if passed else 'FAIL', 'detail': str(detail)[:2000]})

    @property
    def failures(self):
        return [row for row in self.rows if row['status'] != 'pass']


def sealed_files(room_dir):
    return sorted(p for p in room_dir.rglob('*') if p.is_file())


def score_blind_walk(results, room_id, room_dir):
    """Assert no reconstruction-score artifact exists anywhere under the room directory."""
    offenders = []
    for path in sealed_files(room_dir):
        relative = path.relative_to(room_dir)
        if path.name in SCORE_ARTIFACTS and not (
                path.parent.name == 'fit_only' and path.name == 'receipt.json'):
            offenders.append(relative.as_posix())
        if relative.parts[0] in ('two_scale',) or relative.parts[0].startswith('plane_'):
            offenders.append(relative.as_posix())
    results.check('no_reconstruction_scores_present', room_id, None, not offenders, offenders)


def runner_dependency_scan(results):
    """The generalized runner must not depend on the released rooms or their archived scores."""
    source = Path(runner.__file__).read_text(encoding='utf-8')
    found = [token for token in RELEASED_ROOM_REFERENCES if token in source]
    results.check('runner_has_no_released_room_dependencies', None, None, not found, found)
    tree = ast.parse(source)
    score_names = {'per_seed.csv', 'text.csv', 'context.csv', 'score_release.json', 'model.pt'}
    # The selection path (width selection, case mapping, math verification) must be free of any
    # reconstruction-outcome artifact; report()/fit-phase control hashing happens after training.
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('photo_scales', 'case_fixture',
                                                               'verify_math_unchanged'):
            segment = ast.get_source_segment(source, node) or ''
            hits = [name for name in score_names if name in segment]
            results.check(f'selection_path_score_blind:{node.name}', None, None, not hits, hits)


def registration_seal_check(results):
    registration = read(AMEND / 'amendment_registration.json')
    mismatches = []
    for name, digest in registration['sealed_artifacts_sha256'].items():
        path = AMEND / name
        if not path.is_file() or sha(path) != digest:
            mismatches.append(name)
    results.check('amendment_registration_seal_intact', None, None, not mismatches, mismatches)
    return registration


def manifest_slots(results, manifest, room_id):
    slots = [slot for slot in manifest['endpoint_slots'] if slot['room'] == room_id]
    by_seed = {}
    for slot in slots:
        by_seed.setdefault(slot['seed'], []).append(slot)
    ok = (len(slots) == 36 and set(by_seed) == {43, 71, 101}
          and all(len(group) == 12 for group in by_seed.values()))
    families = {}
    for slot in slots:
        families[slot['family']] = families.get(slot['family'], 0) + 1
    results.check('endpoint_matrix_shape', room_id, None, ok and families == {
        'ordinary': 27, 'two_scale_plane': 6, 'single_scale_plane_control': 3},
        {'slots': len(slots), 'families': families})
    return slots
def role_frames_of(scene):
    return {f for data in scene.roles.values() for group in data.values() for f in group}


def room_bundle(room_id):
    """Load the sealed manifest artifacts and instantiate the production loader on CPU."""
    directory = AMEND / 'rooms' / room_id
    roles_doc = read(directory / 'roles.json')
    seal = read(directory / 'manifest_seal.json')
    protocol = read(directory / 'matrix' / 'protocol.json')
    source = runner.intake.Source(roles_doc['slug'], directory / 'fit_source',
                                  directory / 'source_spec.json', directory / 'source_tracks.json',
                                  roles_doc['roles'], set(roles_doc['close_frames']),
                                  roles_doc['wide_reference'])
    scene = runner.confirmation.ConfirmationScene(source, directory / 'matrix')
    return directory, roles_doc, seal, protocol, scene


def evidence_image_hashes(room_id):
    """Persisted qualification hashes for the held-out frames, read from the original evidence."""
    base = Path('results/split_or_rescan')
    if room_id == 'rank06_seek_undefeated':
        review = base / 'stage5_two_scale_fresh_intake_20261204/rank06_camera_coverage_review_20261205'
        measurements = read(review / 'qualification_measurements_20261205.json')
        hashes = {str(row['frame']): row['sha256'] for row in measurements['context']}
        for data in measurements['role_data'].values():
            for rows in data.values():
                for row in rows:
                    hashes[str(row['frame'])] = row['sha256']
        registration = read(review / 'fit_registration.json')
        fit = {int(name[6:11]): digest for name, digest in registration['fit_image_sha256'].items()}
        return hashes, fit
    audit_dir = base / 'stage5_source_first_intake_20261205/rank04_fit_only_denser'
    verification = read(audit_dir / 'role_verification.json')
    registration = read(audit_dir / 'fit_registration.json')
    return (dict(verification['role_and_context_sha256']),
            {int(name[6:11]): digest for name, digest in registration['fit_image_sha256'].items()})


def check_identities(results, room_id, directory, seal, protocol, scene, roles_doc):
    held_out, fit_hashes = evidence_image_hashes(room_id)
    mismatched = []
    for frame, digest in seal['image_sha256'].items():
        path = directory / 'fit_source' / 'undistorted' / f'{int(frame):05d}.png'
        if not path.is_file() or sha(path) != digest:
            mismatched.append(frame)
    results.check('sealed_image_hashes_reproduce', room_id, None, not mismatched, mismatched[:10])

    # Held-out frames must hash identically to the persisted qualification evidence.
    evidence_mismatch = []
    for frame, digest in held_out.items():
        path = directory / 'fit_source' / 'undistorted' / f'{int(frame):05d}.png'
        if path.is_file() and sha(path) != digest:
            evidence_mismatch.append(frame)
    results.check('held_out_hashes_match_qualification_evidence', room_id, None,
                  not evidence_mismatch, evidence_mismatch[:10])

    proto_mismatch = [f for f, d in protocol['frame_sha256'].items() if seal['image_sha256'].get(f) != d]
    results.check('protocol_frame_hashes_match_seal', room_id, None, not proto_mismatch, proto_mismatch[:10])

    frames, ctx = set(scene.frames), set(scene.context)
    role_frames = role_frames_of(scene)
    close = set(roles_doc['close_frames'])
    results.check('frame_sets_disjoint_and_sized', room_id, None,
                  not (frames & ctx) and not (frames & role_frames) and not (ctx & role_frames)
                  and not (frames & close) and len(ctx) == 25 and len(role_frames) == 12
                  and len(frames) == seal['fit_frames'],
                  {'fit': len(frames), 'context': len(ctx), 'roles': len(role_frames),
                   'close': len(close)})

    # Role and context identities equal the frozen roster and context freeze.
    roster = read(AMEND / 'development_roster.json')
    entry = next(item for item in roster['development_rooms'] if item['room'] == room_id)
    freeze_doc = read(AMEND / 'context_freeze.json')
    results.check('roster_matches_sealed_manifest', room_id, None,
                  entry['roles'] == {w: scene.roles[w] for w in entry['words_sealed_order']}
                  and entry['context_frozen'] == scene.context
                  and freeze_doc['rooms'][room_id]['frozen_context'] == scene.context
                  and entry['words_sealed_order'] == list(scene.words)
                  and entry['wide_reference'] == roles_doc['wide_reference'],
                  'roster/freeze/protocol agreement')

    # Every targeted and score role frame carries an exact-OCR qualification record.
    localization = read(directory / 'fit_source' / 'withheld_localization.json')
    bad = []
    for word in scene.words:
        rows = localization['targets'][word.lower()]['roles']
        for role in ('targeted', 'score'):
            for frame in scene.roles[word][role]:
                row = rows[str(frame)]
                if row['role'] != role or row['ocr'] != word:
                    bad.append((word, role, frame))
    results.check('score_and_target_frames_have_exact_ocr_records', room_id, None, not bad, bad)

    # Evaluation frame identities: exactly 4 score reads per endpoint (2 words x 2 views).
    expected = {(word, str(frame)) for word in scene.words for frame in scene.roles[word]['score']}
    held = set(scene.context) | role_frames
    results.check('evaluation_frame_identity', room_id, None,
                  len(expected) == 4 and all(int(frame) in held for _, frame in expected),
                  sorted(expected))


def check_common_reference(results, room_id, directory, seal, protocol, scene):
    evidence_root = Path('results/split_or_rescan')
    if room_id == 'rank06_seek_undefeated':
        audit_path = (evidence_root / 'stage5_two_scale_fresh_intake_20261204'
                      / 'rank06_camera_coverage_review_20261205' / 'withheld_camera_audit.json')
        review_path = (evidence_root / 'stage5_two_scale_fresh_intake_20261204'
                       / 'rank06_camera_coverage_review_20261205' / 'candidate_role_review.json')
    else:
        audit_path = (evidence_root / 'stage5_source_first_intake_20261205'
                      / 'rank04_fit_only_denser' / 'withheld_camera_audit.json')
        review_path = None
    model = pycolmap.Reconstruction(str(directory / 'fit_source' / 'fit_only' / '0'))
    camera = next(iter(model.cameras.values()))
    fit_poses = {int(Path(im.name).stem): im.cam_from_world().matrix()
                 for im in model.images.values() if im.has_pose}
    audit = read(audit_path)
    corners = {word: np.asarray(target['fit_quad'], dtype=np.float64)
               for word, target in audit['targets'].items()}
    normals = {word: np.cross(q[1] - q[0], q[3] - q[0]) for word, q in corners.items()}
    front = {}
    for word, quad in corners.items():
        first = audit['targets'][word]['fit'][0]['frame']
        pose = fit_poses[first]
        center = -(pose[:, :3].T @ pose[:, 3])
        front[word] = float(np.sign(normals[word] @ (center - quad.mean(0))))
    candidates = {}
    for frame in sorted(fit_poses):
        pose = fit_poses[frame]
        visible = {}
        for word, quad in corners.items():
            cam = quad @ pose[:, :3].T + pose[:, 3]
            if np.any(cam[:, 2] <= 0):
                continue
            center = -(pose[:, :3].T @ pose[:, 3])
            delta = center - quad.mean(0)
            incidence = float(normals[word] @ delta
                              / (np.linalg.norm(normals[word]) * np.linalg.norm(delta)))
            if front[word] * incidence <= 0.12:
                continue
            uv = camera.img_from_cam(cam) - 0.5
            if not (np.all(uv >= 0) and np.all(uv < [960, 540])):
                continue
            visible[word] = uv.tolist()
        if len(visible) == len(corners):
            candidates[frame] = visible
    wide_ref = min(candidates)
    means = {word: float(np.mean([point[0] for point in quad])) for word, quad in candidates[wide_ref].items()}
    order = sorted(means, key=means.get)
    results.check('common_reference_reproduced', room_id, None,
                  wide_ref == seal['wide_reference'] == protocol['wide_reference_frame']
                  and order == list(scene.words) and wide_ref in fit_poses
                  and wide_ref not in set(scene.context) | role_frames_of(scene),
                  {'wide_ref': wide_ref, 'order': order, 'candidates': len(candidates)})
    if room_id == 'rank06_seek_undefeated':
        review = read(review_path)
        sealed_candidates = sorted(int(f) for f in review['common_fit_projection_candidates'])
        results.check('rank06_candidate_set_matches_sealed_review', room_id, None,
                      sorted(candidates) == sealed_candidates,
                      {'recomputed': sorted(candidates)[:5], 'sealed': sealed_candidates[:5]})
    # The loader's own left-to-right gate on the registered intrinsics.
    from register_split_or_rescan_stage2 import project
    k = np.asarray(localization_intrinsics(directory))
    reference = {word: project(scene.quads[word], scene.poses[wide_ref], k)[0].mean(0).tolist()
                 for word in scene.words}
    results.check('wide_reference_order_under_registered_intrinsics', room_id, None,
                  reference[scene.words[0]][0] < reference[scene.words[1]][0], reference)


def localization_intrinsics(directory):
    localization = read(directory / 'fit_source' / 'withheld_localization.json')
    return localization['intrinsics']


def check_camera_and_normalization(results, room_id, directory, seal, protocol, scene):
    model = pycolmap.Reconstruction(str(directory / 'fit_source' / 'fit_only' / '0'))
    camera = next(iter(model.cameras.values()))
    focal, cx, cy, k1 = [float(v) for v in camera.params]
    localization = read(directory / 'fit_source' / 'withheld_localization.json')
    intrinsics = np.asarray(localization['intrinsics'], dtype=np.float64)
    results.check('intrinsics_match_fit_camera', room_id, None,
                  np.allclose(intrinsics, [[focal, 0., cx], [0., focal, cy], [0., 0., 1.]], atol=0, rtol=0)
                  and scene.k.tolist() == localization['intrinsics'],
                  {'camera': camera.model_name, 'params': camera.params.tolist(), 'k1': k1})

    # Normalization recomputed exactly as the loader does it.
    raw_poses = {int(Path(im.name).stem): im.cam_from_world().matrix()
                 for im in model.images.values() if im.has_pose}
    centers = {f: -p[:, :3].T @ p[:, 3] for f, p in raw_poses.items()}
    eligible = sorted(p_id for p_id, p in model.points3D.items() if p.error <= 2)
    results.check('fit_landmark_count', room_id, None, len(eligible) >= 10000
                  and len(eligible) == seal['fit_tracks_le_2px'], len(eligible))
    xyz = np.asarray([model.point3D(p_id).xyz for p_id in eligible])
    c = np.median(xyz, axis=0)
    s = 2 / np.median([np.linalg.norm(centers[f] - c) for f in scene.frames])
    quad_ok = all(np.allclose(scene.quads[word],
                              s * (np.asarray(localization['targets'][word.lower()]['fit_quad_world'],
                                              dtype=np.float64) - c))
                  for word in scene.words)
    results.check('scene_normalization_reproduced', room_id, None,
                  bool(np.isfinite(s) and s > 0) and quad_ok
                  and abs(float(protocol['fit_scene_scale']) - float(s)) < 1e-12
                  and np.allclose(np.asarray(protocol['initial_center']), c, atol=0, rtol=0),
                  {'scale': float(s), 'protocol_scale': float(protocol['fit_scene_scale'])})

    # Camera coordinates: cam_from_world convention, depths where the fixtures must be visible
    # (role frames and the wide reference), and quad re-projection against the persisted
    # per-role median errors, with the radial-vs-pinhole bound quantified there.
    worst_error, worst_bound = 0.0, 0.0
    depth_failures = []
    must_see = set(role_frames_of(scene)) | {int(protocol['wide_reference_frame'])}
    for frame, entry in localization['queries'].items():
        pose = np.asarray(entry['cam_from_world'], dtype=np.float64)
        if pose.shape != (3, 4) or entry['inliers'] < 30:
            depth_failures.append((frame, 'pose/inliers'))
        for word in scene.words:
            corners = np.asarray(localization['targets'][word.lower()]['fit_quad_world'], dtype=np.float64)
            cam = corners @ pose[:, :3].T + pose[:, 3]
            if int(frame) in must_see and not bool(np.all(cam[:, 2] > 0)):
                depth_failures.append((frame, word))
            radial = camera.img_from_cam(cam) - 0.5
            if int(frame) in must_see and bool(np.all(cam[:, 2] > 0)):
                pinhole = corners @ pose[:, :3].T + pose[:, 3]
                uv = pinhole @ intrinsics.T
                pinhole_uv = uv[:, :2] / uv[:, 2:3]
                worst_bound = max(worst_bound, float(np.abs(radial - pinhole_uv).max()))
            row = localization['targets'][word.lower()]['roles'].get(frame)
            if row is not None:
                error = float(np.median(np.linalg.norm(radial - np.asarray(row['quad']), axis=1)))
                worst_error = max(worst_error, abs(error - row['quad_median_error_px']))
    results.check('camera_coordinates_and_depths', room_id, None, not depth_failures, depth_failures)
    results.check('role_quad_reprojection_reproduced', room_id, None, worst_error < 1e-6,
                  f'max |recomputed - persisted| median quad error: {worst_error:.3e} px')
    results.check('radial_distortion_bound_quantified', room_id, None, worst_bound < 3.0,
                  f'max |SIMPLE_RADIAL - registered pinhole| on role/wide-reference frames: '
                  f'{worst_bound:.4f} px (ordering margins exceed 200 px; room-mask dilation is 49 px)')

    # Renamed model identities.
    names = sorted(im.name for im in model.images.values() if im.has_pose)
    results.check('renamed_model_frame_identities', room_id, None,
                  names == [f'{f:05d}.png' for f in sorted(centers)]
                  and sorted(centers) == sorted(protocol['fit']), len(names))


def expected_photos(case, words, roles):
    """Independent re-derivation of the registered photo-slot mapping for ordinary cases."""
    index = 0 if case[1] == 'A' else 1
    action = case[index]
    if action in 'AB':
        return [], None
    word = words[index]
    return list(roles[word]['wide' if action == 'E' else 'targeted']), word


def check_manifest_consistency(results, room_id, slots, scene):
    words = list(scene.words)
    problems = []
    for slot in slots:
        if slot['family'] == 'ordinary':
            photos, word = expected_photos(slot['case'], words, scene.roles)
            if slot['photo_frames'] != photos or slot['fixture'] != word:
                problems.append(slot['id'])
        elif slot['family'] == 'two_scale_plane':
            word, index = runner.case_fixture(slot['case'], words)
            if (slot['photo_frames'] != scene.roles[word]['targeted'] or slot['fixture'] != word
                    or slot['fixture_index'] != index or slot['loss'] != 'two_scale_50_50_photo'
                    or slot['installation_recipe'] != 'plane_local' or slot['split_dose'] != 16):
                problems.append(slot['id'])
        elif slot['family'] == 'single_scale_plane_control':
            if (slot['fixture'] != 'residual_selected' or slot['loss'] != 'standard_single_scale_photo'
                    or slot['installation_recipe'] != 'plane_local'
                    or not slot['resolves_to'].startswith('DA or AD')):
                problems.append(slot['id'])
        else:
            problems.append(slot['id'])
    results.check('manifest_slot_photo_and_fixture_mapping', room_id, None, not problems, problems)
    per_seed = {}
    for slot in slots:
        per_seed.setdefault(slot['seed'], {'ordinary': 0, 'two_scale': set(), 'control': 0})
        family = per_seed[slot['seed']]
        if slot['family'] == 'ordinary':
            family['ordinary'] += 1
        elif slot['family'] == 'two_scale_plane':
            family['two_scale'].add(slot['case'])
        else:
            family['control'] += 1
    ok = set(per_seed) == {43, 71, 101} and all(
        v['ordinary'] == 9 and v['two_scale'] == {'DA', 'AD'} and v['control'] == 1
        for v in per_seed.values())
    results.check('twelve_slots_per_seed_both_directions', room_id, None, ok,
                  {seed: {'ordinary': v['ordinary'], 'two_scale': sorted(v['two_scale']),
                          'control': v['control']} for seed, v in sorted(per_seed.items())})


def check_direction(results, room_id, case, scene):
    word, index = runner.case_fixture(case, scene.words)
    results.check('case_fixture_mapping', room_id, case,
                  word == scene.words[index] and index == case.index('D') and word in scene.roles,
                  {'word': word, 'index': index, 'words': scene.words})
    fit_views = scene.fit_views(word)
    frames = set(scene.frames)
    held = set(scene.context) | role_frames_of(scene)
    results.check('fit_only_width_inputs', room_id, case,
                  bool(fit_views) and set(fit_views) <= frames and not (set(fit_views) & held),
                  {'fit_views': fit_views})
    selection = runner.photo_scales(word, fit_views, scene.records[word], scene.roles[word], scene.size)
    widths = [scene.records[word][f]['width_px'] for f in sorted(fit_views)]
    recomputed = float(np.quantile(widths, .75))
    results.check('p75_width_reproduction', room_id, case,
                  recomputed == selection['chosen_width_px'] and selection['fit_percentile'] == 75
                  and sorted(selection['fit_widths_px']) == sorted(str(f) for f in fit_views),
                  {'recomputed': recomputed, 'sealed': selection['chosen_width_px'],
                   'n_fit_views': len(widths)})
    dims_ok, detail = True, {}
    for frame in scene.roles[word]['targeted']:
        photo = selection['photos'][str(frame)]
        native, reduced = photo['native_size'], photo['reduced_size']
        factor = selection['chosen_width_px'] / scene.records[word][frame]['width_px']
        ok = (all(n >= 1 for n in reduced) and all(r < n for r, n in zip(reduced, native))
              and 0 < factor < 1
              and photo['source_width_px'] == scene.records[word][frame]['width_px']
              and abs(photo['realized_width_px']
                      - scene.records[word][frame]['width_px'] * reduced[0] / native[0]) < 1e-9)
        dims_ok = dims_ok and ok
        detail[str(frame)] = {'native': native, 'reduced': reduced, 'factor': round(factor, 4),
                              'realized_width_px': round(photo['realized_width_px'], 3)}
    results.check('native_reduced_dimensions', room_id, case, dims_ok, detail)

    masks_ok, support_detail = True, {}
    for frame in scene.roles[word]['targeted']:
        record = scene.records[word][frame]
        quad = np.float32(record['quad'])
        x, y, w, h = cv2.boundingRect(quad)
        x0, y0 = max(0, x - 18), max(0, y - 18)
        x1, y1 = min(scene.size[0], x + w + 18), min(scene.size[1], y + h + 18)
        size = (x1 - x0, y1 - y0)
        outer = runner.replay.mask(quad - [x0, y0], size, 7)
        inner = cv2.erode(outer, np.ones((11, 11), np.uint8))
        rgb_crop = torch.from_numpy(scene.rgb(frame)[y0:y1, x0:x1])[None].float() / 255
        outer_t = torch.from_numpy(outer > 0)
        reduced_size = selection['photos'][str(frame)]['reduced_size']
        reduced = runner.ReducedPhoto(rgb_crop, outer_t, reduced_size)
        # loss() consumes the loader's NHWC crop; the identity loss must vanish and the
        # zero-prediction loss must be strictly positive (non-degenerate mask support).
        identity_loss = float(reduced.loss(rgb_crop))
        zero_loss = float(reduced.loss(torch.zeros_like(rgb_crop)))
        ok = (bool(inner.any()) and int(outer.sum()) > 0 and float(reduced.weight.sum()) > 0
              and float(reduced.normalizer) > 0 and identity_loss < 1e-9 and zero_loss > 0
              and tuple(reduced.target.shape) == (3, reduced_size[1], reduced_size[0])
              and tuple(rgb_crop.shape) == (1, size[1], size[0], 3))
        masks_ok = masks_ok and ok
        support_detail[str(frame)] = {'outer_px': int(outer.sum()), 'inner_px': int(inner.sum()),
                                      'reduced_weight_sum': float(reduced.weight.sum()),
                                      'reduced_normalizer': float(reduced.normalizer),
                                      'identity_loss': identity_loss, 'zero_prediction_loss': zero_loss}
    results.check('target_masks_and_positive_reduced_support', room_id, case, masks_ok, support_detail)


def check_context_masks(results, room_id, scene):
    k = scene.k.copy()
    k[:2, 2] -= .5
    ok, detail = True, {}
    for frame in scene.context:
        visible_words = []
        masks = []
        for word in scene.words:
            cam = scene.quads[word] @ scene.poses[frame][:3, :3].T + scene.poses[frame][:3, 3]
            in_front = bool(np.all(cam[:, 2] >= 0.05))
            on_screen = False
            if in_front:
                uv = cam @ k.T
                uv = uv[:, :2] / uv[:, 2:3]
                on_screen = bool(np.all(uv.mean(0) >= 0) and np.all(uv.mean(0) < [960, 540]))
            visible_words.append(on_screen)
            masks.append(room_mask(scene.size, scene.poses[frame], k, scene.quads[word]))
        keep = np.logical_and.reduce(masks)
        excluded = int((~keep).sum())
        # Positive off-target support is required everywhere. Whenever a fixture quad is fully
        # in front and its projection lands on screen, the exclusion region must be nonempty.
        frame_ok = bool(keep.sum()) > 0 and (excluded > 0 if any(visible_words) else True)
        ok = ok and frame_ok
        detail[str(frame)] = {'off_target_px': int(keep.sum()), 'excluded_px': excluded,
                              'fixtures_on_screen': visible_words}
    results.check('context_off_target_masks_positive_support', room_id, None, ok
                  and len(detail) == 25, detail)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--room', help='Restrict to one manifest room id')
    parser.add_argument('--output-dir', type=Path, default=CORRECTION / 'cpu_preflight',
                        help='Versioned correction output directory; the v1 freeze is left untouched')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    results = Results()
    registration = registration_seal_check(results)
    runner_dependency_scan(results)
    try:
        runner.verify_math_unchanged()
        results.check('two_scale_math_unchanged', None, None, True,
                      'frozen snapshot source matches the generalized runner')
    except ValueError as exc:
        results.check('two_scale_math_unchanged', None, None, False, exc)
    manifest = read(runner.MANIFEST)
    room_ids = [args.room] if args.room else [entry['room'] for entry in manifest['rooms']]
    require_rooms = set(room_ids) <= {entry['room'] for entry in manifest['rooms']}
    results.check('room_selection_valid', None, None, require_rooms, room_ids)
    cpu_state = {'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                 'torch_cuda_available': torch.cuda.is_available(),
                 'cuda_initialized': torch.cuda.is_initialized()}
    results.check('cpu_only_environment', None, None,
                  cpu_state['cuda_visible_devices'] == '-1' and not cpu_state['torch_cuda_available']
                  and not cpu_state['cuda_initialized'], cpu_state)
    for room_id in room_ids:
        try:
            directory, roles_doc, seal, protocol, scene = room_bundle(room_id)
            score_blind_walk(results, room_id, directory)
            slots = manifest_slots(results, manifest, room_id)
            check_manifest_consistency(results, room_id, slots, scene)
            check_identities(results, room_id, directory, seal, protocol, scene, roles_doc)
            check_common_reference(results, room_id, directory, seal, protocol, scene)
            check_camera_and_normalization(results, room_id, directory, seal, protocol, scene)
            check_context_masks(results, room_id, scene)
            rederived = seal.get('wide_pose_rederivation')
            if rederived:
                gates = {frame: gate['match'] for frame, gate in rederived['inlier_gates'].items()}
                results.check('wide_pose_rederivation_gates', room_id, None, all(gates.values()), gates)
            for case in runner.DIRECTIONS:
                check_direction(results, room_id, case, scene)
        except Exception as exc:  # keep the report complete even when one room aborts
            results.check(f'room_pipeline_completed:{room_id}', room_id, None, False,
                          f'{type(exc).__name__}: {exc}')
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / 'preflight_results.json'
    doc = {'preflight': 'stage5-development-first-cpu-preflight',
           'amendment': registration['amendment'],
           'registered_utc': registered_utc(results_path),
           'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                           'numpy': np.__version__, 'opencv': cv2.__version__,
                           'torch': torch.__version__, 'pycolmap': pycolmap.__version__},
           'cpu_only': cpu_state,
           'score_blind': True,
           'checks': results.rows,
           'all_passed': not results.failures}
    freeze(results_path, doc)
    snapshot = read(runner.MATH_SNAPSHOT)
    registration_script = Path('scripts/register_split_or_rescan_stage5_development_amendment_20261205.py')
    lock = {'amendment': registration['amendment'],
            'correction_version': 2,
            'generalized_runner_sha256': sha(Path(runner.__file__)),
            'released_runner_sha256': snapshot['runner_sha256'],
            'two_scale_math_source_sha256': snapshot['source_sha256'],
            'registration_script_sha256': sha(registration_script) if registration_script.is_file() else None,
            'preflight_script_sha256': sha(Path(__file__)),
            'evaluator_sha256': sha(Path('scripts/evaluate_split_or_rescan_stage5_endpoint_matrix.py')),
            'batch_script_sha256': sha(Path('scripts/run_split_or_rescan_stage5_development_batch.py')),
            'released_score_audit_sha256': sha(RELEASE_AUDIT_SCRIPT),
            'correction_document_sha256': sha(CORRECTION_DOCUMENT),
            'execution_plan_sha256': sha(EXECUTION_PLAN),
            'verified_utc': registered_utc(out_dir / 'amendment_runner_lock.json'),
            'cpu_only': cpu_state}
    freeze(out_dir / 'amendment_runner_lock.json', lock)
    print(f"Preflight: {len(results.rows)} checks, {len(results.failures)} failures")
    for row in results.rows:
        print(f"  [{row['status']}] {row['room'] or '-'}/{row['direction'] or '-'} {row['check']}")
    sys.exit(1 if results.failures else 0)


if __name__ == '__main__':
    main()
