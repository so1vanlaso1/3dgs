"""Freeze the development-first Stage 5 protocol amendment and export sealed source manifests.

CPU-only and score-blind: this script never opens a reconstruction score, model checkpoint,
per-seed outcome table or replay decision file. It reads only source qualification evidence
(fit maps, tracks, OCR ledgers, localization receipts, role/context freezes) and frozen
protocol artifacts, then seals:

  * amendment_registration.json   - dated, versioned amendment freeze (parameters, hashes)
  * development_roster.json       - frozen development roster + future confirmation admission
  * endpoint_manifest.json        - the 72-endpoint diagnostic matrix (2 rooms x 3 seeds x 12)
  * context_freeze.json           - the 25 primary context views per room (source-only rule)
  * venue_exclusions.json         - frozen confirmation venue exclusion list
  * two_scale_math_snapshot.json  - frozen source of the released two-scale intervention math
  * rooms/<room>/...              - sealed ConfirmationScene-compatible source manifests

Loader parity is proven by instantiating ConfirmationScene on CPU for both rooms (each room's
protocol.json is written once and verified identical on every later run).
"""

from argparse import ArgumentParser
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import cv2
import numpy as np
import pycolmap

import qualify_split_or_rescan_stage5_beverage as intake
import run_split_or_rescan_stage5_observation_confirmation as confirmation
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze


ROOT = Path('results/split_or_rescan')
AMEND = ROOT / 'stage5_development_first_amendment_20261205'
RELEASED_RUNNER = Path('scripts/run_split_or_rescan_stage5_two_scale.py')
# The hash recorded throughout EXPERIMENT_LOG.md for the released two-scale runner.
RELEASED_RUNNER_SHA256 = 'd740a8e4ae005404c601ad374e2805c238427a5bbc917ed07efca7930e25cc55'
MATH_FUNCTIONS = ('area_weights', 'ReducedPhoto', 'two_scale_joint')
SEEDS = (43, 71, 101)
CAP = 120064
SPLITS = 16
K_PHOTOS = 2
WARM_UPDATES = 1601
CORE_UPDATES = 1000
EXTRA_UPDATES = 100
CONTEXT_VIEWS = 25
MEAN_DB_FLOOR = -0.10
WORST_DB_FLOOR = -0.50
CHARGED_TIME_LIMIT_S = 180
MINIMUM_OCR_LEAD = 1
CROP_SIZE = [225, 72]
ORDINARY_CASES = ('AA', 'BA', 'CA', 'DA', 'EA', 'AB', 'AC', 'AD', 'AE')
FIXED_POLICIES = ('native', 'split', 'targeted', 'combined', 'wide', 'frequency', 'coverage',
                  'residual_targeted')
AMENDMENT_ID = 'stage5-amendment-01-development-first-20261205'

ROOM_SPECS = {
    'rank06_seek_undefeated': {
        'rank': 6,
        'slug': 'seek_undefeated_bookstore',
        'scene': '84148bf4bc3e4a103445e4354bb93776b0169f41bb21800f0edcce891321b8e3',
        'video_sha256': 'cd1b57328f125abf6dbaba9c7f6700abb738850feff07b54c68ad3426bb2bedc',
        'venue': "Bookstore display area: central children's-book island, full-height burgundy shelves",
        'evidence_root': ROOT / 'stage5_two_scale_fresh_intake_20261204',
        'audit_dir': 'rank06_camera_coverage_review_20261205',
        'words': ('SEEK', 'UNDEFEATED'),
    },
    'rank04_play_running': {
        'rank': 4,
        'slug': 'play_running_clothing',
        'scene': 'de4fa262eb1aad787d94344c5afb565e1381b58c5953e3945f5f099f408983e2',
        'video_sha256': 'd5a25deda61581cfdc2d85a9788f832944823d363a298c450d779aa670f881e6',
        'venue': "ERKE children's clothing display area: mannequin island and shoe table",
        'evidence_root': ROOT / 'stage5_source_first_intake_20261205',
        'audit_dir': 'rank04_fit_only_denser',
        'words': ('PLAY', 'RUNNING'),
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def math_snapshot(runner_path, expected_sha):
    """Verify the generalized runner's math against the sealed snapshot, or create it.

    Before generalization the released runner hashes to `expected_sha` and its math is
    snapshotted. After generalization the frozen snapshot must match the runner's current
    definitions byte-for-byte; the released file hash remains the provenance record.
    """
    source = runner_path.read_text(encoding='utf-8')
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    captured = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in MATH_FUNCTIONS:
            captured[node.name] = ''.join(lines[node.lineno - 1:node.end_lineno])
    require(set(captured) == set(MATH_FUNCTIONS), 'Released runner math functions not found')
    joined = ''.join(captured[name] for name in MATH_FUNCTIONS)
    digest = hashlib.sha256(joined.encode('utf-8')).hexdigest()
    snapshot_path = AMEND / 'two_scale_math_snapshot.json'
    if snapshot_path.exists():
        frozen = read(snapshot_path)
        require(frozen['source_sha256'] == digest,
                'Two-scale intervention math changed since the amendment was sealed')
        require(frozen['runner_sha256'] == expected_sha, 'Released runner provenance changed')
        return frozen
    require(sha(runner_path) == expected_sha,
            f'{runner_path} no longer matches the released hash recorded in EXPERIMENT_LOG.md')
    return {'functions': list(MATH_FUNCTIONS), 'source': joined,
            'source_sha256': digest, 'runner_sha256': expected_sha}


def context_rule(ordered_localized):
    """The registered source-only coverage rule (make_rank06_context_contact.py precedent)."""
    require(len(ordered_localized) >= CONTEXT_VIEWS, 'Not enough localized context views')
    return [ordered_localized[round(i * (len(ordered_localized) - 1) / (CONTEXT_VIEWS - 1))]
            for i in range(CONTEXT_VIEWS)]


def common_fit_reference(model, audit, fit_poses):
    """Registered wide-reference rule: minimum-ID fit frame where every fixture quad projects
    fully inside the image with positive depth and incidence > 0.12 against its front-observation
    normal. Fixture order is left-to-right by mean projected u in that frame."""
    corners = {word: np.asarray(target['fit_quad'], dtype=np.float64)
               for word, target in audit['targets'].items()}
    normals = {word: np.cross(q[1] - q[0], q[3] - q[0]) for word, q in corners.items()}
    front = {}
    for word, quad in corners.items():
        first = audit['targets'][word]['fit'][0]['frame']
        pose = fit_poses[first]
        center = -(pose[:, :3].T @ pose[:, 3])
        front[word] = float(np.sign(normals[word] @ (center - quad.mean(0))))
    camera = next(iter(model.cameras.values()))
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
            incidence = float(normals[word] @ delta / (np.linalg.norm(normals[word]) * np.linalg.norm(delta)))
            if front[word] * incidence <= 0.12:
                continue
            uv = camera.img_from_cam(cam) - 0.5
            if not (np.all(uv >= 0) and np.all(uv < [960, 540])):
                continue
            visible[word] = uv.tolist()
        if len(visible) == len(corners):
            candidates[frame] = visible
    require(candidates, 'No common fit reference frame found')
    wide_ref = min(candidates)
    means = {word: float(np.mean([point[0] for point in quad])) for word, quad in candidates[wide_ref].items()}
    order = sorted(means, key=means.get)
    return {'wide_reference': wide_ref, 'candidate_count': len(candidates),
            'candidate_frames': sorted(candidates), 'order_means_u_px': means,
            'word_order_left_to_right': order,
            'rule': ('minimum-ID registered fit frame at which every fixture quad projects fully '
                     'inside the 960x540 image with positive depth and incidence > 0.12 against '
                     'its front-observation normal; fixtures ordered left-to-right by mean '
                     'projected u in that frame')}


def loader_pose(matrix):
    """The loader stores query cam_from_world exactly as pycolmap returns it: 3x4."""
    pose = np.asarray(matrix, dtype=np.float64)
    require(pose.shape == (3, 4), f'Unexpected cam_from_world shape {pose.shape}')
    return pose.tolist()


def width_from_quad(quad):
    quad = np.asarray(quad, dtype=np.float64)
    return float(np.linalg.norm(quad[[0, 3]] - quad[[1, 2]], axis=1).mean())


def link(source, destination, expected=None):
    """Hard-link (or copy) a sealed evidence file into the manifest and verify its hash."""
    require(source.is_file(), f'Missing sealed source image {source}')
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
    digest = sha(destination)
    require(expected is None or digest == expected, f'Image hash mismatch: {destination}')
    return digest
def load_room(room_id):
    """Load the immutable qualification evidence bundle for one development room."""
    spec = ROOM_SPECS[room_id]
    ev = spec['evidence_root']
    audit_dir = ev / spec['audit_dir']
    audit = read(audit_dir / 'withheld_camera_audit.json')
    registration = read(audit_dir / 'fit_registration.json')
    model = pycolmap.Reconstruction(str(audit_dir / 'sparse' / str(audit['model'])))
    bundle = {'room_id': room_id, 'spec': spec, 'audit_dir': audit_dir, 'evidence_root': ev,
              'audit': audit, 'registration': registration, 'model': model,
              'camera': next(iter(model.cameras.values()))}
    fit_poses = {int(im.name[6:11]): im.cam_from_world().matrix()
                 for im in model.images.values() if im.has_pose}
    bundle['fit_poses'] = fit_poses
    bundle['fit_frames'] = sorted(fit_poses)
    require(bundle['fit_frames'] == sorted(audit['fit_frames']), f'{room_id}: audit/map fit frames differ')
    require(bundle['fit_frames'] == sorted(registration['fit_frames']),
            f'{room_id}: registration/map fit frames differ')
    points = [p for p in model.points3D.values() if p.error <= 2]
    require(len(points) >= 10000, f'{room_id}: fewer than 10000 fit landmarks')
    bundle['fit_tracks_le_2px'] = len(points)
    if room_id == 'rank06_seek_undefeated':
        measurements = read(audit_dir / 'qualification_measurements_20261205.json')
        require(measurements['source_video_sha256'] == spec['video_sha256'], 'rank06 video identity changed')
        bundle['roles_raw'] = {word: {role: [row['frame'] for row in rows]
                                      for role, rows in data.items()}
                               for word, data in measurements['role_data'].items()}
        bundle['role_rows'] = {(word, row['frame']): row
                               for word, data in measurements['role_data'].items()
                               for rows in data.values() for row in rows}
        bundle['context_frozen'] = read(audit_dir / 'context_contact_frames.json')
        bundle['context_hashes'] = {str(row['frame']): row['sha256'] for row in measurements['context']}
        bundle['images'] = {f: ev / 'rank06_tracked_sources' / f'frame_{f:05d}.png'
                            for f in set(bundle['context_frozen'])
                            | {f for ids in bundle['roles_raw'].values() for g in ids.values() for f in g}}
        bundle['fit_images'] = {f: audit_dir / 'fit_images' / f'frame_{f:05d}.png'
                                for f in bundle['fit_frames']}
        bundle['fit_image_hashes'] = {int(name[6:11]): digest
                                      for name, digest in registration['fit_image_sha256'].items()}
        early = read(ev / 'rank06_camera_coverage' / 'early_seek_tracks.json')['tracks']
        tracked = read(ev / 'rank06_tracked_sources' / 'screen.json')
        undefeated = read(ev / 'rank06_tracked_sources' / 'undefeated_tight.json')
        bundle['track_sources'] = {'seek_early': early, 'seek': tracked['seek'],
                                   'undefeated': undefeated, 'undefeated_screen': tracked['undefeated']}
        review = read(audit_dir / 'candidate_role_review.json')
        bundle['common_reference_candidates'] = sorted(int(f)
                                                       for f in review['common_fit_projection_candidates'])
    else:
        decision = read(ev / 'rank04_detail' / 'decision.json')
        require(decision['scene'] == spec['scene'], 'rank04 scene identity changed')
        bundle['qualification_decision'] = decision
        bundle['qualification_decision_sha256'] = sha(ev / 'rank04_detail' / 'decision.json')
        bundle['roles_raw'] = {word: {role: list(data[role]) for role in ('targeted', 'score', 'wide')}
                               for word, data in decision['fixtures'].items()}
        verification = read(audit_dir / 'role_verification.json')
        bundle['reserved_geometry'] = {word: verification['targets'][word]['reserved_geometry']
                                       for word in decision['fixtures']}
        bundle['role_and_context_hashes'] = verification['role_and_context_sha256']
        bundle['context_candidates'] = audit['localized_context']
        opening = audit_dir / 'opening_wide_review'
        bundle['opening_decision'] = read(opening / 'decision.json')
        bundle['opening_tracks'] = read(opening / 'tracks' / 'screen.json')
        bundle['opening_images'] = {f: opening / f'frame_{f:05d}.png' for f in
                                    {row['frame'] for rows in bundle['opening_tracks'].values() for row in rows}}
        bundle['queries_dir'] = audit_dir / 'query_images'
        bundle['fit_images'] = {f: audit_dir / 'fit_images' / f'frame_{f:05d}.png'
                                for f in bundle['fit_frames']}
        bundle['fit_image_hashes'] = {int(name[6:11]): digest
                                      for name, digest in registration['fit_image_sha256'].items()}
        bundle['track_sources'] = {'fit': read(audit_dir / 'fit_tracks' / 'screen.json'),
                                   'query': read(audit_dir / 'tracks' / 'screen.json')}
        bundle['camera_queries'] = read(audit_dir / 'camera_queries.json')
    return bundle


def rederive_rank04_wide_poses(bundle):
    """Re-derive the four opening-sweep wide-role poses deterministically and gate them.

    check_rank04_early_wide.py persisted only inlier counts, not the pose matrices. The same
    registered procedure (seed 42, first 30 fit cameras, ratio .75^2, P3P RANSAC max_error 3,
    >= 30 inliers) is re-run on the stored feature databases and every frame's inlier count is
    gated against the persisted decision; the four role frames are additionally gated on their
    persisted projected-quad median errors from the qualification decision.
    """
    import run_split_or_rescan_stage5_observations as replay  # noqa: F401 (cv2 seed parity only)
    cv2.setRNGSeed(42)
    pycolmap.set_random_seed(42)
    audit_dir = bundle['audit_dir']
    model, camera = bundle['model'], bundle['camera']
    fit_poses = bundle['fit_poses']
    opening = audit_dir / 'opening_wide_review'
    frames = sorted(bundle['opening_decision']['reviewed'])
    require(frames == [0, 30, 50, 77, 114, 134, 154, 176, 192, 210, 231, 249], 'Opening review frames changed')
    index = []
    with pycolmap.Database.open(str(audit_dir / 'fit.db')) as db:
        for f in sorted(fit_poses)[:30]:
            image = next(im for im in model.images.values() if int(im.name[6:11]) == f)
            keep = [i for i, pt in enumerate(image.points2D)
                    if pt.has_point3D() and model.point3D(pt.point3D_id).error <= 2]
            if len(keep) < 20:
                continue
            desc = np.ascontiguousarray(db.read_descriptors(image.image_id).data[keep], dtype=np.float32)
            points = [image.points2D[i].point3D_id for i in keep]
            index.append((desc, cv2.flann_Index(desc, dict(algorithm=1, trees=4)), points))
    poses = {}
    with pycolmap.Database.open(str(opening / 'queries.db')) as db:
        for image in db.read_all_images():
            f = int(image.name[6:11])
            xy = db.read_keypoints(image.image_id)[:, :2]
            desc = np.ascontiguousarray(db.read_descriptors(image.image_id).data, dtype=np.float32)
            candidates = []
            for _, search, ids in index:
                indices, distances = search.knnSearch(desc, 2, params={'checks': 48})
                for k in np.flatnonzero(distances[:, 0] < .75 ** 2 * distances[:, 1]):
                    candidates.append((distances[k, 0] / distances[k, 1], int(k), ids[indices[k, 0]]))
            used_pixels, used_points, pairs = set(), set(), []
            for _, k, point in sorted(candidates):
                if k not in used_pixels and point not in used_points:
                    pairs.append((k, point))
                    used_pixels.add(k)
                    used_points.add(point)
            options = pycolmap.AbsolutePoseEstimationOptions()
            options.ransac.max_error = 3
            result = pycolmap.estimate_and_refine_absolute_pose(
                np.asarray([xy[k] for k, _ in pairs], dtype=float),
                np.asarray([model.point3D(p).xyz for _, p in pairs]), camera, options)
            if result and result['num_inliers'] >= 30:
                poses[f] = (result['cam_from_world'].matrix(), int(result['num_inliers']))
    persisted = bundle['opening_decision']['localized']
    gates = {}
    for f in frames:
        require(f in poses, f'rank04 opening frame {f} failed re-localization')
        gates[str(f)] = {'rederived_inliers': poses[f][1], 'persisted_inliers': persisted[str(f)],
                         'match': poses[f][1] == persisted[str(f)]}
        require(poses[f][1] == persisted[str(f)], f'rank04 frame {f} inlier gate failed: {gates[str(f)]}')
    errors = {}
    for word, data in bundle['roles_raw'].items():
        tracked = {row['frame']: row for row in bundle['opening_tracks'][word.lower()]}
        for f in data['wide']:
            pose, inliers = poses[f]
            corners = np.asarray(bundle['audit']['targets'][word]['fit_quad'], dtype=np.float64)
            projected = camera.img_from_cam(corners @ pose[:, :3].T + pose[:, 3]) - 0.5
            error = float(np.median(np.linalg.norm(projected - np.asarray(tracked[f]['quad']), axis=1)))
            persisted_error = next(row['error'] for row in
                                   bundle['qualification_decision']['fixtures'][word]['wide_checks']
                                   if row['frame'] == f)
            require(abs(error - persisted_error) < 1e-6,
                    f'rank04 {word} wide {f} quad error gate failed: {error} vs {persisted_error}')
            errors[f'{word}/{f}'] = {'rederived_quad_median_error_px': error,
                                     'persisted_quad_median_error_px': persisted_error}
    return {'poses': {str(f): {'cam_from_world': poses[f][0].tolist(), 'inliers': poses[f][1]}
                      for f in frames},
            'inlier_gates': gates, 'quad_error_gates': errors,
            'procedure': 'check_rank04_early_wide.py re-run on stored feature databases with '
                         'seed 42; every inlier count gated against the persisted decision',
            'cpu_only': True}


def ordered_roles(bundle):
    """Fixture order from the registered common-reference rule."""
    reference = common_fit_reference(bundle['model'], bundle['audit'], bundle['fit_poses'])
    if bundle['room_id'] == 'rank06_seek_undefeated':
        require(reference['wide_reference'] == bundle['common_reference_candidates'][0]
                and reference['candidate_count'] == len(bundle['common_reference_candidates']),
                'rank06 common-reference rule disagrees with the sealed review')
    order = reference['word_order_left_to_right']
    require(sorted(order) == sorted(bundle['roles_raw']), 'Common-reference order lost a fixture')
    roles = {word: bundle['roles_raw'][word] for word in order}
    for word, data in roles.items():
        for role in ('wide', 'targeted', 'score'):
            require(len(data[role]) == K_PHOTOS and len(set(data[role])) == K_PHOTOS,
                    f'{bundle["room_id"]}/{word}/{role}: K={K_PHOTOS} role photos required')
        frames = [f for group in data.values() for f in group]
        require(len(set(frames)) == 3 * K_PHOTOS, f'{bundle["room_id"]}/{word}: role frames overlap')
    return roles, reference
def close_pass_frames(room_id, registration, source_registration=None):
    if room_id == 'rank06_seek_undefeated':
        intervals = [tuple(pair) for pair in registration['excluded_intervals_inclusive']]
    else:
        intervals = [tuple(registration['excluded_sign_traversal_inclusive']),
                     tuple(source_registration['additional_fit_exclusion_inclusive'])]
    frames = sorted({f for lo, hi in intervals for f in range(lo, hi + 1)})
    return frames, [list(pair) for pair in intervals]


def assemble_records(room_id, bundle, roles):
    """Merge the persisted tracking ledgers into the loader's per-word record dict.

    The first ledger in priority order wins a frame; later ledgers either gate (verified
    identical sources) or are logged as informational conflicts (refined crops that the loader
    never consumes for that frame).
    """
    audit = bundle['audit']
    records, provenance, conflicts = {}, {}, []
    keys = {word: word.lower() for word in roles}

    def put(word_key, frame, row, source_name, width_gate=None, on_conflict='log'):
        quad = [list(map(float, p)) for p in row['quad']]
        # Width is always re-derived from the persisted quad with the registered convention;
        # some legacy ledgers stored a slightly different width computation.
        width = width_from_quad(quad)
        if width_gate is not None:
            require(abs(width - width_gate) < 1e-9,
                    f'{room_id}/{word_key}/{frame}: derived width {width} != evidence {width_gate}')
        previous = records[word_key].get(str(frame))
        if previous is not None:
            difference = max(abs(a - b) for p, q in zip(previous['quad'], quad)
                             for a, b in zip(p, q))
            require(on_conflict != 'gate' or difference < 1e-6,
                    f'{room_id}/{word_key}/{frame}: conflicting tracked quads across gated ledgers')
            if previous['source'] != source_name:
                conflicts.append({'word': word_key, 'frame': int(frame), 'kept': previous['source'],
                                  'other': source_name, 'max_quad_difference_px': difference})
            return
        records[word_key][str(frame)] = {
            'frame': int(frame), 'quad': quad, 'width_px': width,
            'p90_px': float(row.get('p90_px', row.get('homography_p90_px'))),
            'ocr': row.get('ocr'), 'exact': row.get('exact'),
            'inliers': row.get('inliers'), 'image_sha256': row.get('image_sha256'),
            'source': source_name}
        provenance.setdefault(word_key, {})[str(frame)] = source_name

    if room_id == 'rank06_seek_undefeated':
        sources = bundle['track_sources']
        for key in ('seek', 'undefeated'):
            records[key] = {}
        for row in sources['seek_early']:
            put('seek', row['frame'], row, 'rank06_camera_coverage/early_seek_tracks.json')
        for row in sources['seek']:
            put('seek', row['frame'], row, 'rank06_tracked_sources/screen.json')
        audit_width = {(word, item['frame']): item['width_px']
                       for word, target in audit['targets'].items()
                       for item in target['fit'] + target['withheld_close'] + target['withheld_wide']}
        for row in sources['undefeated']:
            # undefeated_tight is the ledger the qualification audit consumed; its quads are
            # authoritative. The earlier wide ledger is logged, never merged over it.
            put('undefeated', row['frame'], row, 'rank06_tracked_sources/undefeated_tight.json',
                width_gate=audit_width.get(('UNDEFEATED', row['frame'])))
        for row in sources['undefeated_screen']:
            put('undefeated', row['frame'], row, 'rank06_tracked_sources/screen.json[undefeated]')
    else:
        sources = bundle['track_sources']
        for key in ('play', 'running'):
            records[key] = {}
        fit_ledger = {key: {row['frame'] for row in rows} for key, rows in sources['fit'].items()}
        for priority, name in ((sources['fit'], 'rank04_fit_only_denser/fit_tracks/screen.json'),
                               (sources['query'], 'rank04_fit_only_denser/tracks/screen.json'),
                               (bundle['opening_tracks'],
                                'rank04_fit_only_denser/opening_wide_review/tracks/screen.json')):
            for key, rows in priority.items():
                for row in rows:
                    # The fit-map and query ledgers were verified quad-identical on every audit
                    # fit observation; gate that equality, log every other overlap.
                    mode = 'gate' if row['frame'] in fit_ledger.get(key, ()) else 'log'
                    put(key, row['frame'], row, name, on_conflict=mode)
    for word in roles:
        key = keys[word]
        require(key in records, f'{room_id}: no tracking ledger for {word}')
        audit_rows = {item['frame']: item for item in audit['targets'][word]['fit']}
        for frame in {f for group in roles[word].values() for f in group}:
            require(str(frame) in records[key], f'{room_id}/{word}: role frame {frame} lacks a tracked quad')
        for frame in bundle['fit_frames']:
            if frame in audit_rows:
                row = records[key].get(str(frame))
                require(row is not None, f'{room_id}/{word}: audit fit frame {frame} lacks a record')
                require(abs(row['width_px'] - audit_rows[frame]['width_px']) < 1e-9,
                        f'{room_id}/{word}/{frame}: record width disagrees with the audit')
    return records, provenance, {'ledger_conflicts_logged': conflicts}


def assemble_queries(room_id, bundle, roles, context, wide_poses):
    audit = bundle['audit']
    role_frames = {f for data in roles.values() for group in data.values() for f in group}
    queries = {}
    for frame in sorted(role_frames | set(context)):
        if wide_poses and str(frame) in wide_poses['poses']:
            entry = wide_poses['poses'][str(frame)]
            queries[str(frame)] = {'cam_from_world': loader_pose(entry['cam_from_world']),
                                   'inliers': entry['inliers']}
        else:
            row = audit['poses'][str(frame)]
            require('pose' in row, f'{room_id}/{frame}: withheld pose missing from the audit')
            queries[str(frame)] = {'cam_from_world': loader_pose(row['pose']), 'inliers': row['inliers']}
        require(queries[str(frame)]['inliers'] >= 30, f'{room_id}/{frame}: localization inliers below 30')
    require(set(queries) == {str(f) for f in role_frames} | {str(f) for f in context},
            f'{room_id}: query set must equal roles + context exactly')
    return queries


def assemble_localization(room_id, bundle, roles, context, queries, records, wide_poses):
    audit = bundle['audit']
    keys = {word: word.lower() for word in roles}
    targets = {}
    for word in roles:
        key = keys[word]
        target = audit['targets'][word]
        role_rows = {}
        for role in ('wide', 'targeted', 'score'):
            for frame in roles[word][role]:
                if room_id == 'rank06_seek_undefeated':
                    evidence = bundle['role_rows'][(word, frame)]
                    ocr = evidence['ocr']
                    p90 = float(evidence['homography_p90_px'])
                    error = float(evidence['median_quad_error_px'])
                    inliers = int(evidence['inliers'])
                    width = float(evidence['width_px'])
                    record = records[key][str(frame)]
                    require(abs(width - record['width_px']) < 1e-9,
                            f'{room_id}/{word}/{frame}: qualification width disagrees with the ledger')
                    require(inliers == int(audit['poses'][str(frame)]['inliers']),
                            f'{room_id}/{word}/{frame}: qualification inliers disagree with the audit')
                elif role == 'wide':
                    # Wide roles were selected later in opening_wide_review; the fit-map
                    # reserved_geometry covers only the close roles.
                    candidate = next(row for row in bundle['opening_decision']['targets'][key]['candidates']
                                     if row['frame'] == frame)
                    tracked = next(row for row in bundle['opening_tracks'][key] if row['frame'] == frame)
                    ocr = tracked.get('ocr')
                    p90 = float(candidate['p90'])
                    error = float(candidate['error'])
                    inliers = int(candidate['inliers'])
                    width = float(candidate['width'])
                    require(abs(width - float(tracked['width_px'])) < 1e-9
                            and abs(p90 - float(tracked['p90_px'])) < 1e-9,
                            f'{room_id}/{word}/{frame}: wide role ledger disagreement')
                    gate = wide_poses['quad_error_gates'][f'{word}/{frame}']
                    require(abs(error - gate['rederived_quad_median_error_px']) < 1e-9
                            and inliers == int(queries[str(frame)]['inliers'])
                            and inliers == wide_poses['inlier_gates'][str(frame)]['rederived_inliers'],
                            f'{room_id}/{word}/{frame}: wide pose gate disagreement')
                    require(not candidate['near_duplicates'],
                            f'{room_id}/{word}/{frame}: persisted near duplicates on a wide role')
                    record = tracked
                else:
                    geometry = bundle['reserved_geometry'][word][str(frame)]
                    ocr = geometry['ocr']
                    p90 = float(geometry['homography_p90_px'])
                    error = float(geometry['quad_median_error_px'])
                    inliers = int(queries[str(frame)]['inliers'])
                    width = float(geometry['width_px'])
                    record = records[key][str(frame)]
                    require(abs(width - record['width_px']) < 1e-9,
                            f'{room_id}/{word}/{frame}: qualification width disagrees with the ledger')
                require(p90 <= 1.25, f'{room_id}/{word}/{frame}: homography p90 {p90} > 1.25 px')
                require(error <= 3.0, f'{room_id}/{word}/{frame}: quad median error {error} > 3 px')
                require(role == 'wide' or ocr == word,
                        f'{room_id}/{word}/{frame}: non-exact source OCR {ocr!r} on a {role} role')
                role_rows[str(frame)] = {'role': role, 'frame': int(frame), 'quad': record['quad'],
                                         'p90_px': p90, 'inliers': inliers, 'width_px': width,
                                         'ocr': ocr, 'quad_median_error_px': error}
        targets[key] = {'fit_quad_world': [list(map(float, p)) for p in target['fit_quad']],
                        'fit_support_ids': [item['frame'] for item in target['fit']],
                        'roles': role_rows, 'answer': word, 'bright': False,
                        'crop_size': list(CROP_SIZE),
                        'max_fit_width_px': float(target['max_fit_width_px'])}
    return {'queries': queries, 'targets': targets,
            'intrinsics': intrinsics_of(bundle), 'registered_fit': bundle['fit_frames']}


def intrinsics_of(bundle):
    camera = bundle['camera']
    params = [float(v) for v in camera.params]
    require(camera.model_name == 'SIMPLE_RADIAL' and len(params) == 4,
            f'{bundle["room_id"]}: unexpected fit camera {camera.model_name} {params}')
    focal, cx, cy, _ = params
    return [[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]]


def rename_model(bundle, destination):
    """Copy the verified fit map with loader-compatible {frame:05d}.png image names."""
    model = bundle['model']
    for image in model.images.values():
        image.name = f'{int(image.name[6:11]):05d}.png'
    if not (destination / 'images.bin').exists():
        destination.mkdir(parents=True, exist_ok=True)
        model.write(str(destination))
    written = sorted(p.name for p in destination.iterdir())
    require('images.bin' in written and 'points3D.bin' in written and 'cameras.bin' in written,
            f'Incomplete renamed model: {written}')
    return written


def export_room(room_id):
    spec = ROOM_SPECS[room_id]
    room_dir = AMEND / 'rooms' / room_id
    fit_source = room_dir / 'fit_source'
    matrix_dir = room_dir / 'matrix'
    bundle = load_room(room_id)
    audit = bundle['audit']
    roles, reference = ordered_roles(bundle)
    words = list(roles)
    source_registration = None
    if room_id == 'rank04_play_running':
        source_registration = read(bundle['evidence_root'] / 'rank04_detail' / 'source_registration.json')
    close, intervals = close_pass_frames(room_id, bundle['registration'], source_registration)

    if room_id == 'rank06_seek_undefeated':
        context = list(bundle['context_frozen'])
        require(context == context_rule(audit['localized_context']),
                'rank06 frozen context disagrees with the registered coverage rule')
        wide_poses = None
    else:
        wide_poses = rederive_rank04_wide_poses(bundle)
        context = context_rule(audit['localized_context'])
        require(len(set(context)) == CONTEXT_VIEWS, 'rank04 context rule did not yield 25 views')

    role_frames = {f for data in roles.values() for group in data.values() for f in group}
    # close_pass marks frames withheld from the fit map; role and context views deliberately
    # live inside those withheld traversals. Only fit must stay disjoint from all held-out sets.
    groups = {'context': set(context), 'roles': role_frames, 'fit': set(bundle['fit_frames'])}
    for name, group in groups.items():
        for other_name, other in groups.items():
            if name < other_name:
                require(not (group & other), f'{room_id}: {name} overlaps {other_name}')
    require(not (set(close) & set(bundle['fit_frames'])), f'{room_id}: close pass overlaps fit frames')

    records, provenance, record_report = assemble_records(room_id, bundle, roles)
    queries = assemble_queries(room_id, bundle, roles, context, wide_poses)
    localization = assemble_localization(room_id, bundle, roles, context, queries, records, wide_poses)

    # Registered qualification gates, re-verified on the exported manifest.
    two_scale = {}
    for word in words:
        key = word.lower()
        target = localization['targets'][key]
        targeted = [target['roles'][str(f)]['width_px'] for f in roles[word]['targeted']]
        wide = [target['roles'][str(f)]['width_px'] for f in roles[word]['wide']]
        floor = 1.1 * max(target['max_fit_width_px'], *wide)
        require(min(targeted) > floor,
                f'{room_id}/{word}: width separation failed ({min(targeted)} <= {floor})')
        fit_views = sorted(f for f in bundle['fit_frames'] if str(f) in records[key])
        require(fit_views, f'{room_id}/{word}: no fit-view tracks')
        widths = [records[key][str(f)]['width_px'] for f in fit_views]
        chosen = float(np.quantile(widths, 0.75))
        factors = {}
        for frame in roles[word]['targeted']:
            record = records[key][str(frame)]
            x, y, w, h = cv2.boundingRect(np.float32(record['quad']))
            viewport = (min(960, x + w + 18) - max(0, x - 18), min(540, y + h + 18) - max(0, y - 18))
            factor = min(chosen / record['width_px'], 1.)
            size = [max(1, round(n * factor)) for n in viewport]
            require(all(a < b for a, b in zip(size, viewport, strict=True)),
                    f'{room_id}/{word}/{frame}: expected two distinct scales')
            factors[str(frame)] = {'fit_p75_width_px': chosen, 'source_width_px': record['width_px'],
                                   'native_size': list(viewport), 'reduced_size': size,
                                   'realized_width_px': record['width_px'] * size[0] / viewport[0]}
        two_scale[word] = {'fit_views': fit_views, 'fit_widths_px': {str(f): records[key][str(f)]['width_px']
                                                                     for f in fit_views},
                           'chosen_width_px': chosen, 'photos': factors}

    fit_source.mkdir(parents=True, exist_ok=True)
    # The loader keys roles/targets by the lowercase track ids, ordered by the sealed word order.
    loader_roles = {word.lower(): {role: list(frames) for role, frames in data.items()}
                    for word, data in roles.items()}
    tracks_path = room_dir / 'source_tracks.json'
    write(tracks_path, records)
    spec_path = room_dir / 'source_spec.json'
    write(spec_path, {'scene': spec['scene'], 'room': spec['venue'], 'slug': spec['slug'],
                      'targets': {word.lower(): {'answer': word, 'crop_size': list(CROP_SIZE),
                                                 'bright': False} for word in words},
                      'note': 'Descriptive provenance. The loader consumes roles.json, source_tracks.json, '
                              'fit_source/source_split.json and fit_source/withheld_localization.json.'})
    write(fit_source / 'source_split.json', {
        'scene': spec['scene'], 'roles': loader_roles, 'fit': bundle['fit_frames'], 'context': context,
        'close_pass': close, 'source_tracks_sha256': sha(tracks_path)})
    write(fit_source / 'withheld_localization.json', localization)
    write(room_dir / 'roles.json', {
        'slug': spec['slug'], 'roles': loader_roles, 'close_frames': close,
        'wide_reference': reference['wide_reference'], 'source_tracks_sha256': sha(tracks_path),
        'word_order_rule': reference['rule'], 'amendment': AMENDMENT_ID,
        'close_pass_intervals': intervals})

    model_files = rename_model(bundle, fit_source / 'fit_only' / '0')
    original_model = bundle['audit_dir'] / 'sparse' / str(audit['model'])
    write(fit_source / 'fit_only' / 'receipt.json', {
        'source_model': original_model.as_posix(),
        'source_model_sha256': {p.name: sha(p) for p in sorted(original_model.iterdir())},
        'rename': 'frame_XXXXX.png -> XXXXX.png for loader compatibility',
        'registered_images': len(bundle['fit_frames']), 'fit_tracks_le_2px': bundle['fit_tracks_le_2px'],
        'independent_of_released_poses_and_points': True,
        'recomputed': False, 'provenance': 'existing verified fit map reused without recomputation'})

    # Link every observed frame with hash gates against the persisted qualification evidence.
    observed = sorted(set(bundle['fit_frames']) | set(context) | role_frames)
    image_hashes = {}
    for frame in observed:
        destination = fit_source / 'undistorted' / f'{frame:05d}.png'
        if frame in groups['fit']:
            source, expected = bundle['fit_images'][frame], bundle['fit_image_hashes'].get(frame)
        elif room_id == 'rank06_seek_undefeated':
            source = bundle['images'][frame]
            expected = bundle['context_hashes'].get(str(frame)) or next(
                row['sha256'] for (word, f), row in bundle['role_rows'].items() if f == frame)
        else:
            query = bundle['queries_dir'] / f'frame_{frame:05d}.png'
            if query.exists():
                source, expected = query, bundle['role_and_context_hashes'].get(str(frame))
            else:
                # Opening-sweep wide frames: no persisted file hash exists; the re-derived pose
                # inlier gates are the integrity check and the export hash is sealed below.
                source, expected = bundle['opening_images'][frame], None
        image_hashes[str(frame)] = link(source, destination, expected)
    require(len(set(image_hashes.values())) == len(observed), f'{room_id}: duplicate image content')

    # Loader parity: instantiate the production ConfirmationScene on CPU.
    matrix_dir.mkdir(parents=True, exist_ok=True)
    source = intake.Source(spec['slug'], fit_source, spec_path, tracks_path, loader_roles, set(close),
                           reference['wide_reference'])
    scene = confirmation.ConfirmationScene(source, matrix_dir)
    require(list(scene.words) == words, f'{room_id}: loader word order differs from the sealed order')

    evidence_files = {}
    if room_id == 'rank06_seek_undefeated':
        evidence_files = {
            'qualification_measurements.json': audit_dir_sha(bundle, 'qualification_measurements_20261205.json'),
            'qualification_decision.json': audit_dir_sha(bundle, 'qualification_decision_20261205.json'),
            'candidate_role_review.json': audit_dir_sha(bundle, 'candidate_role_review.json'),
            'context_contact_frames.json': audit_dir_sha(bundle, 'context_contact_frames.json'),
            'early_seek_tracks.json': sha(bundle['evidence_root'] / 'rank06_camera_coverage'
                                          / 'early_seek_tracks.json'),
            'rank06_screen.json': sha(bundle['evidence_root'] / 'rank06_tracked_sources' / 'screen.json'),
            'undefeated_tight.json': sha(bundle['evidence_root'] / 'rank06_tracked_sources'
                                         / 'undefeated_tight.json'),
            'fit_scene_normalization_20261205.json': audit_dir_sha(bundle, 'fit_scene_normalization_20261205.json'),
        }
    else:
        evidence_files = {
            'rank04_qualification_decision.json': bundle['qualification_decision_sha256'],
            'source_registration.json': sha(bundle['evidence_root'] / 'rank04_detail' / 'source_registration.json'),
            'role_verification.json': audit_dir_sha(bundle, 'role_verification.json'),
            'camera_queries.json': audit_dir_sha(bundle, 'camera_queries.json'),
            'fit_tracks.json': audit_dir_sha(bundle, 'fit_tracks/screen.json'),
            'tracks.json': audit_dir_sha(bundle, 'tracks/screen.json'),
            'opening_wide_decision.json': audit_dir_sha(bundle, 'opening_wide_review/decision.json'),
            'opening_wide_tracks.json': audit_dir_sha(bundle, 'opening_wide_review/tracks/screen.json'),
        }
    manifest_files = {p.relative_to(room_dir).as_posix(): sha(p) for p in sorted(room_dir.rglob('*'))
                      if p.is_file() and 'undistorted' not in p.parts and p.name != 'manifest_seal.json'}
    seal = {'room': room_id, 'rank': spec['rank'], 'slug': spec['slug'], 'scene': spec['scene'],
            'video_sha256': spec['video_sha256'], 'venue': spec['venue'],
            'words_sealed_order': words, 'wide_reference': reference['wide_reference'],
            'common_reference': reference, 'context': context,
            'close_pass_intervals': intervals, 'fit_frames': len(bundle['fit_frames']),
            'fit_tracks_le_2px': bundle['fit_tracks_le_2px'],
            'observed_frames': len(observed), 'image_sha256': image_hashes,
            'record_provenance': provenance, 'record_report': record_report,
            'two_scale_precheck': two_scale,
            'wide_pose_rederivation': wide_poses,
            'evidence_sha256': evidence_files,
            'manifest_files_sha256': manifest_files,
            'loader_parity': {'confirmation_protocol_sha256': sha(matrix_dir / 'protocol.json'),
                              'words': list(scene.words), 'roles': scene.roles,
                              'context': len(scene.context), 'fit': len(scene.frames)},
            'cpu_only': True, 'reconstruction_scores_opened': False}
    freeze(room_dir / 'manifest_seal.json', seal)
    return bundle, roles, reference, context, seal


def audit_dir_sha(bundle, relative):
    return sha(bundle['audit_dir'] / relative)
def photo_frames_for(case, roles, words):
    """The registered photo-slot mapping: joint.branch takes words[0] unless case[1] == 'A'.

    Actions A and B consume no supplemental photographs (B receipts record photo_frames=[]);
    C/D use the targeted pair and E the wide pair of the acted fixture.
    """
    index = 0 if case[1] == 'A' else 1
    action = case[index]
    if action in 'AB':
        return [], None, index
    word = words[index]
    return list(roles[word]['wide' if action == 'E' else 'targeted']), word, index


def build_endpoint_manifest(seals):
    rooms, slots = [], []
    for room_id, (_, roles, reference, context, seal) in seals.items():
        words = seal['words_sealed_order']
        rooms.append({'room': room_id, 'rank': seal['rank'], 'slug': seal['slug'], 'scene': seal['scene'],
                      'video_sha256': seal['video_sha256'], 'words_sealed_order': words,
                      'wide_reference': seal['wide_reference'],
                      'roles': {word: roles[word] for word in words},
                      'manifest_seal': f'reoms/{room_id}/manifest_seal.json',
                      'manifest_seal_sha256': sha(AMEND / 'rooms' / room_id / 'manifest_seal.json')})
        for seed in SEEDS:
            base = f'reoms/{room_id}'
            for case in ORDINARY_CASES:
                photos, word, index = photo_frames_for(case, roles, words)
                action = case[index]
                slots.append({
                    'id': f'{room_id}/seed{seed}/ordinary/{case}', 'room': room_id, 'seed': seed,
                    'family': 'ordinary', 'case': case, 'action': action,
                    'loss': 'standard_single_scale_photo', 'fixture': word, 'fixture_index': index,
                    'photo_frames': photos, 'split_dose': SPLITS if action in 'BD' else 0,
                    'directory': f'{base}/matrix/seed{seed}/{case}',
                    'warm_state': f'{base}/matrix/seed{seed}/warm.pt',
                    'schedule': f'{base}/matrix/seed{seed}/schedule.json',
                    'allocation': f'{base}/matrix/seed{seed}/allocation.json',
                    'installation_recipe': 'standard_split', 'reuse': 'train',
                    'runner': 'scripts/run_split_or_rescan_stage5_development_batch.py (phase matrix)',
                    'dedup_key': f'{room_id}|{seed}|{case}|standard_single_scale_photo|standard_split|{photos}'})
            for case in ('DA', 'AD'):
                index = case.index('D')
                word = words[index]
                photos = list(roles[word]['targeted'])
                slots.append({
                    'id': f'{room_id}/seed{seed}/two_scale/{case}', 'room': room_id, 'seed': seed,
                    'family': 'two_scale_plane', 'case': case, 'action': 'D',
                    'loss': 'two_scale_50_50_photo', 'fixture': word, 'fixture_index': index,
                    'photo_frames': photos, 'split_dose': SPLITS,
                    'directory': f'{base}/two_scale/seed{seed}/{case}',
                    'scene_directory': f'{base}/two_scale',
                    'width_selection': f'{base}/two_scale/width_selection_{case}.json',
                    'warm_state': f'{base}/matrix/seed{seed}/warm.pt',
                    'schedule': f'{base}/matrix/seed{seed}/schedule.json',
                    'allocation': f'{base}/matrix/seed{seed}/allocation.json',
                    'installation_recipe': 'plane_local',
                    'matched_control': f'{base}/plane_RESIDUAL/seed{seed}/{case}',
                    'reuse': 'train',
                    'runner': 'scripts/run_split_or_rescan_stage5_two_scale.py',
                    'dedup_key': f'{room_id}|{seed}|{case}|two_scale_50_50_photo|plane_local|{photos}'})
            slots.append({
                'id': f'{room_id}/seed{seed}/plane_control/RESIDUAL', 'room': room_id, 'seed': seed,
                'family': 'single_scale_plane_control', 'case': 'RESIDUAL_SELECTED',
                'action': 'D', 'loss': 'standard_single_scale_photo',
                'fixture': 'residual_selected', 'fixture_index': None,
                'resolves_to': 'DA or AD from the sealed residual_plane_choices candidate at batch time',
                'photo_frames': 'targeted frames of the residual-selected fixture, sealed at choice time',
                'split_dose': SPLITS,
                'directory': f'{base}/plane_RESIDUAL/seed{seed}/CASE',
                'warm_state': f'{base}/matrix/seed{seed}/warm.pt',
                'schedule': f'{base}/matrix/seed{seed}/schedule.json',
                'allocation': f'{base}/matrix/seed{seed}/allocation.json',
                'installation_recipe': 'plane_local',
                'matched_by': 'the two-scale endpoint of the same case; the two-scale runner verifies '
                              'identical fixtures, photographs, parent/donor installation and schedules',
                'reuse': 'train',
                'runner': 'scripts/run_split_or_rescan_stage5_development_batch.py (phase plane)',
                'dedup_key': f'{room_id}|{seed}|RESIDUAL|standard_single_scale_photo|plane_local|residual'})
    require(len(slots) == 2 * len(SEEDS) * 12 == 72, 'Endpoint matrix must hold 72 slots')
    return {
        'amendment': AMENDMENT_ID, 'rooms': rooms, 'seeds': list(SEEDS),
        'endpoint_slots': slots,
        'endpoint_count_before_reuse': len(slots),
        'deduplication': {
            'rule': 'An endpoint slot may reuse an already-trained endpoint only when its dedup_key '
                    'matches exactly (room, seed, case, loss recipe, installation recipe and photo '
                    'frames) and the existing endpoint passes receipt/hash verification. Equivalent '
                    'intervention under a different loss or installation is a distinct endpoint.',
            'applied_at_registration': [],
            'note': 'The single-scale plane control on the residual-selected fixture is distinct '
                    'from the ordinary same-case endpoint (standard_split vs plane_local '
                    'installation), so no reuse applies in this batch; all 72 slots are trained.'},
        'comparators': {
            'registered_fixed_policies': list(FIXED_POLICIES),
            'same_recipe_fixed_two_scale': {
                'name': 'fixed_two_scale',
                'definition': 'The two-scale plane Combined applied to the fixture selected by the '
                              'ordinary registered Combined width rule. The fixture choice uses only '
                              'sealed fit-only width features; it is scored from the registered '
                              'two-scale endpoint on that fixture with no online selection.',
                'charged_online_seconds': 'width selection of the scored two-scale endpoint plus '
                                          'allocation seconds (D action) plus comparator decision '
                                          'seconds (zero: the rule is registered, not re-decided)'},
            'candidate_policies': {
                'plane_candidate_single_scale': 'single-scale plane Combined on the residual-selected '
                                                'fixture (plane_control slot) plus online selection work',
                'plane_candidate_two_scale': 'two-scale plane Combined on the residual-selected fixture '
                                             '(two_scale slot) plus online selection work'},
            'baseline_split': {
                'single_scale_baseline': 'the strongest of the eight registered fixed policies',
                'package_baseline': 'the strongest of the eight fixed policies and fixed_two_scale',
                'rule': 'A win shared by the fixed two-scale policy supports the intervention '
                        'package; incremental selection value requires a distinct successful choice '
                        'and is reported separately as the candidate lead over fixed_two_scale.'}},
        'oracle_rules': {
            'ordinary_oracle': 'maximum raw_exact over the nine ordinary endpoints that pass every '
                               'selected guard and the 180 s charged-time limit',
            'two_scale_oracle': 'maximum raw_exact over the two two-scale endpoints under the same '
                                'eligibility',
            'full_oracle': 'maximum raw_exact over all twelve endpoints under the same eligibility',
            'missing_endpoint_policy': 'If any registered endpoint is missing, unscored or fails hash '
                                       'verification, every oracle comparison that includes its family '
                                       'is reported as "undetermined"; the action space is never '
                                       'silently reduced to the available subset.',
            'guard_failure_policy': 'Endpoints failing context, split or time guards remain registered '
                                    'but are ineligible oracle winners. If every endpoint of a family '
                                    'is ineligible, that family has "no feasible lead", which is '
                                    'reported distinctly from "undetermined".'},
        'design_discrimination': {
            'insufficient_oracle_headroom': 'the relevant family oracle does not exceed the '
                                            'package baseline (eight fixed policies plus '
                                            'fixed_two_scale) with all endpoints eligible',
            'incorrect_fixture_selection': 'the residual-selected two-scale endpoint is below an '
                                           'eligible two-scale endpoint on the other fixture, or '
                                           'fixed_two_scale outscores plane_candidate_two_scale '
                                           '(selection value is reported separately and requires a '
                                           'distinct successful choice)',
            'ineffective_intervention_family': 'max(two-scale endpoints, plane control) <= max '
                                               '(ordinary non-plane endpoints) with eligibility',
            'two_scale_loss_effect': 'plane_candidate_two_scale minus plane_candidate_single_scale on '
                                     'the matched fixture isolates the loss; fixed_two_scale versus '
                                     'the strongest single-scale fixed comparator isolates the loss '
                                     'under a fixed choice',
            'context_or_compute_failure': 'per-endpoint guard_pass, mean/worst context dB and charged '
                                          'seconds; failures report the failing component'},
        'development_readiness_gate': {
            'requires': [
                'all 72 endpoint slots present, hash-verified and scored for both rooms '
                '(otherwise the affected comparisons are undetermined and the gate is not passed)',
                'matched single-scale versus two-scale comparisons verified to use identical fixtures, '
                'photographs, parent/donor installation and schedules',
                'at least one room where the two-scale intervention package shows a feasible lead: '
                'the guarded_exact of the leading package policy (the better-guarded of '
                'plane_candidate_two_scale and fixed_two_scale) is at least one read above the '
                'strongest of the eight registered single-scale fixed policies and at least Native, '
                'with all selected seeds passing the context, split and charged-time guards',
                'summed package lead across both rooms (leading package policy guarded minus '
                'strongest single-scale fixed) is nonnegative',
                'incremental selection value (candidate lead over fixed_two_scale) is reported '
                'separately and is not required for the gate; a shared win supports the package'],
            'on_pass': 'authorize the deferred third-room confirmation search under the frozen '
                       'admission rules',
            'on_fail': 'Stage 5 remains open with a development-only conclusion; no confirmation '
                       'search; any continuation requires a new dated amendment'},
        'frozen_parameters': frozen_parameters(),
    }


def frozen_parameters():
    return {
        'K_photos_per_targeted_fixture': K_PHOTOS,
        'views_per_role': K_PHOTOS,
        'seeds': list(SEEDS),
        'paired_warm_states': 'rooms/<room>/matrix/seed<S>/warm.pt per room; every endpoint restores '
                              'the same paired warm state (rng seed+500 for replay)',
        'split_dose': SPLITS,
        'gaussian_cap': CAP,
        'warm_updates': WARM_UPDATES,
        'core_updates': CORE_UPDATES,
        'extra_updates': EXTRA_UPDATES,
        'original_view_updates_and_photo_schedule': 'unchanged sealed per-seed schedule.json; '
                                                    'extra_targeted photo slots replace extra_original '
                                                    'only for C/D/E actions',
        'two_scale_loss': '0.5 * (0.8 masked L1 + 0.2 masked SSIM) + 0.5 * masked L1 after area '
                          'downsampling to the fit-derived 75th-percentile width; original-view loss, '
                          'weights and schedule unchanged from the released runner',
        'mean_context_psnr_floor_db': MEAN_DB_FLOOR,
        'worst_view_context_psnr_floor_db': WORST_DB_FLOOR,
        'charged_time_limit_seconds': CHARGED_TIME_LIMIT_S,
        'minimum_ocr_lead': MINIMUM_OCR_LEAD,
        'reads_per_policy': 12,
        'context_views': CONTEXT_VIEWS,
        'score_views_per_fixture': K_PHOTOS,
        'crop_size': list(CROP_SIZE),
        'ocr_bright': False,
        'thresholds_unchanged_from': 'stage5_recovery_step3_residual_plane_two_rooms_20261204/'
                                     'preregistration.json and the ConfirmationScene protocol gates',
    }


def build_context_freeze(seals):
    doc = {'amendment': AMENDMENT_ID,
           'rule': ('ordered localized context candidates; keep indices '
                    'round(i * (n - 1) / 24) for i in 0..24 (even-interval coverage over the '
                    'route-ordered localized views)'),
           'rule_precedent': 'results/split_or_rescan/stage5_two_scale_fresh_intake_20261204/'
                             'make_rank06_context_contact.py line 12',
           'source_only': True, 'cpu_only': True, 'rooms': {}}
    for room_id, (_, _, reference, context, seal) in seals.items():
        doc['rooms'][room_id] = {
            'frozen_context': list(context), 'wide_reference': reference['wide_reference'],
            'loader_parity_protocol_sha256': seal['loader_parity']['confirmation_protocol_sha256'],
            'manifest_seal_sha256': sha(AMEND / 'rooms' / room_id / 'manifest_seal.json')}
    r6_dir = ROOT / 'stage5_two_scale_fresh_intake_20261204' / 'rank06_camera_coverage_review_20261205'
    sealed_r6 = json.loads((r6_dir / 'context_contact_frames.json').read_text(encoding='utf-8-sig'))
    r6_audit = read(r6_dir / 'withheld_camera_audit.json')
    r6_rule = context_rule(r6_audit['localized_context'])
    require(r6_rule == sealed_r6 == doc['rooms']['rank06_seek_undefeated']['frozen_context'],
            'rank06 context freeze disagrees with the sealed qualification and the registered rule')
    doc['rooms']['rank06_seek_undefeated'].update({
        'ordered_localized_candidates': r6_audit['localized_context'],
        'reproduces_sealed_freeze': True,
        'evidence_sha256': {'withheld_camera_audit.json': sha(r6_dir / 'withheld_camera_audit.json'),
                            'context_contact_frames.json': sha(r6_dir / 'context_contact_frames.json')}})
    r4_dir = ROOT / 'stage5_source_first_intake_20261205' / 'rank04_fit_only_denser'
    r4_audit = read(r4_dir / 'withheld_camera_audit.json')
    r4_candidates = r4_audit['localized_context']
    r4_frozen = doc['rooms']['rank04_play_running']['frozen_context']
    require(context_rule(r4_candidates) == r4_frozen, 'rank04 context rule mismatch')
    require(sorted(r4_candidates) == r4_candidates and len(r4_candidates) == 30,
            'rank04 localized context candidates are not the ordered 30-view reservation')
    doc['rooms']['rank04_play_running'].update({
        'ordered_localized_candidates': r4_candidates,
        'dropped': sorted(set(r4_candidates) - set(r4_frozen)),
        'evidence_sha256': {'withheld_camera_audit.json': sha(r4_dir / 'withheld_camera_audit.json'),
                            'role_verification.json': sha(r4_dir / 'role_verification.json')}})
    return doc
SCENE_PATTERN = re.compile(r'^[0-9a-f]{64}$')

ADMISSION_RULES = {
    'starts_only_after': 'the development readiness gate passes (endpoint_manifest.json)',
    'candidate_ordering': ('A new pre-registered queue built with the sealed source-first intake '
                           'selection procedure (two bounded unseen catalogue IDs per category in '
                           'catalogue order, interleaved in listed category order), excluding every '
                           'scene in venue_exclusions.json and every previously dispositioned '
                           'candidate. The queue is hash-sealed with a UTC timestamp before any '
                           'screening. Candidates are screened in registered rank order.'),
    'source_only_admission_requirements': [
        'Two physically distinct static fixtures per room.',
        'Per fixture: at least four exact native English OCR reads across distinct views, assigned '
        'as two targeted and two scoring views.',
        'The word region is identifiable by stable landmarks outside the fixture\'s complete close '
        'pass.',
        'A fit-only map built with the close passes withheld: one registered component and at '
        'least 10,000 tracks at <= 2 px reprojection error.',
        'Every held-out role and context view localized with >= 30 inliers; per-frame homography '
        'p90 <= 1.25 px; projected-quad median error <= 3 px.',
        'Width separation: minimum targeted width > 1.1 x max(maximum fit width, maximum wide '
        'width) per fixture.',
        'View separation: every role pair and role/fit pair satisfies angle > 2 degrees or relative '
        'baseline > 4% or perceptual-hash distance > 4.',
        'Exactly 25 primary context views frozen from source only by the registered even-interval '
        'coverage rule; disjoint from fit, roles and close passes; unique image content hashes '
        'across all observed frames.',
        'A common fit reference frame exists (both fixture quads project fully inside the image '
        'with positive depth and incidence > 0.12); fixtures ordered left-to-right in that frame.',
        'Venue independence: a distinct physical interior from both development rooms and every '
        'previously scored room (interior criterion; addresses are unknown).',
        'All dispositions, roles and evidence hashes sealed before any reconstruction score opens.',
    ],
    'venue_exclusions': ('venue_exclusions.json: every scene hash sealed in a protocol, registered '
                         'queue or development manifest under results/split_or_rescan, plus the two '
                         'development rooms; any room filmed at the same physical venue as an '
                         'excluded room is excluded even under a different scene id.'),
    'attempt_limit': 12,
    'attempt_limit_note': ('One pre-registered batch of at most 12 candidates per confirmation '
                           'search phase. Continuation beyond the limit requires a new dated '
                           'amendment; it is never automatic.'),
    'first_qualified_room_rule': ('The first candidate in the frozen order that passes every '
                                  'admission requirement becomes the confirmation room. Screening '
                                  'stops immediately; its roles are sealed; it may not be replaced '
                                  'after qualification or after any reconstruction score is opened. '
                                  'Failed candidates are dispositioned with their first unmet '
                                  'criterion and are never retried.'),
    'no_replacement_after_observation': True,
}


def collect_scenes(node, found):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == 'scene' and isinstance(value, str) and SCENE_PATTERN.match(value):
                found.add(value)
            else:
                collect_scenes(value, found)
    elif isinstance(node, list):
        for value in node:
            collect_scenes(value, found)


def build_exclusions():
    sources = {}

    def add(scene, origin):
        sources.setdefault(scene, set()).add(origin)

    for room_id, spec in ROOM_SPECS.items():
        add(spec['scene'], f'development room {room_id}')
    for path in sorted(ROOT.rglob('protocol.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
        except (ValueError, UnicodeDecodeError, OSError):
            continue
        found = set()
        collect_scenes(data, found)
        for scene in found:
            add(scene, path.as_posix())
    registrations = [
        ROOT / 'stage5_recovery_step3_residual_plane_two_rooms_20261204/preregistration.json',
        ROOT / 'stage5_source_first_intake_20261205/registration.json',
        ROOT / 'stage5_source_continuation_20261205/registration.json',
        ROOT / 'stage5_source_continuation_batch_20261205/registration.json',
        ROOT / 'stage5_source_continuation_batch2_20261205/registration.json',
        ROOT / 'stage5_two_scale_fresh_intake_20261204/source_screen_registration.json',
        ROOT / 'stage5_two_scale_overlap_intake_20261205/source_screen_registration.json',
        ROOT / 'stage5_two_scale_diverse_intake_20261205/source_screen_registration.json',
    ]
    for path in registrations:
        if not path.is_file():
            continue
        found = set()
        collect_scenes(json.loads(path.read_text(encoding='utf-8-sig')), found)
        for scene in found:
            add(scene, path.as_posix())
    return {'amendment': AMENDMENT_ID,
            'rule': ('Every 64-hex scene hash sealed in any protocol.json, registered intake queue '
                     'or development manifest under results/split_or_rescan, plus the two '
                     'development rooms. Previously dispositioned candidates are never retried.'),
            'scene_count': len(sources),
            'scenes': sorted(sources),
            'sources': {scene: sorted(origins) for scene, origins in sorted(sources.items())},
            'cpu_only': True, 'reconstruction_scores_opened': False}


def registered_utc(path):
    """Stable across re-runs: reuse the frozen timestamp when the record already exists."""
    if path.exists():
        return read(path)['registered_utc']
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def build_roster(seals):
    rooms = []
    for room_id, (_, roles, reference, context, seal) in seals.items():
        rooms.append({
            'room': room_id, 'rank': seal['rank'], 'slug': seal['slug'], 'scene': seal['scene'],
            'video_sha256': seal['video_sha256'], 'venue': seal['venue'],
            'words_sealed_order': seal['words_sealed_order'],
            'wide_reference': seal['wide_reference'],
            'roles': {word: roles[word] for word in seal['words_sealed_order']},
            'context_frozen': list(context),
            'manifest_seal_sha256': sha(AMEND / 'rooms' / room_id / 'manifest_seal.json'),
            'locked': True, 'replacement_after_observation': False})
    return {'amendment': AMENDMENT_ID,
            'registered_utc': registered_utc(AMEND / 'development_roster.json'),
            'development_rooms': rooms,
            'denominator_rule': ('Both development rooms remain in the denominator regardless of '
                                 'outcome; neither room may be replaced after observing results.'),
            'third_room_search': {'status': 'deferred', 'search_started': False,
                                  'unlocked_by': 'development_readiness_gate '
                                                 '(endpoint_manifest.json)'},
            'confirmation_admission': ADMISSION_RULES,
            'frozen_parameters': frozen_parameters(),
            'cpu_only': True, 'reconstruction_scores_opened': False}


def build_registration(math_doc, seals):
    prereg = ROOT / 'stage5_recovery_step3_residual_plane_two_rooms_20261204/preregistration.json'
    source_first = ROOT / 'stage5_source_first_intake_20261205/registration.json'
    sealed = {'development_roster.json': sha(AMEND / 'development_roster.json'),
              'endpoint_manifest.json': sha(AMEND / 'endpoint_manifest.json'),
              'context_freeze.json': sha(AMEND / 'context_freeze.json'),
              'venue_exclusions.json': sha(AMEND / 'venue_exclusions.json'),
              'two_scale_math_snapshot.json': sha(AMEND / 'two_scale_math_snapshot.json')}
    for room_id in seals:
        sealed[f'rooms/{room_id}/manifest_seal.json'] = sha(AMEND / 'rooms' / room_id / 'manifest_seal.json')
    return {
        'amendment': AMENDMENT_ID, 'version': 1,
        'registered_utc': registered_utc(AMEND / 'amendment_registration.json'),
        'title': 'Development-first execution order for the Stage 5 two-scale diagnostic matrix',
        'document': 'docs/STAGE5_PROTOCOL_AMENDMENT_20261205.md',
        'supersedes': {'execution_sequence': ('the three-room roster-sealed-before-scoring sequence '
                                              'of the residual-plane preregistration and the '
                                              'source-first role_precedence note'),
                       'references_sha256': {prereg.as_posix(): sha(prereg),
                                             source_first.as_posix(): sha(source_first)}},
        'execution_order': [
            '1. Freeze this amendment, the development roster and the future confirmation admission '
            'rules before opening any development reconstruction score.',
            '2. Run the CPU-only score-blind preflight for both rooms and both fixture directions.',
            '3. Execute the frozen 72-endpoint diagnostic matrix as the future GPU batch '
            '(commands sealed in GPU_EXECUTION_COMMANDS_20261205.md).',
            '4. Evaluate the endpoint matrix with the undetermined-on-missing rule and decide the '
            'development readiness gate.',
            '5. Only if the readiness gate passes, start the deferred third-room confirmation '
            'search under the frozen admission rules.',
        ],
        'development_rooms_locked': sorted(seals),
        'neither_development_room_may_be_replaced_after_observing_results': True,
        'third_room_search': 'deferred until the development readiness gate passes',
        'frozen_parameters': frozen_parameters(),
        'all_numerical_acceptance_thresholds_preserved': True,
        'two_scale_math': {'functions': list(MATH_FUNCTIONS),
                           'source_sha256': math_doc['source_sha256'],
                           'released_runner_sha256': math_doc['runner_sha256'],
                           'note': ('the generalized runner must reproduce these three definitions '
                                    'byte-identically; the preflight enforces this')},
        'sealed_artifacts_sha256': sealed,
        'sealing_code': ('this script is versioned in git; its sealed hash is recorded at '
                         'verification time in the preflight runner lock, not here, so that '
                         're-running the freeze after non-content repairs stays possible'),
        'authorization_boundary': {
            'launched_by_this_registration': 'none',
            'prohibited_until_reviewed': ['Gaussian training', 'warm-up training',
                                          'the GPU experiment batch', 'new dataset search',
                                          'loss redesign', 'predictor retraining',
                                          'numerical acceptance gate modification',
                                          'opening fresh reconstruction scores']},
        'cpu_only': True, 'reconstruction_scores_opened': False}


def main():
    ArgumentParser(description=__doc__).parse_args()
    cv2.setNumThreads(2)
    AMEND.mkdir(parents=True, exist_ok=True)
    math_doc = math_snapshot(RELEASED_RUNNER, RELEASED_RUNNER_SHA256)
    freeze(AMEND / 'two_scale_math_snapshot.json', math_doc)
    seals = {room_id: export_room(room_id) for room_id in ROOM_SPECS}
    freeze(AMEND / 'context_freeze.json', build_context_freeze(seals))
    freeze(AMEND / 'venue_exclusions.json', build_exclusions())
    freeze(AMEND / 'endpoint_manifest.json', build_endpoint_manifest(seals))
    freeze(AMEND / 'development_roster.json', build_roster(seals))
    freeze(AMEND / 'amendment_registration.json', build_registration(math_doc, seals))
    print('Amendment sealed:', AMEND.as_posix())
    for room_id in ROOM_SPECS:
        _, _, reference, context, seal = seals[room_id]
        print(f"  {room_id}: words {seal['words_sealed_order']} wide_ref {reference['wide_reference']} "
              f"context {len(context)} fit {seal['fit_frames']} tracks {seal['fit_tracks_le_2px']}")
    print('  endpoint slots:', 2 * len(SEEDS) * 12)


if __name__ == '__main__':
    main()