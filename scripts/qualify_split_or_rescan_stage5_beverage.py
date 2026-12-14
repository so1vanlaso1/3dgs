"""Build independent fit-only maps for the Stage 5 room candidates."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pycolmap

from register_split_or_rescan_stage2 import read, sha, write
from score_split_or_rescan_stage2 import centered_crop
from screen_split_or_rescan_stage5_panel import Archive, rect, transcript, triangulate_fit


ROOT = Path('results/split_or_rescan')
PRIOR = ROOT / 'stage5_timed_panel_v2_20261202/rank13'
OUT = ROOT / 'stage5_observation_confirmation_20261203/beverage_aisle'
ROLES = {
    'ranch': {'wide': [227, 228], 'targeted': [262, 264], 'score': [231, 260]},
    'love': {'wide': [53, 54], 'targeted': [43, 44], 'score': [45, 46]},
}
# These intervals contain the close approaches, including unused neighbors.
CLOSE = set(range(35, 55)) | set(range(260, 275))


@dataclass(frozen=True)
class Source:
    slug: str
    out: Path
    spec: Path
    tracks: Path
    roles: dict
    close: set
    wide_reference: int


BEVERAGE = Source('beverage_aisle', OUT, PRIOR / 'wall_poster_targets.json', PRIOR / 'source_tracks.json',
                  ROLES, CLOSE, 75)
MUSEUM_ROOT = OUT.parent / 'dinosaur_display'
MUSEUM = Source('dinosaur_display', MUSEUM_ROOT, MUSEUM_ROOT / 'source_targets.json', MUSEUM_ROOT / 'source_tracks.json',
                {'were': {'wide': [47, 64], 'targeted': [59, 60], 'score': [63, 157]},
                 'maniraptors': {'wide': [13, 188], 'targeted': [180, 184], 'score': [186, 289]}},
                set(range(50, 64)) | set(range(12, 20)) | set(range(179, 188)) | set(range(289, 302)), 286)
SOURCES = {source.slug: source for source in (BEVERAGE, MUSEUM)}


def museum_source():
    prior = PRIOR.with_name('rank47')
    original = read(prior / 'candidate_targets.json')
    alternate = read(prior / 'alternate_crops.json')
    original_tracks = read(prior / 'source_tracks.json')
    transcripts = read(prior / 'alternate_source_crops.json')
    targets, tracks = {}, {}
    for name, key in [('were', 'were'), ('maniraptors', 'maniraptors_looser')]:
        crop = alternate[key]
        base = original['targets'][crop['target']]
        targets[name] = {**base, **crop}
        rows = {}
        ocr = {row['frame']: row['text'] for row in transcripts[key]['frames']}
        for frame, old in original_tracks[crop['target']].items():
            h = cv2.getPerspectiveTransform(np.float32(base['quad']), np.float32(old['quad']))
            quad = cv2.perspectiveTransform(np.float32(crop['quad'])[None], h)[0]
            if name == 'maniraptors':
                # One source-tested inset for every projection and eventual scoring crop.
                corners = ((.025, .04), (.975, .04), (.975, .97), (.025, .97))
                quad = np.float32([(1-u)*(1-v)*quad[0] + u*(1-v)*quad[1] + u*v*quad[2] + (1-u)*v*quad[3]
                                   for u, v in corners])
            if (quad < 3).any() or (quad >= np.asarray([957, 537])).any():
                continue
            rows[frame] = {**old, 'quad': quad.tolist(), 'ocr': ocr.get(int(frame), ''),
                           'width_px': float(np.linalg.norm(quad[[1, 2]] - quad[[0, 3]], axis=1).mean())}
        tracks[name] = rows
    MUSEUM.out.mkdir(parents=True, exist_ok=True)
    write(MUSEUM.spec, {'scene': original['scene'], 'targets': targets})
    write(MUSEUM.tracks, tracks)


def build_fit(candidate):
    cv2.setNumThreads(2)
    start = perf_counter()
    out = candidate.out
    spec = read(candidate.spec)
    archive = Archive(spec['scene'])
    source = read(candidate.tracks)
    role_ids = {frame for roles in candidate.roles.values() for frames in roles.values() for frame in frames}
    candidates = sorted(set(archive.frame_ids) - role_ids - candidate.close)
    # Keep target-visible fit neighborhoods intact and spread the context holdouts through the aisle.
    context_pool = [frame for frame in candidates if all(str(frame) not in rows for rows in source.values())]
    context = [context_pool[i] for i in np.linspace(0, len(context_pool) - 1, 25).round().astype(int)]
    fit = sorted(set(candidates) - set(context))
    assert len(role_ids) == 12 and len(set(context)) == 25
    assert len(set(fit) | set(context) | role_ids) == len(fit) + 37
    out.mkdir(parents=True, exist_ok=True)
    undistorted = out / 'undistorted'
    undistorted.mkdir(exist_ok=True)
    for frame in sorted(set(fit) | set(context) | role_ids):
        path = undistorted / f'{frame:05d}.png'
        if not path.exists():
            cv2.imwrite(str(path), cv2.cvtColor(archive.rgb(frame), cv2.COLOR_RGB2BGR))
    write(out / 'source_split.json', {'scene': spec['scene'], 'roles': candidate.roles, 'fit': fit, 'context': context,
                                   'close_pass': sorted(candidate.close), 'source_tracks_sha256': sha(candidate.tracks)})
    fit_root = out / 'fit_only'
    fit_root.mkdir(exist_ok=False)
    database = fit_root / 'features.db'
    names = [f'{f:05d}.png' for f in fit]
    reader = pycolmap.ImageReaderOptions(camera_model='PINHOLE', camera_params=','.join(
        str(v) for v in (archive.new_k_raw[0, 0], archive.new_k_raw[1, 1],
                         archive.new_k_raw[0, 2], archive.new_k_raw[1, 2])))
    extraction = pycolmap.FeatureExtractionOptions(num_threads=5)
    if candidate is MUSEUM:
        extraction.sift.max_num_features = 4096
    pycolmap.extract_features(database, undistorted, names, pycolmap.CameraMode.SINGLE, reader, extraction,
                             pycolmap.Device.cpu)
    with pycolmap.Database.open(database) as db:
        assert {image.name for image in db.read_all_images()} == set(names)
    pycolmap.match_sequential(database, pycolmap.FeatureMatchingOptions(num_threads=5),
                             pycolmap.SequentialPairingOptions(overlap=7), device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions(num_threads=5, random_seed=43, multiple_models=False,
                                                ba_refine_focal_length=False, ba_refine_extra_params=False)
    models = pycolmap.incremental_mapping(database, undistorted, fit_root, options)
    receipt = {'input_images': names, 'independent_of_released_poses_and_points': True,
               'elapsed_seconds': perf_counter() - start, 'models': []}
    for index, model in models.items():
        registered = sorted(image.name for image in model.images.values() if image.has_pose)
        assert set(registered) <= set(names)
        receipt['models'].append({'index': index, 'registered_images': registered,
                                  'tracks_le_2px': sum(p.error <= 2 for p in model.points3D.values())})
    write(fit_root / 'receipt.json', receipt)


def localize(candidate):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(43)
    out = candidate.out
    split = read(out / 'source_split.json')
    spec = read(candidate.spec)
    tracks_path = candidate.tracks
    assert sha(tracks_path) == split['source_tracks_sha256']
    assert candidate.roles == split['roles']
    tracks = read(tracks_path)
    root = out / 'fit_only'
    model = pycolmap.Reconstruction(root / '0')
    camera = next(iter(model.cameras.values()))
    frames = {int(Path(im.name).stem): im for im in model.images.values() if im.has_pose}
    role_frames = {f: (target, role) for target, roles in candidate.roles.items() for role, ids in roles.items() for f in ids}
    queries = sorted(set(split['context']) | set(role_frames))
    poses = {f: im.cam_from_world().matrix() for f, im in frames.items()}
    assert set(frames) <= set(split['fit']) and not set(frames) & set(queries)
    assert sum(p.error <= 2 and all(el.image_id in model.images for el in p.track.elements)
               for p in model.points3D.values()) >= 10000
    digest = sha256(','.join(map(str, queries)).encode()).hexdigest()[:12]
    query_path = root / f'query_features_{digest}.db'
    undistorted = out / 'undistorted'
    missing = [f for f in queries if not (undistorted / f'{f:05d}.png').exists()]
    if missing:
        archive = Archive(spec['scene'])
        for f in missing:
            cv2.imwrite(str(undistorted / f'{f:05d}.png'), cv2.cvtColor(archive.rgb(f), cv2.COLOR_RGB2BGR))
    if not query_path.exists():
        pycolmap.extract_features(query_path, undistorted, [f'{f:05d}.png' for f in queries],
                                 pycolmap.CameraMode.SINGLE,
                                 pycolmap.ImageReaderOptions(camera_model='PINHOLE'),
                                 pycolmap.FeatureExtractionOptions(num_threads=5), pycolmap.Device.cpu)

    localization = {}
    index = {}
    with pycolmap.Database.open(root / 'features.db') as fit_db, pycolmap.Database.open(query_path) as query_db:
        for frame, im in frames.items():
            ids = np.array([i for i, pt in enumerate(im.points2D) if pt.has_point3D()], dtype=int)
            if len(ids) > 10:
                desc = np.ascontiguousarray(fit_db.read_descriptors(im.image_id).data[ids], dtype=np.float32)
                point_ids = [im.points2D[i].point3D_id for i in ids]
                index[frame] = (desc, cv2.flann_Index(desc, dict(algorithm=1, trees=4)), point_ids)

        for query in sorted(query_db.read_all_images(), key=lambda im: im.name):
            frame = int(Path(query.name).stem)
            features = query_db.read_keypoints(query.image_id)[:, :2]
            desc = np.ascontiguousarray(query_db.read_descriptors(query.image_id).data, dtype=np.float32)
            refs = sorted(index, key=lambda f: (abs(f - frame), f))[:14]
            if frame in role_frames:
                target, _ = role_frames[frame]
                visible = sorted(set(index) & {int(f) for f in tracks[target]}, key=lambda f: (abs(f - frame), f))[:10]
                refs = list(dict.fromkeys(refs + visible))
            proposed = []
            for ref in refs:
                _, search, point_ids = index[ref]
                indices, distances = search.knnSearch(desc, 2, params={'checks': 48})
                for k in np.flatnonzero(distances[:, 0] < .75**2 * distances[:, 1]):
                    proposed.append((float(distances[k, 0] / distances[k, 1]), int(k), point_ids[indices[k, 0]]))
            pairs, used_k, used_p = [], set(), set()
            for _, k, point_id in sorted(proposed):
                if k not in used_k and point_id not in used_p:
                    pairs.append((k, point_id))
                    used_k.add(k)
                    used_p.add(point_id)
            row = {'correspondences': len(pairs)}
            if len(pairs) >= 30:
                xy = np.asarray([features[k] for k, _ in pairs], dtype=float)
                xyz = np.asarray([model.point3D(p).xyz for _, p in pairs])
                options = pycolmap.AbsolutePoseEstimationOptions()
                options.ransac.max_error = 3
                result = pycolmap.estimate_and_refine_absolute_pose(xy, xyz, camera, options)
                if result is not None and result['num_inliers'] >= 30:
                    poses[frame] = result['cam_from_world'].matrix()
                    row.update(inliers=int(result['num_inliers']), cam_from_world=poses[frame].tolist())
            localization[str(frame)] = row
            print(frame, row.get('inliers', 'failed'), flush=True)

    calibr = camera.calibration_matrix()
    cv_k = calibr.copy()
    cv_k[:2, 2] -= .5
    targets = {}
    for name, roles in candidate.roles.items():
        cfg = spec['targets'][name]
        source = tracks[name]
        xyz, support = triangulate_fit([source[str(f)] for f in frames if str(f) in source], poses, cv_k)
        role_results = {}
        for role, ids in roles.items():
            for f in ids:
                record = source[str(f)]
                entry = {'role': role, **record}
                if f in poses:
                    uvw = xyz @ poses[f][:, :3].T + poses[f][:, 3]
                    if (uvw[:, 2] > 0).all():
                        uvw = uvw @ cv_k.T
                        entry['quad_median_error_px'] = float(np.median(np.linalg.norm(
                            uvw[:, :2] / uvw[:, 2:] - np.asarray(record['quad']), axis=1)))
                dims = tuple(cfg['crop_size'])
                h = cv2.getPerspectiveTransform(np.float32(record['quad']), rect((0, 0, dims[0] - 1, dims[1] - 1)))
                gray = cv2.imread(str(undistorted / f'{f:05d}.png'), cv2.IMREAD_GRAYSCALE)
                crop = centered_crop(gray, h, dims)
                cv2.imwrite(str(out / f'{name}_{f:05d}_source.png'), crop)
                entry['ocr'] = transcript(crop, cfg['bright'])
                role_results[str(f)] = entry
        targets[name] = {'fit_quad_world': xyz.tolist(), 'fit_support_ids': support, 'roles': role_results,
                         'answer': cfg['answer'], 'bright': cfg['bright'], 'crop_size': cfg['crop_size'],
                         'max_fit_width_px': max(source[str(f)]['width_px'] for f in frames if str(f) in source)}
    write(out / 'withheld_localization.json', {'queries': localization, 'targets': targets,
                                            'intrinsics': calibr.tolist(), 'registered_fit': sorted(frames)})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['fit', 'localize'], nargs='?', default='fit')
    parser.add_argument('--room', choices=SOURCES, default=BEVERAGE.slug)
    args = parser.parse_args()
    candidate = SOURCES[args.room]
    if candidate is MUSEUM and args.step == 'fit':
        museum_source()
    (build_fit if args.step == 'fit' else localize)(candidate)
