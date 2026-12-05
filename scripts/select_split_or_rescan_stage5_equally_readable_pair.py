"""Seal a distinct pair when both photo pairs pass the same source readability screen."""

from itertools import combinations
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from screen_split_or_rescan_stage5_photo_pair_archive import OUT, ROOMS, archive, screen


read, sha, freeze, require = screen.read, screen.sha, screen.freeze, screen.require
replay, joint = screen.replay, screen.joint


def alternative(source, matrix, packet):
    start = perf_counter()
    rank = packet['rank']
    directory = OUT / f'rank{rank:02d}'
    rows = {row['frame']: row for row in packet['observations'] if row['robust']}
    originals = packet['originals']
    new_frames = sorted(set(rows) - set(originals))
    if not new_frames or not packet['original_pair_robust']:
        return None
    key = tuple(source.roles)[packet['case'].index('D')]
    fit = source.out / 'fit_only'
    staged = OUT / f'rank{rank:02d}_screen/fit_source/fit_only'
    base = directory / f'rank{rank:02d}_screen'
    for path in (fit / 'features.db', next(fit.glob('query_features_*.db'))):
        joint.copy_verified(path, staged / path.name)
    joint.copy_verified(source.spec, base / 'source_spec.json')
    joint.copy_verified(source.tracks, base / 'source_tracks.json')
    with patch.object(screen, 'ROOT', OUT):
        attempts = screen.localize(source, rank, directory, key, new_frames)
    localization = read(source.out / 'withheld_localization.json')
    xyz = np.asarray(localization['targets'][key]['fit_quad_world'])
    k = np.asarray(localization['intrinsics'])
    k[:2, 2] -= .5
    tracks = read(source.tracks)[key]
    poses = {int(f): row['cam_from_world'] for f, row in localization['queries'].items()}
    model = screen.trial.shared.confirmation.pycolmap.Reconstruction(fit / '0')
    poses.update({int(Path(im.name).stem): im.cam_from_world().matrix() for im in model.images.values() if im.has_pose})
    paths = {f: source.out / 'undistorted' / f'{f:05d}.png' for f in poses}
    retained = sorted(set(poses) - set(originals))
    for frame in new_frames:
        qualified = []
        for candidate in attempts[str(frame)]:
            projected, depth = screen.project(xyz, np.asarray(candidate['pose']), k)
            error = float(np.median(np.linalg.norm(projected - np.asarray(tracks[str(frame)]['quad']), axis=1)))
            if np.all(depth > 0) and error <= 3 and candidate['inliers'] >= 30:
                qualified.append({**candidate, 'error': error})
        if qualified:
            estimate = max(qualified, key=lambda x: (x['inliers'], -x['error']))
            paths[frame] = base / 'fit_source/undistorted' / f'{frame:05d}.png'
            rows[frame].update(pose=estimate, photo_sha256=sha(paths[frame]))
            poses[frame] = estimate['pose']

    centers = {f: -np.asarray(p)[:, :3].T @ np.asarray(p)[:, 3] - xyz.mean(0) for f, p in poses.items()}
    hashes = {}

    def geometry(a, b):
        u, v = centers[a], centers[b]
        angle = float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u)*np.linalg.norm(v)), -1, 1))))
        return angle, float(np.linalg.norm(u-v) / min(np.linalg.norm(u), np.linalg.norm(v)))

    def duplicate(a, b):
        angle, baseline = geometry(a, b)
        if angle > 2 or baseline > .04:
            return False
        for f in (a, b):
            if f not in hashes:
                hashes[f] = replay.pixel_hash(paths[f])
        return np.count_nonzero(hashes[a] != hashes[b]) <= 4

    for f in new_frames:
        if f in poses:
            rows[f]['duplicates'] = [ref for ref in retained if duplicate(f, ref)]
    eligible = sorted(set(originals) | {f for f in new_frames if rows[f].get('duplicates') == []})
    pairs = [ab for ab in combinations(eligible, 2) if list(ab) != originals and not duplicate(*ab)]
    selected = max(pairs, key=lambda ab: (*geometry(*ab), -ab[0], -ab[1])) if pairs else None
    evidence = {**packet, 'observations': list(rows.values()), 'eligible_pairs': pairs, 'selected_pair': selected,
                'original_pair_geometry': geometry(*originals), 'selected_pair_geometry': geometry(*selected) if selected else None,
                'seconds': packet['seconds'] + perf_counter() - start}
    path = directory / 'equal_source_screen.json'
    freeze(path, evidence)
    print(packet['word'], 'localized', {f: rows[f].get('duplicates') for f in new_frames},
          'alternate pairs', pairs, 'selected', selected, flush=True)
    return path


def main():
    cv2.setNumThreads(2)
    original = OUT / 'pair_selection.json'
    first = read(original)
    require(first['selection'] is None, 'A strictly better source pair already qualified')
    freeze(OUT / 'equal_registration.json', {
        'purpose': 'Secondary development comparison of two pairs that both pass all source widths. '
                   'Tests whether substituting a readable camera changes held-out reads. It cannot isolate the effect of screening for readability.',
        'room_order': list(ROOMS), 'check': 'Retain all source checks. Exclude the original pair. Pick greatest camera-ray separation, '
                                            'then relative baseline, then ascending frame IDs. Stop at the first eligible room.',
        'sha256': {p.as_posix(): sha(p) for p in (original, Path(__file__))},
    })
    sources = archive.inputs()
    selections = {}
    selected = None
    for name in ROOMS:
        info = first['screens'][name]
        path = replay.matrix.check_file(Path(info['path']), info['sha256'])
        result = alternative(*sources[name], read(path))
        if result:
            selections[name] = {'path': result.as_posix(), 'sha256': sha(result)}
            row = read(result)
            if row['selected_pair']:
                selected = {'room': name, 'pair': row['selected_pair'], 'case': row['case']}
                break
    freeze(OUT / 'equal_pair_selection.json', {'selection': selected, 'screens': selections,
                                             'registration_sha256': sha(OUT / 'equal_registration.json')})


if __name__ == '__main__':
    main()
