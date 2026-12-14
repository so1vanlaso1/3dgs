"""Track the source-only school library labels for the residual-plane trial."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze
from score_split_or_rescan_stage2 import centered_crop
from screen_split_or_rescan_stage5_panel import Archive, rect, transcript, triangulate_fit


ROOT = Path('results/split_or_rescan/stage5_recovery_step3_residual_plane_20261204')
OUT = ROOT / 'rank23_screen'
TARGETS = {
    'read': {'answer': 'READ', 'anchor': 90, 'context': [52, 40, 191, 287],
             'quad': [[121, 171], [168, 172], [168, 191], [121, 191]], 'crop_size': [132, 55], 'bright': False},
    'reading': {'answer': 'READING', 'anchor': 90, 'context': [558, 21, 958, 147],
                'quad': [[638, 94], [691, 86], [692, 103], [638, 110]], 'crop_size': [174, 54], 'bright': False},
}


def in_frame(quad):
    return (np.isfinite(quad).all() and ((quad > 3) & (quad < [957, 537])).all()
            and cv2.isContourConvex(quad) and cv2.contourArea(quad, True) > 10)


def transform(source, target):
    if len(source) < 12:
        return None
    h, inliers = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 1.25)
    if h is None or inliers is None or int(inliers.sum()) < 12:
        return None
    selected = inliers.ravel().astype(bool)
    errors = np.linalg.norm(cv2.perspectiveTransform(source[None], h)[0] - target, axis=1)
    p90 = float(np.quantile(errors[selected], .9))
    if p90 <= 1.25:
        return h, int(inliers.sum()), p90
    return None


def track(archive, cfg, gray, keypoints):
    anchor = cfg['anchor']
    q = np.float32(cfg['quad'])
    mask = np.zeros_like(gray[anchor])
    cv2.fillConvexPoly(mask, rect(cfg['context']).astype(np.int32), 255)
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=.01)
    kp, descriptors = sift.detectAndCompute(gray[anchor], mask)
    matcher = cv2.BFMatcher()
    records = {}
    for f, (dest_kp, dest_desc) in keypoints.items():
        if dest_desc is None:
            continue
        matches = [pair[0] for pair in matcher.knnMatch(descriptors, dest_desc, k=2)
                   if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance]
        result = transform(np.float32([kp[m.queryIdx].pt for m in matches]),
                           np.float32([dest_kp[m.trainIdx].pt for m in matches]))
        if result is None:
            continue
        h, count, p90 = result
        quad = cv2.perspectiveTransform(q[None], h)[0]
        if in_frame(quad):
            corners = cv2.perspectiveTransform(rect(cfg['context'])[None], h)[0]
            records[f] = (quad, count, p90, corners)
    if len(records) < 6:
        return {}
    def row(f, quad, count, p90):
        return {'frame': f, 'quad': quad.tolist(), 'p90_px': p90, 'inliers': count,
                'width_px': float(np.linalg.norm(quad[[1, 2]] - quad[[0, 3]], axis=1).mean())}

    points, _ = triangulate_fit([row(f, *values[:3]) for f, values in records.items()],
                                archive.poses, archive.new_k_opencv)
    projections = {}
    for f, p in archive.poses.items():
        camera = points @ p[:, :3].T + p[:, 3]
        if (camera[:, 2] > 0).all():
            homogeneous = camera @ archive.new_k_opencv.T
            projections[f] = homogeneous[:, :2] / homogeneous[:, 2:]
    def agrees(f, quad):
        return f in projections and np.max(np.linalg.norm(quad - projections[f], axis=1)) < 4

    records = {f: values for f, values in records.items() if agrees(f, values[0])}
    expanded = {}
    for f, (quad, _, _, context) in records.items():
        mask = np.zeros_like(gray[f])
        cv2.fillConvexPoly(mask, np.round(context).astype(np.int32), 255)
        a = cv2.goodFeaturesToTrack(gray[f], 140, .004, 3, mask=mask)
        if a is None or len(a) < 12:
            continue
        for other in range(f - 5, f + 6):
            if other in records or other not in projections or not in_frame(np.float32(projections[other])):
                continue
            b, forward, _ = cv2.calcOpticalFlowPyrLK(gray[f], gray[other], a, None)
            reverse, backward, _ = cv2.calcOpticalFlowPyrLK(gray[other], gray[f], b, None)
            keep = (forward[:, 0] > 0) & (backward[:, 0] > 0) & (np.linalg.norm(a[:, 0] - reverse[:, 0], axis=1) < 1)
            result = transform(a[keep, 0], b[keep, 0])
            if result is None:
                continue
            h, count, p90 = result
            mapped = cv2.perspectiveTransform(quad[None], h)[0]
            if in_frame(mapped) and agrees(other, mapped) and (other not in expanded or count > expanded[other][1]):
                expanded[other] = (mapped, count, p90, None)
    records.update(expanded)
    width, height = cfg['crop_size']
    dest = rect((0, 0, width - 1, height - 1))

    def score(f):
        quad, count, p90, _ = records[f]
        crop = centered_crop(gray[f], cv2.getPerspectiveTransform(quad, dest), (width, height))
        cv2.imwrite(str(OUT / 'crops' / f"{cfg['answer']}_{f:05d}.png"), crop)
        return f, {**row(f, quad, count, p90), 'ocr': transcript(crop, False)}

    with ThreadPoolExecutor(max_workers=5) as pool:
        return dict(pool.map(score, sorted(records)))


def source_inputs():
    registered = json.loads((ROOT / 'preregistration.json').read_text(encoding='utf-8-sig'))
    return Archive(registered['dev_source_order'][0]['scene'])


def roles(archive):
    tracks = {name: {int(f): r for f, r in rows.items()}
              for name, rows in read(OUT / 'source_tracks.json').items()}
    windows = {'read': set(range(145, 169)) | set(range(184, 188)), 'reading': set(range(52, 64))}
    close = set.union(*windows.values())
    hashes = {}

    def image_hash(f):
        if f not in hashes:
            small = cv2.resize(archive.gray(f), (32, 32), interpolation=cv2.INTER_AREA)
            coefficients = cv2.dct(small.astype(np.float32))[:8, :8].ravel()[1:]
            hashes[f] = coefficients > np.median(coefficients)
        return hashes[f]

    selected, excluded = {}, []
    for key, rows in tracks.items():
        focus = triangulate_fit([r for f, r in rows.items() if f not in close], archive.poses,
                                archive.new_k_opencv)[0].mean(0)
        centers = {f: -p[:, :3].T @ p[:, 3] - focus for f, p in archive.poses.items()}

        def duplicate(a, b):
            u, v = centers[a], centers[b]
            return (np.linalg.norm(u - v) <= .04 * min(np.linalg.norm(u), np.linalg.norm(v)) and
                    u @ v >= np.linalg.norm(u) * np.linalg.norm(v) * np.cos(np.deg2rad(2)) and
                    np.count_nonzero(image_hash(a) != image_hash(b)) <= 4)

        widest_fit = max(r['width_px'] for f, r in rows.items() if f not in close)
        used = {f for roles_ in selected.values() for frames in roles_.values() for f in frames}
        exact = sorted((f for f in set(rows) & windows[key] - used if rows[f]['ocr'] == TARGETS[key]['answer']),
                       key=lambda f: (-rows[f]['width_px'], f))
        target, score = next((list(ab), list(cd)) for ab in combinations(exact, 2)
                            if min(rows[f]['width_px'] for f in ab) > 1.1 * widest_fit
                            for cd in combinations([f for f in exact if f not in ab], 2)
                            if not any(duplicate(a, b) for a, b in combinations(ab + cd, 2)))
        wide_pool = [f for f, r in rows.items() if f not in close | used and f != 79
                     and r['width_px'] <= .9 * widest_fit and not any(duplicate(f, h) for h in target + score)]
        wide = max(((a, b) for a, b in combinations(wide_pool, 2) if not duplicate(a, b)),
                   key=lambda pair: (np.linalg.norm(centers[pair[0]] - centers[pair[1]]),
                                     min(rows[f]['width_px'] for f in pair)))
        selected[key] = {'targeted': sorted(target), 'wide': sorted(wide), 'score': sorted(score)}
        for a in target + list(wide) + score:
            excluded.extend({'fixture': key, 'held': a, 'fit': b} for b in rows
                            if b not in close | used | set(wide) and duplicate(a, b))
    close.update(r['fit'] for r in excluded)
    held = {f for groups in selected.values() for values in groups.values() for f in values}
    assert 79 not in close | held and len(held) == 12
    assert sum(f not in close | held and all(f not in rows for rows in tracks.values()) for f in archive.frame_ids) >= 25
    freeze(OUT / 'roles.json', {'slug': 'school_library', 'roles': selected, 'close_frames': sorted(close),
                                'wide_reference': 79, 'archive_pose_duplicates_excluded': excluded,
                                'source_tracks_sha256': sha(OUT / 'source_tracks.json')})
    print(selected, len(close), 'excluded frames', flush=True)


def main():
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', nargs='?', choices=('tracks', 'roles'), default='tracks')
    phase = parser.parse_args().phase
    cv2.setNumThreads(2)
    cv2.setRNGSeed(43)
    archive = source_inputs()
    if phase == 'roles':
        roles(archive)
        return
    (OUT / 'crops').mkdir(parents=True, exist_ok=True)
    gray = {frame: archive.gray(frame) for frame in archive.frame_ids}
    sift = cv2.SIFT_create(nfeatures=4500, contrastThreshold=.01)
    keypoints = {f: sift.detectAndCompute(img, None) for f, img in gray.items()}
    tracks = {name: track(archive, cfg, gray, keypoints) for name, cfg in TARGETS.items()}
    write(OUT / 'source_spec.json', {'scene': archive.scene, 'targets': TARGETS})
    write(OUT / 'source_tracks.json', tracks)
    for name, rows in tracks.items():
        exact = [r for r in rows.values() if r['ocr'] == TARGETS[name]['answer']]
        print(name, len(rows), len(exact), sorted((r['frame'], round(r['width_px'], 1)) for r in exact), flush=True)


if __name__ == '__main__':
    main()
