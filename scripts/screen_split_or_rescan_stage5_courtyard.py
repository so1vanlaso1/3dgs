"""Qualify timed static text targets in the independent Courtyard archive."""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_stage2 import centered_crop, ocr
from screen_split_or_rescan_stage5_third_room import transcript


DATA = Path('data/courtyard_revisit_repair_20261102')
OUT = Path('results/split_or_rescan/stage5_courtyard_screen_20261201')
SIZE = (834, 463)
PATIO_SCREEN = OUT.with_name('stage5_courtyard_patio_screen_20261202')
PATIO_ROLES = {
    'visit_map': {'targeted': [1232, 1256], 'wide': [1300, 1308], 'score': [1212, 1274]},
    'movers': {'targeted': [1218, 1222], 'wide': [1180, 1188], 'score': [1200, 1202]},
}

TARGETS = {
    'visit_map': {
        'anchor': 1267,
        'quad': [[92, 38], [170, 44], [168, 60], [90, 54]],
        'context': (30, 5, 230, 220),
        'answer': 'VISIT MAP',
        'bright': True,
        'size': (225, 72),
        'frames': list(range(240, 440, 2)) + list(range(1030, 1365, 2)),
    },
    'asian': {
        'anchor': 3700,
        'quad': [[430, 36], [462, 38], [462, 56], [430, 54]],
        'context': (390, 5, 470, 220),
        'answer': 'ASIAN',
        'bright': False,
        'size': (180, 72),
        'frames': list(range(3500, 3785, 2)),
    },
}


def source_image(frame):
    return DATA / 'images' / f'frame_{frame:06}.png'


def rect(box):
    x0, y0, x1, y1 = box
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def screen(out):
    out.mkdir(parents=True, exist_ok=True)
    recon = pycolmap.Reconstruction(str(DATA / 'sparse'))
    manifest = read(DATA / 'capture_manifest.json')['frames']
    by_name = {img.name: img for img in recon.images.values()}
    poses = {i: by_name[f['name']].cam_from_world().matrix() for i, f in enumerate(manifest) if f['name'] in by_name}
    k = recon.cameras[next(iter(recon.images.values())).camera_id].calibration_matrix()
    k_adj = k.copy()
    k_adj[:2, 2] -= .5

    sift = cv2.SIFT_create(nfeatures=4500, contrastThreshold=.015)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    results = {}
    for name, cfg in TARGETS.items():
        anchor = cfg['anchor']
        base = cv2.imread(str(source_image(anchor)), cv2.IMREAD_GRAYSCALE)
        mask = np.zeros_like(base)
        cv2.fillConvexPoly(mask, rect(cfg['context']).astype('i'), 255)
        a_key, a_desc = sift.detectAndCompute(base, mask)
        size = cfg['size']
        dest = rect((0, 0, size[0] - 1, size[1] - 1))
        anchor_width = float(np.linalg.norm(np.subtract(cfg['quad'][1], cfg['quad'][0])))
        scores = []
        for frame in cfg['frames']:
            if frame not in poses:
                continue
            path = source_image(frame)
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            b_key, b_desc = sift.detectAndCompute(gray, None)
            if b_desc is None:
                continue
            pairs = matcher.knnMatch(a_desc, b_desc, k=2)
            good = [a for a, b in pairs if a.distance < .75 * b.distance]
            if len(good) < 10:
                continue
            a = np.float32([a_key[m.queryIdx].pt for m in good])
            b = np.float32([b_key[m.trainIdx].pt for m in good])
            h, inliers = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 1.25)
            if h is None or inliers.sum() < 10:
                continue
            keep = inliers.ravel().astype(bool)
            error = np.linalg.norm(cv2.perspectiveTransform(a[None], h)[0] - b, axis=1)[keep]
            corners = cv2.perspectiveTransform(np.float32(cfg['quad'])[None], h)[0]
            if not (np.isfinite(corners).all() and (corners >= 3).all() and (corners < np.asarray(SIZE) - 3).all()
                    and cv2.isContourConvex(corners) and cv2.contourArea(corners, oriented=True) > 10):
                continue
            width = float(np.mean(np.linalg.norm(corners[[1, 2]] - corners[[0, 3]], axis=1)))
            if not .12 * anchor_width < width < 2.5 * anchor_width:
                continue
            transform = cv2.getPerspectiveTransform(corners, dest)
            patch = centered_crop(gray, transform, size)
            cv2.imwrite(str(out / f'{name}_{frame:04}.png'), patch)
            raw = ocr(255 - patch if cfg['bright'] else patch).upper()
            scores.append({
                'frame': frame,
                'anchor': anchor,
                'header_seconds': float(manifest[frame]['header_seconds']),
                'answer': cfg['answer'],
                'ocr': raw,
                'exact': int(raw == cfg['answer']),
                'width_px': width,
                'matches': len(good),
                'inliers': int(keep.sum()),
                'p90_px': float(np.percentile(error, 90)),
                'image_sha256': sha(path),
                'quad': corners.tolist(),
                'crop_h': transform.tolist(),
                'crop_size': list(size),
            })
        fit = sorted([r for r in scores if r['p90_px'] <= 1.25], key=lambda r: -r['inliers'])[:12]
        if len(fit) >= 4:
            p = np.stack([k_adj @ poses[r['frame']] for r in fit])
            uv = np.stack([np.asarray(r['quad']) for r in fit])
            rows = uv[..., None] * p[:, None, 2:3] - p[:, None, :2]
            world = np.linalg.svd(rows.transpose(1, 0, 2, 3).reshape(4, -1, 4))[2][:, -1]
            xyz = world[:, :3] / world[:, 3:]
            xyz1 = np.column_stack((xyz, np.ones(4)))
            for r in scores:
                proj = (k_adj @ poses[r['frame']]) @ xyz1.T
                uv_p = (proj[:2] / proj[2:3]).T
                r['reproj_median_px'] = float(np.median(np.linalg.norm(uv_p - np.asarray(r['quad']), axis=1)))
        results[name] = scores
        csv_rows(out / f'{name}.csv', [{kk: vv for kk, vv in r.items() if kk not in ('quad', 'crop_h', 'crop_size')} for r in scores])
        print(f'{name}: {len(scores)} matched, {sum(r["exact"] for r in scores)} exact', flush=True)
    write(out / 'screen.json', results)


def screen_patio(out):
    out.mkdir(parents=True, exist_ok=True)
    recon = pycolmap.Reconstruction(str(DATA / 'sparse'))
    manifest = read(DATA / 'capture_manifest.json')['frames']
    by_name = {image.name for image in recon.images.values()}
    poses = {i for i, frame in enumerate(manifest) if frame['name'] in by_name}
    scr_old = {r['frame']: r for r in read(OUT / 'screen.json')['visit_map']}
    vm_q1188 = np.asarray(scr_old[1188]['quad'])
    x0, y0, x1, y1 = vm_q1188[:,0].min()-40, vm_q1188[:,1].min()-30, vm_q1188[:,0].max()+40, vm_q1188[:,1].max()+80

    CFGS = {
        'visit_map': (1188, vm_q1188, (max(0,int(x0)), max(0,int(y0)), min(834,int(x1)), min(463,int(y1))), 'VISIT MAP', (225, 72)),
        'movers':    (1220, np.float32([[723, 168], [784, 169], [784, 189], [723, 187]]), (635, 160, 832, 196), 'MOVERS', (196, 72)),
    }

    sift = cv2.SIFT_create(nfeatures=4500, contrastThreshold=0.01)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    records = {}
    need_frames = sorted(set(range(700, 1650, 4)) | {f for r in PATIO_ROLES.values() for fs in r.values() for f in fs})
    gray_cache = {f: cv2.imread(str(source_image(f)), cv2.IMREAD_GRAYSCALE) for f in need_frames}
    kp_cache = {f: sift.detectAndCompute(gray_cache[f], None) for f in need_frames if f <= 1365}

    for name, (af, quad, ctx, ans, dims) in CFGS.items():
        base = cv2.imread(str(source_image(af)), cv2.IMREAD_GRAYSCALE)
        mask = np.zeros_like(base); cv2.fillConvexPoly(mask, rect(ctx).astype('i'), 255)
        a_k, a_d = sift.detectAndCompute(base, mask)
        dest = rect((0, 0, dims[0]-1, dims[1]-1))
        rows = {}
        for f, (b_k, b_d) in kp_cache.items():
            if b_d is None or f not in poses: continue
            good = [a for a, b in matcher.knnMatch(a_d, b_d, k=2) if a.distance < 0.75 * b.distance]
            if len(good) < 8: continue
            a = np.float32([a_k[m.queryIdx].pt for m in good])
            b = np.float32([b_k[m.trainIdx].pt for m in good])
            h, inl = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 1.25)
            if h is None or inl.sum() < 10: continue
            keep = inl.ravel().astype(bool)
            err = np.linalg.norm(cv2.perspectiveTransform(a[None], h)[0] - b, axis=1)[keep]
            c = cv2.perspectiveTransform(np.float32(quad)[None], h)[0]
            if not (np.isfinite(c).all() and (c >= 3).all() and (c < np.asarray(SIZE) - 3).all() and cv2.isContourConvex(c) and cv2.contourArea(c, True) > 10):
                continue
            p90 = float(np.percentile(err, 90))
            if p90 > 1.25: continue
            w = float(np.mean(np.linalg.norm(c[[1,2]] - c[[0,3]], axis=1)))
            ch = cv2.getPerspectiveTransform(c.astype(np.float32), dest)
            if f in {frame for ids in PATIO_ROLES[name].values() for frame in ids}:
                patch = centered_crop(gray_cache[f], ch, dims)
                raw = transcript(patch, bright=True)
                cv2.imwrite(str(out / f'{name}_{f:04}.png'), patch)
                role_fields = {'exact': int(raw == ans), 'ocr': raw, 'header_seconds': float(manifest[f]['header_seconds']),
                               'image_sha256': sha(source_image(f))}
            else:
                role_fields = {}
            rows[f] = {'frame': f, 'width_px': w, 'p90_px': p90, 'inliers': int(keep.sum()),
                       'quad': c.tolist(), 'crop_h': ch.tolist(), 'crop_size': list(dims), 'answer': ans, **role_fields}
        records[name] = list(rows.values())

    write(out / 'screen.json', records)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--patio', action='store_true')
    args = parser.parse_args()
    if args.patio:
        screen_patio(args.output or PATIO_SCREEN)
    else:
        screen(args.output or OUT)
