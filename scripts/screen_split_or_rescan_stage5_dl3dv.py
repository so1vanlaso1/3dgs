"""Qualify timed static text targets in the independent DL3DV-Closeup Bookstores archive."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_stage2 import centered_crop
from screen_split_or_rescan_stage5_third_room import transcript


SCENE = '387eeb925ba47af5db9ce6102aaf6b07e6d3573b7e7568dda4cef22d5ab1342f'
DATA = Path(f'data/stage5_public_20261202/dl3dv_closeup/{SCENE}')
NS = DATA / 'nerfstudio'
OUT = Path('results/split_or_rescan/stage5_dl3dv_bookstore_screen_20261202')
SIZE = (960, 540)
CLOSE_WINDOWS = set(range(189, 235)) | set(range(306, 376))
ROOM_WIDE = set(range(10, 185, 10)) | set(range(240, 305, 10))
CANDIDATE_MODELS = (
    'results/split_or_rescan/stage5_frozen_20261202/frozen_model.json',
)

ROLES = {
    'coins': {'targeted': [317, 325], 'wide': [35, 43], 'score': [319, 321]},
    'house': {'targeted': [363, 371], 'wide': [71, 77], 'score': [365, 369]},
}

TARGETS = {
    'coins': {
        'anchor': 321,
        'quad': [[337, 314], [414, 314], [414, 343], [337, 343]],
        'context': (326, 256, 424, 384),
        'answer': '2023',
        'bright': True,
        'size': (200, 72),
    },
    'house': {
        'anchor': 369,
        'quad': [[342, 160], [422, 162], [422, 185], [342, 184]],
        'context': (324, 70, 434, 224),
        'answer': 'HOUSE',
        'bright': False,
        'size': (216, 72),
    },
}


def source_image(frame):
    return NS / 'images_4' / f'frame_{frame:05d}.png'


def rect(box):
    x0, y0, x1, y1 = box
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def load_camera_model():
    tf = read(NS / 'transforms.json')
    w, h = SIZE
    sx, sy = w / tf['w'], h / tf['h']
    k_raw = np.array([
        [tf['fl_x'] * sx, 0.0, tf['cx'] * sx],
        [0.0, tf['fl_y'] * sy, tf['cy'] * sy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist = np.array([tf['k1'], tf['k2'], tf['p1'], tf['p2']], dtype=np.float64)
    new_k, _ = cv2.getOptimalNewCameraMatrix(k_raw, dist, SIZE, 0, SIZE)
    map1, map2 = cv2.initUndistortRectifyMap(k_raw, dist, None, new_k, SIZE, cv2.CV_32FC1)
    poses = {}
    for fr in tf['frames']:
        frame = int(Path(fr['file_path']).name.replace('frame_', '').replace('.png', ''))
        c2w = np.array(fr['transform_matrix'], dtype=np.float64)
        c2w[:, 1:3] *= -1.0
        poses[frame] = np.linalg.inv(c2w)[:3]
    applied = np.array(tf['applied_transform'], dtype=np.float64)
    return new_k, map1, map2, poses, applied, tf


def undistort_gray(frame, map1, map2):
    raw = cv2.imread(str(source_image(frame)), cv2.IMREAD_GRAYSCALE)
    if raw is None or raw.shape != SIZE[::-1]:
        raise ValueError(f'Missing or malformed frame {frame}')
    return cv2.remap(raw, map1, map2, cv2.INTER_LINEAR)


def triangulate_fit(fit_records, poses, k_half):
    fit = sorted([r for r in fit_records if r['p90_px'] <= 1.25], key=lambda r: -r['inliers'])[:16]
    if len(fit) < 6:
        raise ValueError(f'Too few fit views for SVD triangulation: {len(fit)}')
    p = np.stack([k_half @ poses[r['frame']] for r in fit])
    uv = np.stack([np.asarray(r['quad'], dtype=np.float64) for r in fit])
    rows = uv[..., None] * p[:, None, 2:3] - p[:, None, :2]
    world = np.linalg.svd(rows.transpose(1, 0, 2, 3).reshape(4, -1, 4))[2][:, -1]
    xyz = world[:, :3] / world[:, 3:]
    return xyz, [r['frame'] for r in fit]


def screen(out):
    out.mkdir(parents=True, exist_ok=True)
    vts_path = DATA / 'video_timestamps.json'
    vts = read(vts_path)
    video_path = DATA / f'raw_video/3K/{SCENE}/video.mp4'
    if not vts['strictly_increasing_match'] or sha(video_path) != vts['video_sha256']:
        raise ValueError('Video timestamps failed integrity check')
    times = {int(r['frame']): float(r['timestamp_pos_s']) for r in vts['frames']}

    new_k, map1, map2, poses, applied, _ = load_camera_model()
    k_half = new_k.copy()
    k_half[:2, 2] -= 0.5

    packages = {f for side in ROLES.values() for ids in side.values() for f in ids}
    room_frames = sorted(ROOM_WIDE | {f for side in ROLES.values() for f in side['score']})
    fit_frames = sorted(set(range(1, 376)) - CLOSE_WINDOWS - set(room_frames) - packages)
    if (set(fit_frames) & CLOSE_WINDOWS) or (set(fit_frames) & set(room_frames)) or (ROOM_WIDE & packages):
        raise ValueError('Fit, close, room_wide, or package roles overlap')

    # Verify strict fit-only COLMAP point count
    recon = pycolmap.Reconstruction(str(NS / 'colmap/sparse/0'))
    id_to_frame = {
        img_id: int(img.name.replace('frame_', '').replace('.png', ''))
        for img_id, img in recon.images.items()
    }
    fit_set = set(fit_frames)
    strict_fit_colmap = sum(
        1 for p in recon.points3D.values()
        if p.error <= 2.0 and p.track.length() > 0
        and all(id_to_frame.get(el.image_id, -1) in fit_set for el in p.track.elements)
    )
    if strict_fit_colmap < 10000:
        raise ValueError(f'Too few strictly fit-only COLMAP 3D points: {strict_fit_colmap}')

    sift = cv2.SIFT_create(nfeatures=4500, contrastThreshold=0.01)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    need_frames = sorted(fit_set | packages)
    gray_cache = {f: undistort_gray(f, map1, map2) for f in need_frames}
    kp_cache = {f: sift.detectAndCompute(gray_cache[f], None) for f in need_frames}

    records = {}
    quads_world = {}
    target_summaries = {}
    for name, cfg in TARGETS.items():
        af = cfg['anchor']
        base_gray = undistort_gray(af, map1, map2)
        mask = np.zeros_like(base_gray)
        cv2.fillConvexPoly(mask, rect(cfg['context']).astype(np.int32), 255)
        ak, ad = sift.detectAndCompute(base_gray, mask)
        dims = cfg['size']
        dest = rect((0, 0, dims[0] - 1, dims[1] - 1))
        rows = {}
        role_lookup = {f: role for role, fs in ROLES[name].items() for f in fs}

        for f in need_frames:
            bk, bd = kp_cache[f]
            if bd is None or len(bk) < 8:
                continue
            good = [p[0] for p in matcher.knnMatch(ad, bd, k=2)
                    if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
            if len(good) < 8:
                continue
            a = np.float32([ak[m.queryIdx].pt for m in good])
            b = np.float32([bk[m.trainIdx].pt for m in good])
            h, inl = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 1.25)
            if h is None or inl is None or inl.sum() < 10:
                continue
            keep = inl.ravel().astype(bool)
            err = np.linalg.norm(cv2.perspectiveTransform(a[None], h)[0] - b, axis=1)[keep]
            p90 = float(np.percentile(err, 90))
            if p90 > 1.25:
                continue
            c = cv2.perspectiveTransform(np.float32(cfg['quad'])[None], h)[0]
            if not (np.isfinite(c).all() and (c >= 3).all() and (c < np.asarray(SIZE) - 3).all()
                    and cv2.isContourConvex(c) and cv2.contourArea(c, True) > 10):
                continue
            w_px = float(np.mean(np.linalg.norm(c[[1, 2]] - c[[0, 3]], axis=1)))
            ch = cv2.getPerspectiveTransform(c.astype(np.float32), dest)
            row = {
                'frame': f, 'role': '', 'width_px': w_px, 'p90_px': p90, 'inliers': int(keep.sum()),
                'quad': c.tolist(), 'crop_h': ch.tolist(), 'crop_size': list(dims),
                'answer': cfg['answer'], 'bright': cfg['bright'], 'ocr': '', 'exact': '',
                'reference_crop_sha256': '', 'timestamp_pos_s': times[f], 'image_sha256': sha(source_image(f)),
            }
            if f in role_lookup:
                patch = centered_crop(gray_cache[f], ch, dims)
                raw = transcript(patch, bright=cfg['bright'])
                crop_path = out / f'{name}_{f:04}.png'
                cv2.imwrite(str(crop_path), patch)
                row.update({
                    'role': role_lookup[f],
                    'ocr': raw,
                    'exact': int(raw == cfg['answer']),
                    'reference_crop_sha256': sha(crop_path),
                })
            rows[f] = row

        fit_rows = [rows[f] for f in fit_frames if f in rows]
        xyz, fit_used = triangulate_fit(fit_rows, poses, k_half)
        quads_world[name] = xyz
        reproj = {}
        for f, r in rows.items():
            uv_p, depth = project(xyz, poses[f], k_half)
            if not np.all(depth > 0.1):
                continue
            err_med = float(np.median(np.linalg.norm(uv_p - np.asarray(r['quad']), axis=1)))
            r['fit_only_reproj_median_px'] = err_med
            if f in role_lookup or f in fit_used:
                reproj[f] = err_med

        role_info = {}
        for role, fs in ROLES[name].items():
            items = [rows[f] for f in fs]
            if any(it['p90_px'] > 1.25 or (role != 'wide' and it['exact'] != 1) for it in items):
                raise ValueError(f'Unqualified source {name}/{role}: {items}')
            role_info[role] = {
                'frames': fs,
                'exact': sum(it['exact'] for it in items),
                'widths_px': [round(it['width_px'], 2) for it in items],
                'timestamps_s': [round(it['timestamp_pos_s'], 4) for it in items],
                'archive_seconds': round(max(it['timestamp_pos_s'] for it in items) - min(it['timestamp_pos_s'] for it in items), 6)
                if role in ('targeted', 'wide') else None,
                'fit_only_reproj_median_px': {str(f): round(reproj[f], 3) for f in fs},
            }
        if not (min(rows[f]['width_px'] for f in ROLES[name]['targeted']) >
                1.10 * max(rows[f]['width_px'] for f in ROLES[name]['wide'])):
            raise ValueError(f'Insufficient sampling separation on {name}')
        for role in ('targeted', 'wide'):
            span = role_info[role]['archive_seconds']
            if not (0.0 < span <= 4.0):
                raise ValueError(f'Capture window out of budget on {name}/{role}: {span}')

        fit_errs = [reproj[f] for f in fit_used]
        if max(fit_errs) > 3.0:
            raise ValueError(f'Fit-only SVD error too large on {name}: {max(fit_errs)}')
        records[name] = list(rows.values())
        csv_rows(out / f'{name}.csv', [
            {k: v for k, v in r.items() if k not in ('quad', 'crop_h', 'crop_size')}
            for r in records[name] if r['role'] or r['frame'] in fit_used
        ])
        w_world = float(np.linalg.norm(xyz[1] - xyz[0]))
        h_world = float(np.linalg.norm(xyz[3] - xyz[0]))
        target_summaries[name] = {
            'qualified': True,
            'answer': cfg['answer'],
            'bright': cfg['bright'],
            'fit_visible_frames': len(fit_rows),
            'fit_svd_frames': fit_used,
            'fit_svd_max_reproj_px': round(max(fit_errs), 4),
            'quad_world_size_units': [round(w_world, 5), round(h_world, 5)],
            'quad_world_fit_only_svd': xyz.tolist(),
            'roles': role_info,
        }
        print(f"{name}: fit_obs={len(fit_rows)}, svd_max={max(fit_errs):.3f}px, world_wh=({w_world:.4f},{h_world:.4f}), "
              f"targeted={role_info['targeted']['archive_seconds']:.3f}s (ex={role_info['targeted']['exact']}/2), "
              f"wide={role_info['wide']['archive_seconds']:.3f}s, score_ex={role_info['score']['exact']}/2",
              flush=True)

    separation = float(np.linalg.norm(quads_world['coins'].mean(axis=0) - quads_world['house'].mean(axis=0)))
    write(out / 'screen.json', records)
    decision = {
        'scene': SCENE,
        'dataset': 'DL3DV-Closeup/Bookstores',
        'verdict': 'DL3DV-Closeup Bookstores (387eeb92) qualified for the frozen Stage 5 replay.',
        'qualified': True,
        'roles_frozen': True,
        'formal_stage5_complete': False,
        'stage6_ready': False,
        'policy_comparison_run': False,
        'frozen_candidate_sha256': sha(Path(CANDIDATE_MODELS[0])),
        'video_timestamps_sha256': sha(vts_path),
        'video_sha256': vts['video_sha256'],
        'transforms_sha256': sha(NS / 'transforms.json'),
        'screen_sha256': sha(out / 'screen.json'),
        'runner_sha256': sha(Path(__file__)),
        'undistorted_size': list(SIZE),
        'new_k': new_k.tolist(),
        'applied_transform': applied.tolist(),
        'roles': ROLES,
        'fit_frames': fit_frames,
        'room_frames': room_frames,
        'excluded_close_windows': [[189, 234], [306, 375]],
        'strict_fit_colmap_points3d_err_le_2': strict_fit_colmap,
        'target_center_separation_units': round(separation, 4),
        'targets': target_summaries,
    }
    write(out / 'decision.json', decision)
    write(out / 'verification.json', {
        'sha256': {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'verification.json'}
    })
    print(f'Qualified and froze {len(ROLES)} targets at {out} (strict fit COLMAP pts={strict_fit_colmap})', flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    screen(args.output)
