"""Qualify timed static text targets and physical scale in a DL3DV-Closeup room archive."""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from dl3dv_panel_archive import DATA_ROOT, SIZE, find_video_path
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_stage2 import centered_crop
from screen_split_or_rescan_stage5_third_room import transcript


OUT_ROOT = Path('results/split_or_rescan')
CANDIDATE_MODEL = Path('results/split_or_rescan/stage5_frozen_20261202/frozen_model.json')


class Archive:
    """Calibrated undistorted 960x540 archive reader for any qualified DL3DV-Closeup room."""

    def __init__(self, scene):
        self.scene = scene
        self.data = DATA_ROOT / scene
        self.ns = self.data / 'nerfstudio'
        self.tf = read(self.ns / 'transforms.json')
        self.n_frames = len(self.tf['frames'])
        w, h = SIZE
        sx, sy = w / self.tf['w'], h / self.tf['h']
        k_raw = np.array([
            [self.tf['fl_x'] * sx, 0.0, self.tf['cx'] * sx],
            [0.0, self.tf['fl_y'] * sy, self.tf['cy'] * sy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dist = np.array([self.tf['k1'], self.tf['k2'], self.tf['p1'], self.tf['p2']], dtype=np.float64)
        new_k, _ = cv2.getOptimalNewCameraMatrix(k_raw, dist, SIZE, 0, SIZE)
        self.new_k_raw = new_k
        self.new_k_opencv = new_k.copy()
        self.new_k_opencv[:2, 2] -= 0.5
        self.map1, self.map2 = cv2.initUndistortRectifyMap(k_raw, dist, None, new_k, SIZE, cv2.CV_32FC1)
        self.applied = np.array(self.tf['applied_transform'], dtype=np.float64)
        self.w2c = {}
        self.frame_names = {}
        for fr in self.tf['frames']:
            name = Path(fr['file_path']).name
            frame = int(name.replace('frame_', '').replace('.png', ''))
            self.frame_names[frame] = name
            c2w = np.array(fr['transform_matrix'], dtype=np.float64)
            c2w[:, 1:3] *= -1.0
            self.w2c[frame] = np.linalg.inv(c2w)
        self.frame_ids = sorted(self.w2c)
        self.poses = {f: p[:3] for f, p in self.w2c.items()}

    def source_image(self, frame):
        return self.ns / 'images_4' / self.frame_names[frame]

    def rgb(self, frame):
        raw = cv2.imread(str(self.source_image(frame)))
        if raw is None or raw.shape[:2] != SIZE[::-1]:
            raise ValueError(f'Missing or malformed image {self.source_image(frame)}')
        und = cv2.remap(raw, self.map1, self.map2, cv2.INTER_LINEAR)
        return cv2.cvtColor(und, cv2.COLOR_BGR2RGB)

    def gray(self, frame):
        raw = cv2.imread(str(self.source_image(frame)), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.shape != SIZE[::-1]:
            raise ValueError(f'Missing or malformed grayscale {self.source_image(frame)}')
        return cv2.remap(raw, self.map1, self.map2, cv2.INTER_LINEAR)

    def fit_colmap_points(self, fit_frames):
        recon = pycolmap.Reconstruction(str(self.ns / 'colmap/sparse/0'))
        id_to_frame = {
            img_id: int(img.name.replace('frame_', '').replace('.png', ''))
            for img_id, img in recon.images.items()
        }
        fit_set = set(fit_frames)
        ids, xyz_raw, rgb_raw = [], [], []
        for pid in sorted(recon.points3D):
            p = recon.points3D[pid]
            if p.error <= 2.0 and p.track.length() > 0 and all(id_to_frame.get(e.image_id, -1) in fit_set for e in p.track.elements):
                ids.append(int(pid))
                xyz_raw.append(p.xyz)
                rgb_raw.append(p.color)
        xyz = np.asarray(xyz_raw, dtype=np.float64) @ self.applied[:3, :3].T + self.applied[:3, 3]
        rgb = np.asarray(rgb_raw, dtype=np.float64)
        return np.asarray(ids, dtype=np.int64), xyz, rgb


def rect(box):
    x0, y0, x1, y1 = box
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def triangulate_fit(fit_records, poses, k_opencv):
    fit = sorted([r for r in fit_records if r['p90_px'] <= 1.25], key=lambda r: -r['inliers'])[:16]
    if len(fit) < 6:
        raise ValueError(f'Too few fit views for SVD triangulation: {len(fit)}')
    p = np.stack([k_opencv @ poses[r['frame']] for r in fit])
    uv = np.stack([np.asarray(r['quad'], dtype=np.float64) for r in fit])
    rows = uv[..., None] * p[:, None, 2:3] - p[:, None, :2]
    world = np.linalg.svd(rows.transpose(1, 0, 2, 3).reshape(4, -1, 4))[2][:, -1]
    xyz = world[:, :3] / world[:, 3:]
    return xyz, [r['frame'] for r in fit]


def triangulate_segment(observations, poses, k_opencv, fit_frames_set):
    """Triangulate 2 endpoints [[u0,v0],[u1,v1]] across fit observations via SVD."""
    frames = sorted(int(f) for f in observations)
    if len(frames) < 4 or not set(frames) <= fit_frames_set:
        raise ValueError(f'Scale observations must use >=4 strictly fit frames: {frames}')
    p = np.stack([k_opencv @ poses[f] for f in frames])
    uv = np.stack([np.asarray(observations[str(f)], dtype=np.float64) for f in frames])
    if uv.shape[1:] != (2, 2):
        raise ValueError(f'Expected shape (2, 2) endpoints per frame, got {uv.shape}')
    rows = uv[..., None] * p[:, None, 2:3] - p[:, None, :2]
    world = np.linalg.svd(rows.transpose(1, 0, 2, 3).reshape(2, -1, 4))[2][:, -1]
    xyz = world[:, :3] / world[:, 3:]
    errs = {}
    for f in frames:
        uv_p, depth = project(xyz, poses[f], k_opencv)
        if not np.all(depth > 0.05):
            raise ValueError(f'Scale endpoints behind camera {f}')
        errs[f] = float(np.max(np.linalg.norm(uv_p - np.asarray(observations[str(f)], dtype=np.float64), axis=1)))
    if max(errs.values()) > 3.0:
        raise ValueError(f'Scale triangulation reprojection error > 3.0 px: {errs}')
    length_units = float(np.linalg.norm(xyz[1] - xyz[0]))
    return length_units, xyz, errs


def compute_metric_scale(scale_spec, poses, k_opencv, fit_set):
    """Verify two independently reconstructed physical references agree within 10%."""
    axes = scale_spec['axes']
    if len(axes) != 2:
        raise ValueError('Metric scale requires exactly two independent references')
    results = []
    ratios = []
    for ax in axes:
        if 'fit_observations' in ax:
            units, xyz, errs = triangulate_segment(ax['fit_observations'], poses, k_opencv, fit_set)
        else:
            raise ValueError('Each scale axis must provide strictly fit_observations')
        ref_m = float(ax['reference_meters'])
        mpc = ref_m / units
        ratios.append(mpc)
        results.append({
            'label': ax['label'],
            'source': ax['source'],
            'reference_meters': ref_m,
            'measured_colmap_units': units,
            'meters_per_colmap_unit': mpc,
            'max_reproj_px': max(errs.values()),
            'fit_frames': sorted(int(f) for f in ax['fit_observations']),
        })
    mean_mpc = float(np.mean(ratios))
    rel_diff = abs(ratios[0] - ratios[1]) / mean_mpc
    if rel_diff > 0.10:
        raise ValueError(f'Metric scale axes disagree by {rel_diff:.1%} (> 10%): {ratios}')
    return {
        'meters_per_colmap_unit': mean_mpc,
        'relative_axis_disagreement': rel_diff,
        'axes': results,
    }


def screen(spec_path, out):
    spec = read(spec_path)
    out.mkdir(parents=True, exist_ok=True)
    scene = spec['scene']
    arch = Archive(scene)
    n = arch.n_frames

    vts_path = arch.data / 'video_timestamps.json'
    vts = read(vts_path)
    video_path = find_video_path(scene)
    video_sha = sha(video_path)
    if vts['scene'] != scene or not vts['strictly_increasing_match'] or vts['video_sha256'] != video_sha or vts['registered_frames'] != n:
        raise ValueError(f'{scene}: video_timestamps.json integrity check failed')
    times = {int(r['frame']): float(r['timestamp_pos_s']) for r in vts['frames']}
    v_idx = {int(r['frame']): int(r['video_frame_index']) for r in vts['frames']}

    panels = spec['panels']
    if len(panels) != 2 or len(set(panels)) != 2:
        raise ValueError('Exactly two distinct panel keys required')
    roles = spec['roles']
    room_frames = sorted(spec['room_frames'])
    if len(room_frames) != 25 or len(set(room_frames)) != 25:
        raise ValueError(f'Must provide exactly 25 unique room views, got {len(room_frames)}')

    close_set = set()
    for lo, hi in spec.get('excluded_close_windows', []):
        close_set.update(range(int(lo), int(hi) + 1))
    packages = {f for side in panels for ids in roles[side].values() for f in ids}
    package_list = [f for side in panels for role in ('targeted', 'wide', 'score') for f in roles[side][role]]
    if len(package_list) != 12 or len(packages) != 12:
        raise ValueError('Targeted, wide, and score roles across both words must be 12 unique frames')
    room_set = set(room_frames)
    all_set = set(arch.frame_ids)
    if not (packages <= all_set and room_set <= all_set and close_set <= all_set):
        raise ValueError('Frame index not in registered transforms.json')
    if (room_set & packages) or (room_set & close_set):
        raise ValueError('Room views overlap package roles or excluded close windows')

    fit_frames = sorted(all_set - close_set - room_set - packages)
    fit_set = set(fit_frames)
    # Also ensure video frame indices are disjoint across all non-excluded roles
    used_v = [v_idx[f] for f in fit_frames + room_frames + sorted(packages)]
    if len(set(used_v)) != len(used_v):
        raise ValueError('Duplicate video_frame_index across fit/room/package roles')

    # Verify strict fit-only COLMAP points >= 10000
    pt_ids, pt_xyz, _ = arch.fit_colmap_points(fit_frames)
    if len(pt_ids) < 10000:
        raise ValueError(f'Insufficient strictly fit-only COLMAP 3D points (err<=2): {len(pt_ids)}')

    # Verify physical metric scale <= 10% across 2 axes from strictly fit observations
    metric_scale = compute_metric_scale(spec['metric_scale'], arch.poses, arch.new_k_opencv, fit_set)

    # Verify physically leftmost target first in frozen wide reference frame
    wide_ref = int(spec['wide_reference_frame'])
    if wide_ref not in (fit_set | room_set | packages):
        raise ValueError('Invalid wide reference frame')

    sift = cv2.SIFT_create(nfeatures=4500, contrastThreshold=0.01)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    need_frames = sorted(fit_set | packages | {wide_ref})
    gray_cache = {f: arch.gray(f) for f in need_frames}
    kp_cache = {f: sift.detectAndCompute(gray_cache[f], None) for f in need_frames}

    records = {}
    quads_world = {}
    target_summaries = {}
    ref_centers = {}
    image_hashes = {}
    crop_hashes = {}
    pose_hashes = {}

    for side in panels:
        cfg = spec['targets'][side]
        af = int(cfg['anchor'])
        base_gray = arch.gray(af)
        mask = np.zeros_like(base_gray)
        cv2.fillConvexPoly(mask, rect(cfg['context']).astype(np.int32), 255)
        ak, ad = sift.detectAndCompute(base_gray, mask)
        dims = tuple(cfg['crop_size'])
        dest = rect((0, 0, dims[0] - 1, dims[1] - 1))
        rows = {}
        role_lookup = {int(f): role for role in ('targeted', 'wide', 'score') for f in roles[side][role]}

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
            img_sha = sha(arch.source_image(f))
            image_hashes[str(f)] = img_sha
            row = {
                'frame': f, 'role': 'fit' if f in fit_set else '', 'width_px': w_px, 'p90_px': p90,
                'inliers': int(keep.sum()), 'quad': c.tolist(), 'crop_h': ch.tolist(),
                'crop_size': list(dims), 'answer': cfg['answer'], 'bright': bool(cfg['bright']),
                'ocr': '', 'exact': '', 'reference_crop_sha256': '', 'timestamp_pos_s': times[f],
                'image_sha256': img_sha,
            }
            if f in role_lookup:
                patch = centered_crop(gray_cache[f], ch, dims)
                raw = transcript(patch, bright=bool(cfg['bright']))
                crop_path = out / f'{side}_{f:04d}.png'
                cv2.imwrite(str(crop_path), patch)
                csha = sha(crop_path)
                crop_hashes[crop_path.name] = csha
                row.update({
                    'role': role_lookup[f],
                    'ocr': raw,
                    'exact': int(raw == cfg['answer']),
                    'reference_crop_sha256': csha,
                })
            rows[f] = row

        fit_rows = [rows[f] for f in fit_frames if f in rows]
        xyz, fit_used = triangulate_fit(fit_rows, arch.poses, arch.new_k_opencv)
        quads_world[side] = xyz
        pose_path = out / f'{side}_pose.json'
        reproj = {}
        for f, r in rows.items():
            uv_p, depth = project(xyz, arch.poses[f], arch.new_k_opencv)
            if not np.all(depth > 0.1):
                continue
            err_med = float(np.median(np.linalg.norm(uv_p - np.asarray(r['quad']), axis=1)))
            r['fit_only_reproj_median_px'] = err_med
            if f in role_lookup or f in fit_used:
                reproj[f] = err_med

        write(pose_path, {
            'quad_world': xyz.tolist(),
            'triangulation_source': 'fit_only_svd',
            'fit_frames_used': fit_used,
            'median_2d_error_by_frame': {str(f): reproj[f] for f in sorted(reproj)},
        })
        pose_hashes[pose_path.name] = sha(pose_path)

        # Check wide_ref projection / visibility for left-to-right ordering
        if wide_ref in rows:
            ref_centers[side] = np.mean(rows[wide_ref]['quad'], axis=0)
        else:
            uv_ref, d_ref = project(xyz, arch.poses[wide_ref], arch.new_k_opencv)
            if not np.all(d_ref > 0.1):
                raise ValueError(f'{side} not visible in wide_reference_frame {wide_ref}')
            ref_centers[side] = np.mean(uv_ref, axis=0)

        role_info = {}
        for role in ('targeted', 'wide', 'score'):
            fs = roles[side][role]
            if len(fs) != 2 or any(f not in rows or f not in reproj for f in fs):
                raise ValueError(f'Missing pose/homography match for {side}/{role}: {fs}')
            items = [rows[f] for f in fs]
            if any(it['p90_px'] > 1.25 or reproj[it['frame']] > 3.0 or (role != 'wide' and it['exact'] != 1) for it in items):
                raise ValueError(f'Unqualified source {side}/{role}: errs={[reproj[it["frame"]] for it in items]} items={items}')
            role_info[role] = {
                'frames': fs,
                'exact': sum(it['exact'] for it in items),
                'widths_px': [round(it['width_px'], 2) for it in items],
                'timestamps_s': [round(it['timestamp_pos_s'], 6) for it in items],
                'archive_seconds': float(max(it['timestamp_pos_s'] for it in items) - min(it['timestamp_pos_s'] for it in items))
                if role in ('targeted', 'wide') else None,
                'fit_only_reproj_median_px': {str(f): round(reproj[f], 3) for f in fs},
            }
        if not (min(rows[f]['width_px'] for f in roles[side]['targeted']) >
                1.10 * max(rows[f]['width_px'] for f in roles[side]['wide'])):
            raise ValueError(f'Insufficient sampling separation on {side}')
        for role in ('targeted', 'wide'):
            span = role_info[role]['archive_seconds']
            if not (0.0 < span <= 4.0):
                raise ValueError(f'Capture window out of budget on {side}/{role}: {span}')

        fit_errs = [reproj[f] for f in fit_used]
        if max(fit_errs) > 3.0:
            raise ValueError(f'Fit-only SVD error too large on {side}: {max(fit_errs)}')
        records[side] = [rows[f] for f in sorted(rows)]
        csv_rows(out / f'{side}.csv', [
            {k: v for k, v in r.items() if k not in ('quad', 'crop_h', 'crop_size')}
            for r in records[side] if r['role'] in ('targeted', 'wide', 'score') or r['frame'] in fit_used
        ])
        w_world = float(np.linalg.norm(xyz[1] - xyz[0]))
        h_world = float(np.linalg.norm(xyz[3] - xyz[0]))
        target_summaries[side] = {
            'qualified': True,
            'answer': cfg['answer'],
            'bright': bool(cfg['bright']),
            'fit_visible_frames': len(fit_rows),
            'fit_svd_frames': fit_used,
            'fit_svd_max_reproj_px': round(max(fit_errs), 4),
            'quad_world_size_units': [round(w_world, 5), round(h_world, 5)],
            'quad_world_size_m': [round(w_world * metric_scale['meters_per_colmap_unit'], 5),
                                  round(h_world * metric_scale['meters_per_colmap_unit'], 5)],
            'roles': role_info,
        }
        print(f"{spec['room_slug']}/{side}: fit_obs={len(fit_rows)}, svd_max={max(fit_errs):.3f}px, "
              f"targeted={role_info['targeted']['archive_seconds']:.3f}s (ex={role_info['targeted']['exact']}/2), "
              f"wide={role_info['wide']['archive_seconds']:.3f}s (ex={role_info['wide']['exact']}/2), "
              f"score_ex={role_info['score']['exact']}/2", flush=True)

    # Check physically leftmost target first in frozen wide reference image
    u0, v0 = ref_centers[panels[0]]
    u1, v1 = ref_centers[panels[1]]
    if not (u0 < u1 - 1.0 or (abs(u0 - u1) <= 1.0 and v0 < v1)):
        raise ValueError(f'Panel order {panels} violates left-to-right rule in wide ref {wide_ref}: {(u0,v0)} vs {(u1,v1)}')

    # Include room images in image_hashes
    for f in room_frames:
        image_hashes[str(f)] = sha(arch.source_image(f))

    screen_path = out / 'screen.json'
    write(screen_path, records)
    capture_map = {}
    for side in panels:
        for role in ('targeted', 'wide'):
            fs = roles[side][role]
            capture_map[f'{side}_{role}'] = {
                'archive_seconds': target_summaries[side]['roles'][role]['archive_seconds'],
                'frames': [dict(frame=f, timestamp_pos_s=times[f], video_frame_index=v_idx[f]) for f in fs],
            }

    separation_m = float(np.linalg.norm(quads_world[panels[0]].mean(0) - quads_world[panels[1]].mean(0)) * metric_scale['meters_per_colmap_unit'])
    source_sha = {
        str(vts_path): sha(vts_path),
        str(arch.ns / 'transforms.json'): sha(arch.ns / 'transforms.json'),
        str(spec_path): sha(spec_path),
        **{str(arch.ns / f'colmap/sparse/0/{fn}'): sha(arch.ns / f'colmap/sparse/0/{fn}') for fn in ('cameras.bin', 'images.bin', 'points3D.bin')},
    }
    decision = {
        'scene': scene,
        'room_slug': spec['room_slug'],
        'dataset': f'DL3DV-Closeup/{spec["room_slug"]}',
        'qualified': True,
        'issues': [],
        'roles_frozen': True,
        'panels': panels,
        'wide_reference_frame': wide_ref,
        'wide_reference_centers_px': {p: ref_centers[p].tolist() for p in panels},
        'target_center_separation_m': round(separation_m, 4),
        'metric_scale': metric_scale,
        'undistorted_size': list(SIZE),
        'new_k_opencv': arch.new_k_opencv.tolist(),
        'applied_transform': arch.applied.tolist(),
        'roles': roles,
        'capture': capture_map,
        'fit': fit_frames,
        'room': room_frames,
        'excluded_close_windows': spec.get('excluded_close_windows', []),
        'unused_frames': sorted(close_set),
        'strict_fit_colmap_points3d_err_le_2': len(pt_ids),
        'fit_only_point_ids': pt_ids.tolist(),
        'targets': target_summaries,
        'frozen_candidate_sha256': sha(CANDIDATE_MODEL),
        'screen_script_sha256': sha(Path(__file__)),
        'video_timestamps_sha256': sha(vts_path),
        'video_sha256': video_sha,
        'screen_sha256': sha(screen_path),
        'source_sha256': source_sha,
        'image_sha256': image_hashes,
        'artifact_sha256': {'screen.json': sha(screen_path), **crop_hashes, **pose_hashes},
    }
    write(out / 'decision.json', decision)
    write(out / 'verification.json', {
        'sha256': {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'verification.json'}
    })
    print(f'Qualified {spec["room_slug"]} ({scene[:12]}): {len(pt_ids)} fit pts, '
          f'scale={metric_scale["meters_per_colmap_unit"]:.5f} m/u (diff={metric_scale["relative_axis_disagreement"]:.2%})', flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    screen(args.spec, args.output)
