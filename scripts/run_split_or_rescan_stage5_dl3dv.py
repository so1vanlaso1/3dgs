"""Replay the five Stage 5 arms on two timed targets in DL3DV-Closeup Bookstores."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pycolmap
import torch
from gsplat.rendering import rasterization
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import measure_split_or_rescan_stage5_features as features
import run_split_or_rescan_stage5_matrix as matrix
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_booth_text_freeze import schedule_events
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, f32, optimizers_for, render, restore, save_state, update
from score_split_or_rescan_stage2 import centered_crop, cer
from score_split_or_rescan_stage3 import crop_score, psnr, room_mask
from screen_split_or_rescan_stage5_dl3dv import (
    CLOSE_WINDOWS, DATA, NS, OUT as SCREEN, ROLES, ROOM_WIDE, SIZE, TARGETS,
    load_camera_model, source_image,
)
from screen_split_or_rescan_stage5_third_room import transcript


OUT = matrix.ROOT / 'stage5_dl3dv_bookstore_replay_20261202'
WARM = 1601
NAMES = tuple(ROLES)
# Bookstores world unit scale (~2.0 units per real meter; 0.234 u matches ~0.117 m text width).
WORLD_SCALE = 2.0


def mask_from_quad(quad, size, pad):
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 1)
    return cv2.dilate(mask, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) if pad else mask


def sort_fit(rng, frames, count):
    return np.concatenate([rng.permutation(frames) for _ in range((count + len(frames) - 1) // len(frames))])[:count]


class BookstoresRoom:
    def __init__(self, out):
        self.out = out
        self.screen_decision = read(SCREEN / 'decision.json')
        matrix.require(self.screen_decision.get('qualified'), 'Bookstores screen did not qualify')
        vts_path = DATA / 'video_timestamps.json'
        vts = read(vts_path)
        matrix.check_file(vts_path, self.screen_decision['video_timestamps_sha256'])
        matrix.check_file(NS / 'transforms.json', self.screen_decision['transforms_sha256'])
        matrix.check_file(SCREEN / 'screen.json', self.screen_decision['screen_sha256'])
        if not vts['strictly_increasing_match'] or sha(DATA / f"raw_video/3K/{self.screen_decision['scene']}/video.mp4") != vts['video_sha256']:
            raise ValueError('Bookstores video timestamps mismatch')
        self.times = {int(r['frame']): float(r['timestamp_pos_s']) for r in vts['frames']}

        self.k, self.map1, self.map2, self.poses, self.applied, _ = load_camera_model()
        self.pose4 = {i: np.vstack((p, [0.0, 0.0, 0.0, 1.0])) for i, p in self.poses.items()}
        self.view_t = {i: f32(p) for i, p in self.pose4.items()}
        self.native_t = f32(self.k)
        self.size = SIZE
        self.screen = {name: {r['frame']: r for r in records} for name, records in read(SCREEN / 'screen.json').items()}

        packages = [f for side in ROLES.values() for ids in side.values() for f in ids]
        matrix.require(len(set(packages)) == len(packages), 'Photo and score roles overlap')
        self.capture_seconds = {}
        for side, roles in ROLES.items():
            for role, frames in roles.items():
                for f in frames:
                    record = self.screen[side][f]
                    matrix.check_file(source_image(f), record['image_sha256'])
                    matrix.require(record['p90_px'] <= 1.25 and (role == 'wide' or record['exact'] == 1),
                                   f'Unqualified source {side}/{role}/{f}: {record}')
            matrix.require(min(self.screen[side][i]['width_px'] for i in roles['targeted']) >
                           1.10 * max(self.screen[side][i]['width_px'] for i in roles['wide']),
                           f'Insufficient targeted sampling separation on {side}')
            for role in ('targeted', 'wide'):
                ts = [self.times[f] for f in roles[role]]
                span = max(ts) - min(ts)
                matrix.require(0.0 < span <= 4.0, f'Invalid timed capture window {side}/{role}: {span}')
                self.capture_seconds[side, role] = span

        self.room = sorted(ROOM_WIDE | {f for roles in ROLES.values() for f in roles['score']})
        self.fit = sorted(set(range(1, 376)) - CLOSE_WINDOWS - set(self.room) - set(packages))
        matrix.require(self.fit == self.screen_decision['fit_frames'] and self.room == self.screen_decision['room_frames'],
                       'Split frames differ from frozen screen decision')
        matrix.require(not (set(self.fit) & (set(self.room) | set(packages) | CLOSE_WINDOWS)),
                       'Fit frames overlap close, room, or package frames')
        self.visible = {s: [f for f in self.fit if f in self.screen[s]] for s in NAMES}
        matrix.require(all(len(frames) >= 6 for frames in self.visible.values()), 'Insufficient initial target views')

        self.quads = {side: self.triangulate(side) for side in NAMES}
        k_half = self.k.copy()
        k_half[:2, 2] -= 0.5
        self.room_masks = {f: torch.from_numpy(np.logical_and.reduce(
            [room_mask(SIZE, self.poses[f], k_half, quad) for quad in self.quads.values()])).cuda()
            for f in self.room}
        matrix.require(all(bool(m.any()) for m in self.room_masks.values()), 'Empty off-target room mask')
        self.support = {s: [((self.view_t[f], self.native_t, None, None), self.size,
                             torch.from_numpy(mask_from_quad(self.quad(s, f), SIZE, 3) > 0).cuda())
                            for f in self.fit_views(s)[:5]] for s in NAMES}
        self.images = {f: torch.from_numpy(self.rgb(f)).cuda() for f in set(self.fit) | set(self.room)}

    def rgb(self, frame):
        raw = cv2.imread(str(source_image(frame)))
        if raw is None or raw.shape[:2] != SIZE[::-1]:
            raise ValueError(f'Missing or malformed image {frame}')
        und = cv2.remap(raw, self.map1, self.map2, cv2.INTER_LINEAR)
        return cv2.cvtColor(und, cv2.COLOR_BGR2RGB)

    def quad(self, side, frame):
        return np.asarray(self.screen[side][frame]['quad'], dtype=np.float64)

    def fit_views(self, side):
        return sorted(self.visible[side], key=lambda f: -self.screen[side][f]['width_px'])

    def triangulate(self, side):
        # Strictly initial-fit wide-baseline SVD triangulation (zero close/room/package leakage).
        fit = sorted(
            [f for f in self.fit_views(side) if self.screen[side][f]['p90_px'] <= 1.25],
            key=lambda f: -self.screen[side][f]['inliers'],
        )[:16]
        matrix.require(len(fit) >= 6, f'Too few calibrated {side} fit cameras')
        k = self.k.copy()
        k[:2, 2] -= 0.5
        p = np.stack([k @ self.poses[f] for f in fit])
        uv = np.stack([self.quad(side, f) for f in fit])
        rows = uv[..., None] * p[:, None, 2:3] - p[:, None, :2]
        world = np.linalg.svd(rows.transpose(1, 0, 2, 3).reshape(4, -1, 4))[2][:, -1]
        xyz = world[:, :3] / world[:, 3:]
        xyz1 = np.column_stack((xyz, np.ones(4)))
        errors = {}
        for f in fit:
            proj = (k @ self.poses[f]) @ xyz1.T
            uv_p = (proj[:2] / proj[2:3]).T
            errors[f] = float(np.median(np.linalg.norm(uv_p - self.quad(side, f), axis=1)))
        matrix.require(max(errors.values()) <= 3.0, f'Fit-only registration fails reprojection on {side}: {errors}')
        write(self.out / f'{side}_pose.json', {
            'quad_world': xyz.tolist(), 'triangulation_source': 'fit_only_svd',
            'median_2d_error_by_frame': errors,
        })
        return xyz

    def fit_sample(self, frame):
        return self.view_t[frame], self.native_t, self.images[frame][None].float() / 255.0, None

    def photo_sample(self, side, frame):
        quad = self.quad(side, frame)
        x, y, w, h = cv2.boundingRect(quad.astype(np.float32))
        x0, y0 = max(0, x - 18), max(0, y - 18)
        x1, y1 = min(SIZE[0], x + w + 18), min(SIZE[1], y + h + 18)
        size = (x1 - x0, y1 - y0)
        k = self.k.copy()
        k[:2, 2] -= [x0, y0]
        mask = mask_from_quad(quad - [x0, y0], size, 7)
        inner = cv2.erode(mask, np.ones((11, 11), np.uint8))
        rgb = f32(self.rgb(frame)[y0:y1, x0:x1])[None] / 255.0
        return (self.view_t[frame], f32(k), rgb,
                (np.s_[:, :], torch.from_numpy(mask > 0).cuda(), torch.from_numpy(inner > 0).cuda())), size

    @torch.no_grad()
    def detail(self, folder, params, horizon):
        scores = []
        for side in NAMES:
            bright = TARGETS[side]['bright']
            for frame in ROLES[side]['score']:
                row = self.screen[side][frame]
                (pose, k, _, _), size = self.photo_sample(side, frame)
                prediction, _, _ = render(params, pose, k, size)
                g = cv2.cvtColor((prediction[0].clamp(0, 1) * 255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
                origin = (self.native_t[:2, 2] - k[:2, 2]).cpu().numpy()
                shift = np.eye(3)
                shift[:2, 2] = origin
                dims = tuple(row['crop_size'])
                patch = centered_crop(g, np.asarray(row['crop_h']) @ shift, dims)
                source = SCREEN / f'{side}_{frame:04}.png'
                matrix.check_file(source, row['reference_crop_sha256'])
                ref = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
                path = folder / f'{side}_{frame:04}.png'
                cv2.imwrite(str(path), patch)
                metrics = crop_score(path, ref, np.ones(dims[::-1], bool), row['answer'])
                raw = transcript(patch, bright=bright)
                metrics.update(ocr_raw=raw, ocr_exact=int(raw == row['answer']), cer=cer(raw, row['answer']))
                scores.append({'side': side, 'frame': frame, 'text': 'line', 'answer': row['answer'],
                               'horizon': horizon, 'reference_sha256': sha(source), 'render': str(path), **metrics})
        return scores

    @torch.no_grad()
    def room_score(self, params, folder):
        results = []
        for frame, mask in self.room_masks.items():
            pose, k, rgb, _ = self.fit_sample(frame)
            prediction, _, _ = render(params, pose, k, self.size)
            error = (prediction[0].clamp(0, 1) - rgb[0]).square().mean(dim=-1)
            results.append({'frame': frame, 'off_target_psnr_db': psnr(float(error[mask].mean())),
                            'full_view_psnr_db': psnr(float(error.mean())), 'valid_pixels': int(mask.sum())})
        return results


def initial_points(room):
    # Strictly use COLMAP points3D whose tracks only reference initial-fit frames.
    recon = pycolmap.Reconstruction(str(NS / 'colmap/sparse/0'))
    id_to_frame = {
        img_id: int(img.name.replace('frame_', '').replace('.png', ''))
        for img_id, img in recon.images.items()
    }
    fit_set = set(room.fit)
    xyz_raw, rgb_raw = [], []
    for p in recon.points3D.values():
        if p.error <= 2.0 and p.track.length() > 0 and all(id_to_frame.get(e.image_id, -1) in fit_set for e in p.track.elements):
            xyz_raw.append(p.xyz)
            rgb_raw.append(p.color)
    matrix.require(len(xyz_raw) >= 10000, f'Insufficient fit-only COLMAP 3D points: {len(xyz_raw)}')
    xyz = np.asarray(xyz_raw, dtype=np.float64) @ room.applied[:3, :3].T + room.applied[:3, 3]
    rgb = np.asarray(rgb_raw, dtype=np.float64) / 255.0
    return xyz, rgb


def warm(room, seed, folder, initial):
    folder.mkdir(exist_ok=True, parents=True)
    state = folder / 'state.pt'
    receipt = folder / 'warm.json'
    if receipt.exists():
        return matrix.check_file(state, read(receipt)['checkpoint_sha256'])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    xyz, rgb = initial
    if len(xyz) > 180000:
        pick = rng.choice(len(xyz), 180000, replace=False)
        xyz, rgb = xyz[pick], rgb[pick]
    distances, _ = cKDTree(xyz).query(xyz, k=4)
    base_scales = np.sqrt(np.mean(distances[:, 1:] ** 2, axis=1)).clip(0.0015 * WORLD_SCALE, 0.06 * WORLD_SCALE)
    count = matrix.CAP
    n_base = len(xyz)
    if n_base >= count:
        ids = rng.permutation(n_base)[:count]
        points = xyz[ids].copy()
        colors = rgb[ids].copy()
        scales = base_scales[ids].copy()
    else:
        extra = rng.choice(n_base, count - n_base, replace=True)
        jitter = rng.normal(0.0, 0.25 * base_scales[extra, None], size=(len(extra), 3))
        points = np.vstack((xyz, xyz[extra] + jitter))
        colors = np.vstack((rgb, rgb[extra]))
        dists_all, _ = cKDTree(points).query(points, k=4)
        scales = np.sqrt(np.mean(dists_all[:, 1:] ** 2, axis=1)).clip(0.0015 * WORLD_SCALE, 0.06 * WORLD_SCALE)
    params = torch.nn.ParameterDict({
        'means': f32(points),
        'scales': f32(np.repeat(np.log(scales[:, None] * 0.7), 3, axis=1)),
        'quats': f32(np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))),
        'opacities': f32(np.full(count, -1.1)),
        'sh0': f32(((colors - 0.5) / 0.28209479177387814)[:, None]),
        'shN': f32(np.zeros((count, 0, 3))),
    })
    opt = optimizers_for(params)
    sequence = sort_fit(rng, room.fit, WARM)
    events = []
    started = perf_counter()
    for i, frame in enumerate(sequence):
        events.append({'step': i, 'frame': int(frame), 'loss': update(i, params, opt, room.fit_sample(int(frame)), SIZE)})
        if (i + 1) % 400 == 0:
            print(f'Bookstores {seed} warm {i + 1}/{WARM}', flush=True)
    save_state(state, params, opt, {}, rng, WARM - 1)
    csv_rows(folder / 'warm.csv', events)
    write(receipt, {'checkpoint_sha256': sha(state), 'initial_unique_points': len(xyz),
                    'seconds': perf_counter() - started, 'gaussians': count, 'schedule_sha256': sha(folder / 'warm.csv')})
    return state


def measure(room, state, seed, params):
    # Strictly initial-fit views only (zero close/archive-anchor leakage).
    answer = []
    for side in NAMES:
        started = perf_counter()
        basis = room.quads[side].mean(axis=0)
        unique, distinct = [], []
        for frame in room.fit_views(side):
            pose = room.poses[frame]
            direction = -pose[:, :3].T @ pose[:, 3] - basis
            direction /= np.linalg.norm(direction)
            if all(direction @ prior < np.cos(np.deg2rad(10)) for prior in distinct):
                distinct.append(direction)
                unique.append(frame)
        observations = []
        hashes = {}
        chosen = (unique + [i for i in room.fit_views(side) if i not in unique])[:6]
        # Triangulate target quad strictly from the chosen fit observations only
        k_half = room.k.copy()
        k_half[:2, 2] -= 0.5
        p_mats = np.stack([k_half @ room.poses[f] for f in chosen])
        uvs = np.stack([room.quad(side, f) for f in chosen])
        eqs = uvs[..., None] * p_mats[:, None, 2:3] - p_mats[:, None, :2]
        world = np.linalg.svd(eqs.transpose(1, 0, 2, 3).reshape(4, -1, 4))[2][:, -1]
        fit_quad = world[:, :3] / world[:, 3:]
        for frame in chosen:
            image = room.images[frame].cpu().numpy()
            hashes[str(frame)] = sha(source_image(frame))
            result = features.measure_view(params, room.pose4[frame], room.k, image, room.quad(side, frame),
                                           None, fit_quad)
            if result:
                observations.append({'frame': frame, **result})
        answer.append({
            'recipe': 'matched', 'session': 'bookstore', 'artifact': side, 'seed': seed, 'roi': 'initial_fit_only',
            'best_width_fraction': max(room.screen[side][f]['width_px'] for f in room.visible[side]) / SIZE[0],
            'visible_directions': len(distinct), 'checkpoint_sha256': sha(state),
            **{key: features.avg(observations, key) for key in
               ('stroke_px', 'sharpness', 'footprint_over_stroke', 'large_weight_share', 'residual',
                'foreground_weight_share')},
            'per_view': observations, 'initial_rgb_sha256': hashes,
            'feature_seconds': perf_counter() - started,
        })
    return answer


@torch.no_grad()
def preaction_ed_shift(room, side, params, quad):
    f0 = room.fit_views(side)[0]
    cols, _, _ = rasterization(
        means=params['means'], quats=params['quats'], scales=params['scales'].exp(),
        opacities=params['opacities'].sigmoid(), colors=params['sh0'],
        viewmats=room.view_t[f0][None], Ks=room.native_t[None], width=SIZE[0], height=SIZE[1],
        sh_degree=0, packed=True, near_plane=0.05, far_plane=20.0 * WORLD_SCALE, render_mode='RGB+ED',
    )
    ed = cols[0, :, :, 3].cpu().numpy()
    ds = ed[mask_from_quad(room.quad(side, f0), SIZE, 0) > 0]
    ds = ds[ds > 0.2 * WORLD_SCALE]
    if not len(ds):
        return 0.0
    c_cam = (room.poses[f0][:3, :3] @ quad.mean(0) + room.poses[f0][:3, 3])[2]
    return float(np.clip(c_cam - float(np.median(ds)), 0.0, 0.05 * WORLD_SCALE))


def build_slab(room, side, means0, scales0, ed_shift=0.0):
    quad = room.quads[side]
    c = quad.mean(0)
    u = quad[1] - quad[0]; w = np.linalg.norm(u); u /= w
    v = quad[3] - quad[0]; h = np.linalg.norm(v); v /= h
    n = np.cross(u, v); n /= np.linalg.norm(n); v = np.cross(n, u)
    f0 = room.fit_views(side)[0]
    cam_pos = np.linalg.inv(room.view_t[f0].cpu().numpy())[:3, 3]
    if np.dot(cam_pos - c, n) < 0:
        n = -n; v = np.cross(n, u)
    R = np.column_stack((u, v, n)); q_wxyz = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
    nx = max(16, int(round(np.sqrt(1350 * (w / max(h, 1e-4))))))
    ny = max(8, 1350 // nx)
    us = np.linspace(-0.5 - 0.22, 0.5 + 0.22, nx) * w
    vs = np.linspace(-0.5 - 0.22, 0.5 + 0.22, ny) * h
    gu, gv = np.meshgrid(us, vs)
    pts = c + ed_shift * n + gu[..., None] * u + gv[..., None] * v
    dx = (w * (1 + 2 * 0.22)) / max(1, nx - 1); dy = (h * (1 + 2 * 0.22)) / max(1, ny - 1)
    scales = np.tile([0.6 * dx, 0.6 * dy, 0.0008 * WORLD_SCALE], (nx * ny, 1))
    rel = means0 - c; ru, rv, rn = rel @ u, rel @ v, rel @ n
    sup = np.flatnonzero(
        (np.abs(ru) <= 0.5 * w * 1.22)
        & (np.abs(rv) <= np.maximum(0.5 * h * 1.5, 0.5 * h * 1.22))
        & (rn >= -0.12 * WORLD_SCALE)
        & (rn <= 0.45 * WORLD_SCALE)
        & (scales0 <= 0.35 * WORLD_SCALE)
    )
    return f32(pts.reshape(-1, 3)), f32(np.log(scales)), f32(np.tile(q_wxyz, (nx * ny, 1))), sup


@torch.no_grad()
def lock_slab(params, pool, suppression, points, log_scales, quats):
    params['opacities'][suppression] = -8.0
    params['means'][pool] = points
    params['scales'][pool] = log_scales
    params['quats'][pool] = quats


def photo_update(step, params, opt, sample, size, frozen_rows):
    with torch.no_grad():
        saved = [(tensor, tensor[frozen_rows].clone()) for key, value in params.items()
                 for tensor in (value, opt[key].state[value]['exp_avg'], opt[key].state[value]['exp_avg_sq'])
                 if value.numel()]
    loss = update(step, params, opt, sample, size)
    with torch.no_grad():
        for tensor, rows in saved:
            tensor[frozen_rows] = rows
    return loss


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    room = BookstoresRoom(out)
    protocol = {
        **matrix.PROTOCOL,
        'cases': list(matrix.CASES),
        'panels': list(NAMES),
        'seeds': list(matrix.SEEDS),
        'roles': ROLES,
        'fit': room.fit,
        'room': room.room,
        'size': list(SIZE),
        'warm': WARM,
        'world_scale_units_per_meter': WORLD_SCALE,
        'capture_seconds': {f'{s}_{r}': t for (s, r), t in room.capture_seconds.items()},
        'capture_budget_verified': True,
        'development_only': False,
        'photo_recipe': (
            f'front suppression [-0.12,0.45]*{WORLD_SCALE} (scale <= 0.35*{WORLD_SCALE}), '
            f'pre-action ED slab shift (<= 0.05*{WORLD_SCALE}), '
            f'protect scales > 0.25*{WORLD_SCALE} beyond 0.75*{WORLD_SCALE} or > 1.0*{WORLD_SCALE}'
        ),
        'video_timestamps_sha256': sha(DATA / 'video_timestamps.json'),
        'transforms_sha256': sha(NS / 'transforms.json'),
        'screen_sha256': sha(SCREEN / 'screen.json'),
        'screen_decision_sha256': sha(SCREEN / 'decision.json'),
        'runner_sha256': sha(Path(__file__)),
    }
    freeze(out / 'protocol.json', protocol)
    initial = initial_points(room)
    photo = {(side, frame): room.photo_sample(side, frame) for side, roles in ROLES.items()
             for role in ('targeted', 'wide') for frame in roles[role]}
    for seed in matrix.SEEDS:
        root = out / f'seed{seed}'
        state = warm(room, seed, root, initial)
        digest = sha(state)
        rng = np.random.default_rng(seed + 500)
        ordered = sort_fit(rng, room.fit, 1100).tolist()
        schedule = {'core': ordered[:1000], 'extra': ordered[1000:]}
        freeze(root / 'schedule.json', schedule)
        p, opt, _ = restore(state, rng)
        write(root / 'features.json', measure(room, state, seed, p))
        donor_rank = (p['opacities'].sigmoid() * p['scales'].exp().amax(dim=1).square()).detach().cpu().numpy().argsort()
        parents = {side: matrix.rank_parents(p, room.support[side], np.ones(matrix.CAP, bool), matrix.SPLITS)
                   for side in NAMES}
        donors = {side: donor_rank[~np.isin(donor_rank, rows)][:matrix.SPLITS] for side, rows in parents.items()}
        means = p['means'].detach().cpu().numpy()
        scales = p['scales'].exp().amax(1).detach().cpu().numpy()
        slabs = {side: build_slab(room, side, means, scales, preaction_ed_shift(room, side, p, room.quads[side])) for side in NAMES}
        del p, opt
        for case in matrix.CASES:
            arm = root / case
            done = arm / 'receipt.json'
            if done.exists():
                continue
            arm.mkdir(exist_ok=True)
            side = NAMES[0] if case[1] == 'A' else NAMES[1]
            action = case[NAMES.index(side)]
            role_key = 'wide' if action == 'E' else 'targeted'
            frames = ROLES[side][role_key] if action in 'CDE' else []
            capture_s = room.capture_seconds[side, role_key] if action in 'CDE' else 0.0
            started = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            params, opt, _ = restore(state, rng)
            split = action in 'BD'
            if split:
                matrix.install_split(params, opt, parents[side], donors[side])
            if frames:
                points, logs, quats, suppression = slabs[side]
                split_rows = np.r_[parents[side], donors[side]]
                suppression = suppression[~np.isin(suppression, split_rows)]
                excluded = np.r_[suppression, split_rows]
                pool_ids = donor_rank[~np.isin(donor_rank, excluded)][:len(points)]
                matrix.require(len(pool_ids) == len(points), 'Insufficient slab donor rows')
                pool = torch.as_tensor(pool_ids, device='cuda')
                dist = np.linalg.norm(means - room.quads[side].mean(0), axis=1)
                frozen_rows = torch.as_tensor(
                    np.flatnonzero(
                        (((scales > 0.25 * WORLD_SCALE) & (dist > 0.75 * WORLD_SCALE)) | (scales > 1.0 * WORLD_SCALE))
                        & ~np.isin(np.arange(matrix.CAP), pool_ids)
                    ),
                    device='cuda',
                )
                lock_slab(params, pool, suppression, points, logs, quats)
                with torch.no_grad():
                    params['opacities'][pool] = -0.2
                    params['sh0'][pool] = 0.0
            events = []
            for step, (role, frame) in enumerate(schedule_events(schedule, frames, matrix.PROTOCOL), WARM):
                sample, size = photo[side, frame] if role == 'extra_targeted' else (room.fit_sample(frame), SIZE)
                loss = (photo_update(step, params, opt, sample, size, frozen_rows) if role == 'extra_targeted'
                        else update(step, params, opt, sample, size))
                if frames:
                    lock_slab(params, pool, suppression, points, logs, quats)
                events.append({'step': step, 'role': role, 'frame': frame, 'loss': loss})
            matrix.verify_timeline(events, schedule, frames, WARM)
            matrix.require(np.isfinite([e['loss'] for e in events]).all(), 'Nonfinite replay')
            elapsed = perf_counter() - started
            charged = elapsed + capture_s
            csv_rows(arm / 'updates.csv', events)
            torch.save({key: value.detach().cpu() for key, value in params.items()}, arm / 'model.pt')
            matrix.score_endpoint(arm, room, params)
            write(done, {
                'seed': seed, 'case': case, 'start_sha256': digest, 'gaussians': matrix.CAP, 'frames': frames,
                'capture': {'archive_seconds': capture_s, 'source': 'dl3dv video.mp4 packet pts_time'},
                'photo_slab_rows': pool_ids.tolist() if frames else [],
                'suppressed_rows': suppression.tolist() if frames else [],
                'charged_seconds': charged, 'replay_seconds': elapsed,
                'split': {'parent_ids': parents[side].tolist(), 'donor_ids': donors[side].tolist()} if split else {},
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'sha256': {p.name: sha(p) for p in arm.iterdir() if p.is_file()},
            })
            print(f'Bookstores {seed}/{case}: {charged:.1f} s', flush=True)
            del params, opt
    write(out / 'features.json', [row for seed in matrix.SEEDS for row in read(out / f'seed{seed}/features.json')])
    matrix.aggregate(out, NAMES)
    all_files = {p.relative_to(out).as_posix(): sha(p)
                 for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'verification.json'}
    write(out / 'verification.json', {'branches': len(matrix.SEEDS) * len(matrix.CASES), 'sha256': all_files})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.preflight:
        args.output.mkdir(parents=True, exist_ok=True)
        room = BookstoresRoom(args.output)
        pts, _ = initial_points(room)
        print('Room views:', len(room.room), 'Fit views:', len(room.fit),
              'Fit label views:', {k: len(v) for k, v in room.visible.items()},
              'Strict fit COLMAP pts:', len(pts), flush=True)
    else:
        run(args.output)
