"""Measure Stage 5 features from initial-fit RGB and pre-action Gaussian states."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from gsplat.cuda._wrapper import rasterize_top_contributing_gaussian_ids
from iphone_rescan_alignment import NativeFrames
from register_split_or_rescan_stage2 import project
from run_split_or_rescan_stage3 import f32, render
from stray_painter import camera_arrays


ROOT = Path('results/split_or_rescan')
STAGE1 = ROOT / 'stage1_20261130'
LEGACY_BOOTH = ROOT / 'stage4_booth_20261130'
TOMBS_INPUT = ROOT / 'stage4_tombs_candidate_20261130'
TOMBS = ROOT / 'stage4_tombs_paired_20261130'
GALLERY = ROOT / 'stage4_joint_room_20261130'
BOOTH = ROOT / 'stage4_booth_joint_20261130'
SEEDS = (43, 71, 101)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def specs():
    old = read(STAGE1 / 'initial_inputs.json')
    tomb = read(TOMBS_INPUT / 'gate.json')
    gallery = read(GALLERY / 'preparation.json')['panels']
    booth = read(BOOTH / 'input_freeze.json')['panels']
    yield ('isolated', 'booth', 'left_body', STAGE1, LEGACY_BOOTH,
           old['board']['plane_corners_world_m'],
           [r['frame_id'] for r in old['fit_frames'] if 'target_mask' in r], 'board_proxy')
    yield ('isolated', 'gallery', 'tombs', TOMBS_INPUT, TOMBS,
           tomb['title_world'], tomb['qualified_fit_frames'], 'detail')
    for name, panel in gallery.items():
        yield ('joint_gallery', 'gallery', name, GALLERY, GALLERY,
               panel['title_world'], panel['fit'], 'detail')
    for side, panel in booth.items():
        yield ('booth_reserved', 'booth', f'{side}_body', BOOTH, BOOTH,
               panel['quads_world']['line'], panel['roles']['fit'], 'detail')


def prefix(run, seed):
    folder = run / f'seed{seed}'
    if run == BOOTH:
        path = folder / 'reserved/state.pt'
        expected = read(folder / 'reserved/receipt.json')['state_sha256']
    elif run == LEGACY_BOOTH and seed == 43:
        probe = ROOT / 'stage3_cap_probe_20261130'
        path = probe / 'before_first_refinement.pt'
        expected = read(probe / 'summary.json')['pre_event_sha256']
    else:
        receipt = read(folder / 'prefix.json')
        path = Path(receipt.get('checkpoint', folder / 'before_event.pt'))
        expected = receipt['checkpoint_sha256']
    if digest(path) != expected:
        raise ValueError(f'Pre-action checkpoint changed: {path}')
    return folder, path, expected


def select_views(quad, frames, views, intrinsics, positions, size):
    candidates = []
    k = intrinsics.copy()
    k[:, :2, 2] -= .5
    near, far = 3, np.asarray(size) - 4
    for frame in frames:
        uv, z = project(quad, views[frame, :3], k[frame])
        if (z > .05).all() and (uv >= near).all() and (uv <= far).all():
            width = np.linalg.norm(uv[[1, 2]] - uv[[0, 3]], axis=1).mean()
            ray = positions[frame] - quad.mean(axis=0)
            candidates.append((float(width), frame, uv, ray / np.linalg.norm(ray)))
    directions = []
    for view in sorted(candidates, key=lambda item: (-item[0], item[1])):
        if all(view[3] @ prior[3] < np.cos(np.deg2rad(10)) for prior in directions):
            directions.append(view)
    return candidates, directions


def stroke_signal(rgb, mask):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    valid = gray[mask]
    contrast = (np.percentile(valid, 90) - np.percentile(valid, 10)) / 255
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / (8 * 255))
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / (8 * 255))
    mag = np.hypot(gx, gy)
    upper = float(np.percentile(mag[mask], 90))
    if contrast < .04 or upper < .01:
        return gx, gy, mag, upper, None
    threshold, _ = cv2.threshold(valid, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark = gray <= threshold
    stroke = (dark if dark[mask].mean() <= .5 else ~dark) & mask
    distances = cv2.distanceTransform(stroke.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    centers = (distances > 0) & (distances >= cv2.dilate(distances, np.ones((3, 3), np.uint8)))
    if centers.sum() < 8:
        return gx, gy, mag, upper, None
    return gx, gy, mag, upper, float(np.median(np.maximum(1, 2 * distances[centers] - 1)))


def foreground_share(meta, pose, k, size, mask, quad):
    """Fraction of sampled compositing weight in front of the annotated plane."""
    if not len(meta['gaussian_ids']):
        return None
    points = np.asarray(quad) @ pose[:3, :3].T + pose[:3, 3]
    normal = np.cross(points[1] - points[0], points[3] - points[0])
    if np.linalg.norm(normal) < 1e-9:
        return None
    y, x = np.argwhere(mask)[np.linspace(0, mask.sum() - 1, min(mask.sum(), 1024), dtype=int)].T
    rays = np.column_stack((x + .5, y + .5, np.ones(len(x)))) @ np.linalg.inv(k).T
    denominator = rays @ normal
    plane_z = np.divide(points[0] @ normal, denominator, out=np.zeros(len(x)),
                        where=np.abs(denominator) > 1e-9)
    ids, weights = rasterize_top_contributing_gaussian_ids(
        means2d=meta['means2d'], conics=meta['conics'], opacities=meta['opacities'],
        tile_offsets=meta['isect_offsets'], flatten_ids=meta['flatten_ids'],
        image_width=size[0], image_height=size[1], tile_size=meta['tile_size'], num_depth_samples=8,
    )
    packed = ids[0, y, x].long()
    contribution = weights[0, y, x].cpu().numpy()
    depths = meta['depths'][packed.clamp_min(0)].cpu().numpy()
    valid = (packed.cpu().numpy() >= 0) & (plane_z[:, None] > .05)
    total = contribution[valid].sum()
    if total <= 0:
        return None
    # Relative 2.5% margin scales occlusion detection across 0.5 m indoor and 4 m outdoor targets.
    foreground = depths < plane_z[:, None] * .975
    return float(contribution[valid & foreground].sum() / total)


@torch.no_grad()
def measure_view(params, pose, matrix, rgb, pixels, grad, quad=None):
    native_h, native_w = rgb.shape[:2]
    factor = min(1., 960 / max(native_w, native_h))
    # Window the native ROI after scaling the calibrated full camera.
    resized = (round(native_w * factor), round(native_h * factor))
    scale = np.array(resized) / (native_w, native_h)
    scaled = (pixels + .5) * scale - .5
    x0, y0 = np.maximum(np.floor(scaled.min(axis=0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(scaled.max(axis=0)).astype(int) + 3, resized)
    patch = cv2.resize(rgb, resized, interpolation=cv2.INTER_AREA)[y0:y1, x0:x1]
    mask = np.zeros(patch.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(scaled - (x0, y0)).astype(np.int32), 1)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
    if mask.sum() < 60:
        return None
    k = matrix.copy()
    k[:2] *= scale[:, None]
    k[:2, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    pred, _, meta = render(params, f32(pose), f32(k), size)
    residual = float(np.abs(pred[0].clamp(0, 1).cpu().numpy()[mask] - patch[mask] / 255).mean())
    gx, gy, magnitude, sharpness, stroke = stroke_signal(patch, mask)
    row = dict(residual=residual, sharpness=sharpness, stroke_px=stroke, footprint_over_stroke=None,
               large_weight_share=None, absgrad=None)
    if quad is not None:
        row['foreground_weight_share'] = foreground_share(meta, pose, k, size, mask, quad)
    if stroke is None or not len(meta['gaussian_ids']):
        return row
    edges = np.argwhere(mask & (magnitude >= max(sharpness, .01)))
    if not len(edges):
        return row
    y, x = edges[np.linspace(0, len(edges) - 1, min(len(edges), 1024), dtype=int)].T
    ids, weights = rasterize_top_contributing_gaussian_ids(
        means2d=meta['means2d'], conics=meta['conics'], opacities=meta['opacities'],
        tile_offsets=meta['isect_offsets'], flatten_ids=meta['flatten_ids'],
        image_width=x1 - x0, image_height=y1 - y0, tile_size=meta['tile_size'], num_depth_samples=8,
    )
    packed = ids[0, y, x].long().cpu().numpy()
    weights = weights[0, y, x].cpu().numpy()
    selected = packed.clip(min=0)
    a, b, c = meta['conics'].cpu().numpy()[selected].transpose(2, 0, 1)
    det = a * c - b * b
    nx = (gx[y, x] / magnitude[y, x])[:, None]
    ny = (gy[y, x] / magnitude[y, x])[:, None]
    # Invert the rasterizer's projected conic, including its antialiasing floor.
    sigma = np.sqrt(np.maximum(0., (c * nx**2 - 2 * b * nx * ny + a * ny**2) / np.maximum(det, 1e-12)))
    valid = (packed >= 0) & (det > 0) & (weights > 0)
    weight = weights[valid]
    if not weight.size:
        return row
    ratio = sigma[valid] / stroke
    row['footprint_over_stroke'] = float(np.average(ratio, weights=weight))
    row['large_weight_share'] = float(weight[ratio > 1].sum() / weight.sum())
    if grad is not None:
        parents = meta['gaussian_ids'].cpu().numpy()[selected[valid]]
        row['absgrad'] = float(np.average(grad[parents], weights=weight))
    return row


def avg(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    rows, assets = [], {}
    for recipe, session, artifact, source, run, quad, frames, scope in specs():
        audit = source / 'dataset_audit'
        camera_path = source / 'geometry/camera_split.npz'
        for path in [camera_path, audit / 'preflight.json', audit / 'native_rgb_frames.json']:
            assets[path.as_posix()] = digest(path)
        size = tuple(read(audit / 'preflight.json')['native_rgb_size'])
        images = NativeFrames(audit, size)
        with np.load(camera_path) as camera:
            if not set(frames).issubset(camera['fit']) or set(frames).intersection(camera['heldout']):
                raise ValueError(f'Features require initial-fit frames: {recipe}/{artifact}')
            views, ks, _ = (tensor.cpu().numpy() for tensor in camera_arrays(camera, size))
            candidates, distinct = select_views(np.asarray(quad), frames, views, ks, camera['positions_m'], size)
        chosen = (distinct + [view for view in sorted(candidates, key=lambda v: (-v[0], v[1]))
                              if view[1] not in {item[1] for item in distinct}])[:6]
        input_images = {frame: images[frame] for _, frame, _, _ in chosen}
        rgb_hashes = {str(frame): hashlib.sha256(rgb.tobytes()).hexdigest() for frame, rgb in input_images.items()}
        for seed in SEEDS:
            timer = time.perf_counter()
            folder, path, state_hash = prefix(run, seed)
            assets[path.as_posix()] = state_hash
            packet = torch.load(path, map_location='cpu', weights_only=True)
            params = {key: val.cuda() for key, val in packet['params'].items()}
            state = packet.get('strategy', {})
            grad = (state['grad2d'] / state['count'].clamp_min(1)).numpy() if state.get('grad2d') is not None else None
            slots = None
            allocation_path = folder / 'allocation.npz'
            if allocation_path.exists():
                with np.load(allocation_path) as allocation:
                    key = f'{artifact}_pool8' if run == GALLERY else 'pool'
                    if key in allocation.files:
                        slots = len(allocation[key]) / max(1, len(allocation['eligible']))
                        assets[allocation_path.as_posix()] = digest(allocation_path)
            measurements = []
            for width, frame, pixels, _ in chosen:
                result = measure_view(params, views[frame], ks[frame], input_images[frame], pixels, grad, quad)
                if result is not None:
                    measurements.append(dict(frame=frame, native_width=width, **result))
            rows.append({
                'recipe': recipe, 'session': session, 'artifact': artifact, 'seed': seed, 'roi': scope,
                'best_width_fraction': max((v[0] for v in candidates), default=0.) / size[0],
                'visible_directions': len(distinct), 'sharpness': avg(measurements, 'sharpness'),
                'stroke_px': avg(measurements, 'stroke_px'), 'residual': avg(measurements, 'residual'),
                'footprint_over_stroke': avg(measurements, 'footprint_over_stroke'),
                'large_weight_share': avg(measurements, 'large_weight_share'),
                'foreground_weight_share': avg(measurements, 'foreground_weight_share'),
                'absgrad': avg(measurements, 'absgrad'), 'eligible_share': slots,
                'initial_candidate_frames': len(frames), 'geometrically_visible_frames': len(candidates),
                'per_view': measurements, 'initial_rgb_sha256': rgb_hashes, 'checkpoint_sha256': state_hash,
                'feature_seconds': time.perf_counter() - timer,
            })
            print(f'{recipe}/{artifact}/{seed}: {len(measurements)} initial views', flush=True)
    for path in (STAGE1 / 'initial_inputs.json', TOMBS_INPUT / 'gate.json', GALLERY / 'preparation.json', BOOTH / 'input_freeze.json'):
        assets[path.as_posix()] = digest(path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        'features': rows, 'input_sha256': assets, 'extractor_sha256': digest(Path(__file__)),
        'seconds': time.perf_counter() - started, 'gpu': torch.cuda.get_device_name(),
        'torch': torch.__version__, 'opencv': cv2.__version__,
    }, allow_nan=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
