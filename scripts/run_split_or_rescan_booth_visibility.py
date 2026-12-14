"""Locate right body contrast loss in the saved frame 939 initialization."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

import run_split_or_rescan_booth_plane_init as uniform
from gsplat import rasterization
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, load_png, render_state
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_booth_projection import corners, geometry, warp_crop
from score_split_or_rescan_stage2 import centered_crop
from score_split_or_rescan_stage3 import crop_score, image, read_csv

OUTPUT = uniform.OUTPUT.with_name('stage4_booth_right_visibility_20261201')
MIN_FRONT_M = .002
MODES = ('isolated', 'full', 'foreground_suppressed')


def foreground_ids(meta, quad, params, pose, center, normal, reserved):
    ids = meta['gaussian_ids'].cpu().numpy()
    xy = meta['means2d'].cpu().numpy()
    radii = meta['radii'].cpu().numpy()
    # The expanded polygon covers the rectification's bilinear sampling neighbors.
    low, high = quad.min(axis=0) - 1, quad.max(axis=0) + 1
    overlap = ((xy + radii >= low) & (xy - radii <= high)).all(axis=1)
    indices = np.flatnonzero(overlap & ~np.isin(ids, reserved))
    origin = -pose[:, 3] @ pose[:, :3]
    facing = normal * np.sign((origin - center) @ normal)
    signed = (params['means'][ids[indices]].cpu().numpy() - center) @ facing
    selected = []
    for idx in indices[signed > MIN_FRONT_M]:
        x, y = xy[idx]
        rx, ry = radii[idx] + 1
        bounds = np.array([[x-rx, y-ry], [x+rx, y-ry], [x+rx, y+ry], [x-rx, y+ry]], np.float32)
        if cv2.intersectConvexConvex(quad.astype(np.float32), bounds)[0] > 0:
            selected.append(int(ids[idx]))
    return sorted(selected)


def render_signals(state, view, k, size, background=None):
    return rasterization(*state, view[None], k[None], *size, packed=True,
                         near_plane=.05, far_plane=20., backgrounds=background)


def patches(rendered, alpha, crop_h, size):
    pixels = rendered[0].cpu().numpy()
    rgb = np.round(np.clip(pixels[..., :3], 0, 1)*255).astype(np.uint8)
    return (centered_crop(rgb, crop_h, size),
            centered_crop(alpha[0, ..., 0].cpu().numpy(), crop_h, size),
            centered_crop(pixels[..., 3], crop_h, size))


def source_projection(source, target, quad, crop_h, size, image_size, rgb):
    center = quad.mean(axis=0)
    _, _, basis = np.linalg.svd(quad - center, full_matrices=False)
    normal = basis[2]
    h, pixels, _, _ = geometry(source, target, center, basis[:2].T, normal, crop_h, size, image_size)
    channels = [warp_crop(channel, h, crop_h, size, pixels, native=True) for channel in cv2.split(rgb)]
    require(all(support.all() for _, support in channels), 'Incomplete source coverage')
    patch = cv2.merge([channel for channel, _ in channels])
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    # Sample the bright panel stock from frame 939, with no held-out exposure fitting.
    light = gray >= np.percentile(gray, 80)
    background = np.median(patch[light], axis=0)
    local_background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    stroke = (local_background.astype(float) - gray >= 12)
    require(stroke.any() and light.any(), 'Missing source stroke or blank sample')
    return patch, background, stroke, light, center, normal, pixels


def write_rgb(path, rgb):
    image(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def row_score(folder, mode, rgb, reference, ref, stroke, blank):
    path = folder/f'{mode}_gray.png'
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    image(path, gray)
    write_rgb(folder/f'{mode}_rgb.png', rgb)
    return {'mode': mode, 'stroke_contrast_8bit': float(gray[blank].mean() - gray[stroke].mean()),
            **crop_score(path, reference, np.ones_like(reference, bool), ref['answer'])}


def contact_sheet(seeds, frames):
    modes = ('frame939', *MODES)
    cell_w, cell_h = 370, 88
    canvas = Image.new('RGB', (len(modes)*cell_w, 35+len(seeds)*len(frames)*cell_h), '#f5f4ef')
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(('Frame 939 projected', 'Isolated body', 'Full booth', 'Foreground suppressed')):
        draw.text((col*cell_w+10, 10), label, fill='#141414')
    for row, (seed, frame) in enumerate((s, f) for s in seeds for f in frames):
        top = 34+row*cell_h
        draw.text((10, top), f'Seed {seed}, view {frame}', fill='#141414')
        for col, mode in enumerate(modes):
            with Image.open(OUTPUT/f'seed{seed}'/str(frame)/f'{mode}_rgb.png') as crop:
                crop.thumbnail((cell_w-20, cell_h-22))
                canvas.paste(crop, (col*cell_w+10, top+19))
    canvas.save(OUTPUT/'right_body_comparison.png')


@torch.no_grad()
def main():
    cv2.setNumThreads(2)
    OUTPUT.mkdir(exist_ok=True)
    previous = uniform.previous
    verified = previous.check_record(uniform.OUTPUT)
    previous.OUTPUT = uniform.tight.OUTPUT = OUTPUT
    _, _, _, booth, _, protocol = previous.prepare()
    seeds, cap = protocol['seeds'], protocol['gaussians']
    panel = booth.setup['right']
    frames = panel['roles']['score']
    source = panel['cameras']['targeted'][str(uniform.FRAME)]
    rgb = cv2.cvtColor(load_png(source['image'], source['rgb_sha256'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    quad = booth.regions['right']['line']
    freeze(OUTPUT/'visibility_protocol.json', {
        'runner_sha256': sha(Path(__file__)), 'baseline_verification': sha(uniform.OUTPUT/'verification.json'),
        'seeds': seeds, 'held_out': frames, 'updates': 0, 'gaussian_cap': cap, 'source_frame': uniform.FRAME,
        'source_sha256': source['rgb_sha256'], 'modes': list(MODES), 'foreground_min_center_distance_m': MIN_FRONT_M,
        'foreground_screen': 'camera-facing signed distance and projected footprint bounds intersect frozen crop',
        'background': 'isolated only, median RGB of brightest 20 percent of frame 939 projected crop',
        'stroke_mask': 'local bright envelope minus projected frame 939 grayscale, threshold 12 levels',
        'suppression': 'per-view zero opacity, excludes left and right reserved rows, never saved to checkpoint',
    })
    results, source_checks, suppressions = [], {}, {}
    for seed in seeds:
        base = uniform.OUTPUT/f'seed{seed}'
        receipt_path = base/'receipt.json'
        require(sha(receipt_path) == verified['sha256'][f'seed{seed}/receipt.json'], 'Changed receipt')
        receipt = read(receipt_path)
        model = base/'initialized/model.pt'
        recorded = {Path(name).as_posix(): digest for name, digest in receipt['artifacts'].items()}
        require(sha(model) == recorded['initialized/model.pt'], 'Changed checkpoint')
        detail_path = base/'initialized/detail.csv'
        require(sha(detail_path) == recorded['initialized/detail.csv'], 'Changed baseline scores')
        reference_digests = {int(row['frame']): row['render_sha256'] for row in read_csv(detail_path)
                             if row['side'] == 'right' and row['text'] == 'line'}
        params = {key:value.cuda() for key, value in torch.load(model, map_location='cpu', weights_only=True).items()}
        with np.load(uniform.tight.source_paths(seed)['allocation']) as allocation:
            reserved = np.r_[allocation['left'], allocation['right']]
            body = allocation['right'][:receipt['grids'][0]['rows']]
        require(all(len(value) == cap for value in params.values()) and len(body) == 1282 and
                len(np.unique(reserved)) == len(reserved) and ((reserved >= 0) & (reserved < cap)).all(), 'Changed allocation')
        means, quats, scales, opacity, sh = render_state(params)
        colors = torch.cat(((sh[:, 0] * .28209479177387814 + .5).clamp_min(0), torch.zeros_like(opacity[:, None])), dim=1)
        colors[body, 3] = 1
        state = means, quats, scales, opacity, colors
        for frame in frames:
            folder = OUTPUT/f'seed{seed}'/str(frame)
            folder.mkdir(parents=True, exist_ok=True)
            (view, k), ref, reference = booth.refs['right', frame, 'line']
            target = panel['cameras']['score'][str(frame)]
            crop_h, size = np.asarray(ref['crop_homography_native']), tuple(ref['dimensions_px'])
            projected, background, stroke, blank, center, normal, pixels = source_projection(
                source, target, quad, crop_h, size, booth.size, rgb)
            source_row = row_score(folder, 'frame939', projected, reference, ref, stroke, blank)
            require(source_row['ocr_exact'] == 1, 'Frame 939 projection failed exact reference OCR')
            source_checks[str(frame)] = source_row
            full_rgb, full_alpha, meta = render_signals(state, view, k, booth.size)
            suppress = foreground_ids(meta, pixels, params, np.asarray(target['pose']), center, normal, reserved)
            suppressions[f'{seed}/{frame}'] = suppress
            isolated = tuple(value[body] for value in state)
            bg = colors.new_tensor([*(background/255), 0.])[None]
            hidden = opacity.clone()
            hidden[suppress] = 0
            altered = means, quats, scales, hidden, colors
            for mode in MODES:
                if mode == 'full':
                    rendered, alpha = full_rgb, full_alpha
                elif mode == 'isolated':
                    rendered, alpha, _ = render_signals(isolated, view, k, booth.size, bg)
                else:
                    rendered, alpha, _ = render_signals(altered, view, k, booth.size)
                patch, coverage, body_weight = patches(rendered, alpha, crop_h, size)
                if mode == 'full':
                    standard_name = f'right_{frame:06}_line.png'
                    expected = load_png(base/'initialized'/standard_name, reference_digests[frame], cv2.IMREAD_GRAYSCALE)
                    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
                    difference = np.abs(gray.astype(float) - expected)
                    require(difference.max() <= 1 and difference.mean() < .02, 'Diagnostic full render differs from standard')
                for name, signal in [('opacity', coverage), ('body_weight', body_weight)]:
                    image(folder/f'{mode}_{name}.png', np.round(np.clip(signal, 0, 1)*65535).astype(np.uint16))
                results.append({'seed':seed, 'frame':frame, **row_score(folder, mode, patch, reference, ref, stroke, blank),
                                'suppressed_rows': len(suppress) if mode == 'foreground_suppressed' else 0,
                                'mean_opacity': float(coverage.mean()), 'mean_body_weight': float(body_weight.mean()),
                                'stroke_body_weight': float(body_weight[stroke].mean())})
        print(f'Seed {seed} complete', flush=True)
    csv_rows(OUTPUT/'body_scores.csv', results)
    write(OUTPUT/'foreground_ids.json', suppressions)
    write(OUTPUT/'frame939_scores.json', source_checks)
    contact_sheet(seeds, frames)
    summary = {mode: {'exact': sum(row['ocr_exact'] for row in results if row['mode'] == mode),
                      **{key: float(np.mean([row[key] for row in results if row['mode'] == mode]))
                         for key in ('cer', 'ssim', 'stroke_contrast_8bit', 'mean_opacity', 'stroke_body_weight')}}
               for mode in MODES}
    write(OUTPUT/'verification.json', {'status':'verified', 'gaussians':cap, 'updates':0, 'scored_renders':len(results),
          'room_remeasured':False, 'stage5_advance':False, 'summary':summary,
          'sha256':{path.relative_to(OUTPUT).as_posix():sha(path) for path in OUTPUT.rglob('*')
                    if path.is_file() and path.name != 'verification.json'}})
    print(summary, flush=True)


if __name__ == '__main__':
    main()
