"""Compare stroke-weighted and uniform frame 939 initialization before any updates."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

import run_split_or_rescan_booth_plane_init as uniform
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_booth_joint import capture_camera
from run_split_or_rescan_exposure import freeze, score
from run_split_or_rescan_stage3 import csv_rows, load_png, render, restore
from score_split_or_rescan_booth_joint import compare_detail, compare_room, require
from score_split_or_rescan_booth_text_freeze import verify_model_scores
from score_split_or_rescan_stage2 import centered_crop
from score_split_or_rescan_stage3 import crop_score
from screen_split_or_rescan_booth_right import rectify

OUTPUT = uniform.OUTPUT.with_name('stage4_booth_right_stroke_init_20261201')
DEVELOPMENT = (10008, 11754, 11760, 11766)
CANDIDATES = {
    'stroke50_fixed': (.50, 1.),
    'stroke70_fixed': (.70, 1.),
    'stroke50_narrow': (.50, .60),
    'stroke70_narrow': (.70, .60),
}
DARKNESS_THRESHOLD = 12


def plane_points(uv, quad):
    x, y = uv.T[:, :, None]
    return (1-x)*(1-y)*quad[0] + x*(1-y)*quad[1] + x*y*quad[2] + (1-x)*y*quad[3]


def sample(array, pixels):
    return cv2.remap(array, pixels[:, 0:1].astype(np.float32), pixels[:, 1:2].astype(np.float32),
                     cv2.INTER_LINEAR)[:, 0]


def spread(points, count):
    """Deterministic farthest-point placement within one image stratum."""
    require(len(points) >= count > 0, 'Insufficient candidate centers')
    picked = np.empty(count, dtype=int)
    nearest = np.full(len(points), np.inf)
    index = np.argmin(np.square(points - points.mean(axis=0)).sum(axis=1))
    for i in range(count):
        picked[i] = index
        delta = points - points[index]
        np.minimum(nearest, np.einsum('ij,ij->i', delta, delta), out=nearest)
        index = np.argmax(nearest)
    return picked


def stroke_blocks(booth, baseline):
    camera = booth.setup['right']['cameras']['targeted'][str(uniform.FRAME)]
    image = load_png(camera['image'], camera['rgb_sha256'], cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    darkness = background.astype(np.float32) - gray
    quad = booth.regions['right']['line']
    u, v = uniform.quad_edges(quad)
    dimensions = np.array([np.linalg.norm(u), np.linalg.norm(v)])
    means, _, quat, scales, line = baseline[0]
    ny = line['grid_height'] * 5
    nx = round(line['rows'] * 25 / ny)
    x, y = np.meshgrid((np.arange(nx)+.5)/nx, (np.arange(ny)+.5)/ny)
    uv = np.column_stack((x.ravel(), y.ravel()))
    world = plane_points(uv, quad)
    pose, k = np.asarray(camera['pose']), np.asarray(camera['k_opencv'])
    pixels, depth = project(world, pose, k)
    require((depth > 0).all() and (pixels >= 0).all() and
            (pixels < np.asarray(rgb.shape[1::-1])-1).all(), 'Line candidate grid outside source')
    dark = sample(darkness, pixels) >= DARKNESS_THRESHOLD
    colors = sample(rgb, pixels) / 255.
    measured = {
        'source_stroke_area_fraction': float(dark.mean()),
        'uniform_stroke_rows': int(np.count_nonzero(sample(darkness, project(means, pose, k)[0]) >= DARKNESS_THRESHOLD)),
        'candidate_centers': len(world),
    }
    variants = {'uniform': baseline}
    counts = {count: (spread((uv*dimensions)[dark], count),
                      spread((uv*dimensions)[~dark], line['rows'] - count))
              for count in sorted({round(line['rows'] * fraction) for fraction, _ in CANDIDATES.values()})}
    for name, (fraction, sigma_factor) in CANDIDATES.items():
        count = round(line['rows'] * fraction)
        stroke_idx, background_idx = counts[count]
        indices = np.r_[np.flatnonzero(dark)[stroke_idx], np.flatnonzero(~dark)[background_idx]]
        sigma_rows = np.tile(scales, (len(indices), 1))
        sigma_rows[:count, :2] += np.log(sigma_factor)
        details = {**line, 'stroke_rows': count, 'background_rows': len(indices)-count,
                   'stroke_sigma_factor': sigma_factor}
        variants[name] = [(world[indices], colors[indices], quat, sigma_rows, details), baseline[1]]
    return variants, measured


def initialize(seed, paths, blocks, cap):
    params, optimizer, _ = restore(paths['start'], np.random.default_rng(seed))
    with np.load(paths['allocation']) as allocation:
        reserved = allocation['right']
        require(len(reserved) == 2430 and len(np.unique(reserved)) == len(reserved) and
                not np.intersect1d(reserved, allocation['left']).size and
                ((reserved >= 0) & (reserved < cap)).all(), 'Invalid right reservation')
    rows = torch.as_tensor(reserved, device='cuda', dtype=torch.long)
    uniform.initialize(params, optimizer, rows, blocks)
    require(all(len(p) == cap and torch.isfinite(p).all() for p in params.values()), 'Invalid initialized state')
    return params


@torch.no_grad()
def develop(folder, booth, seed, variants, cap):
    answer = booth.setup['right']['cameras']['score'][str(booth.setup['right']['roles']['score'][0])]['crops']['line']['answer']
    rows = []
    references = {}
    for frame in DEVELOPMENT:
        world = booth.regions['right']['line']
        uv, depth = project(world, *capture_camera(booth.cameras, frame))
        require(frame in booth.fit and frame not in booth.setup['right']['roles']['score'] and
                (depth > 0).all() and (uv >= 0).all() and (uv < np.array(booth.size)).all(),
                'Invalid development view')
        gray = cv2.cvtColor(booth.images[frame].cpu().numpy(), cv2.COLOR_RGB2GRAY)
        reference, homography = rectify(gray, uv, 'line')
        references[frame] = reference, homography
    for name, blocks in variants.items():
        params = initialize(seed, uniform.tight.source_paths(seed), blocks, cap)
        for frame, (reference, homography) in references.items():
            image, _, _ = render(params, booth.views[frame], booth.ks[frame], booth.size)
            gray = cv2.cvtColor(image[0].clamp(0, 1).mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
            crop = centered_crop(gray, homography, reference.shape[::-1])
            path = folder/f'{name}_{frame}.png'
            require(cv2.imwrite(str(path), crop), 'Could not write development crop')
            rows.append({'variant':name, 'frame':frame, **crop_score(path, reference, np.ones_like(reference, bool), answer)})
        del params
    return rows


def contact_sheet(booth, seeds):
    width, height = 452, 83
    canvas = Image.new('RGB', (width * 3, 44 + height * 2 * len(seeds)), '#f5f4ef')
    draw = ImageDraw.Draw(canvas)
    for i, label in enumerate(('Held-out RGB', 'Uniform initialization', 'Stroke-weighted initialization')):
        draw.text((i*width+12, 12), label, fill='#121212')
    row = 0
    for seed in seeds:
        for frame, camera in booth.setup['right']['cameras']['score'].items():
            filename = f'right_{int(frame):06}_line.png'
            paths = (Path(camera['crops']['line']['crop']), uniform.OUTPUT/f'seed{seed}/initialized'/filename,
                     OUTPUT/f'seed{seed}'/filename)
            top = 42 + row*height
            draw.text((12, top), f'Seed {seed}, frame {frame}', fill='#121212')
            for col, path in enumerate(paths):
                with Image.open(path) as image:
                    crop = image.convert('RGB')
                    crop.thumbnail((width-24, 50))
                    canvas.paste(crop, (col*width+12, top+22))
            row += 1
    canvas.save(OUTPUT/'right_body_comparison.png')


def main():
    cv2.setNumThreads(2)
    OUTPUT.mkdir(exist_ok=True)
    previous = uniform.previous
    prior_verification = previous.check_record(uniform.OUTPUT)
    previous.OUTPUT = uniform.tight.OUTPUT = OUTPUT
    _, prior, _, booth, _, protocol = previous.prepare()
    seeds, cap = protocol['seeds'], protocol['gaussians']
    baseline = uniform.texture(booth, 2430)
    variants, measured = stroke_blocks(booth, baseline)
    freeze(OUTPUT/'placement_protocol.json', {
        'source_frame':uniform.FRAME, 'gaussians':cap, 'updates':0, 'seeds':seeds,
        'development_seed':seeds[0], 'development_frames':list(DEVELOPMENT),
        'darkness_threshold':DARKNESS_THRESHOLD, 'local_background_kernel':9,
        'placement':'farthest-points separately within dark-stroke and remaining source pixels',
        'candidates':{name:list(settings) for name, settings in CANDIDATES.items()},
        'selection':'maximize development exact reads, minimize CER, maximize SSIM',
        'source_hash':booth.setup['right']['cameras']['targeted'][str(uniform.FRAME)]['rgb_sha256'],
        'runner_sha256':sha(Path(__file__)), 'uniform_verification_sha256':sha(uniform.OUTPUT/'verification.json'),
        **measured,
    })
    development = OUTPUT/'development'
    development.mkdir(exist_ok=True)
    rows = develop(development, booth, seeds[0], variants, cap)
    csv_rows(OUTPUT/'development.csv', rows)
    ranking = []
    for name in variants:
        selected = [row for row in rows if row['variant']==name]
        ranking.append({'variant':name, 'exact':sum(row['ocr_exact'] for row in selected),
                        'cer':float(np.mean([row['cer'] for row in selected])),
                        'ssim':float(np.mean([row['ssim'] for row in selected]))})
    ranking.sort(key=lambda row:(-row['exact'], row['cer'], -row['ssim']))
    winner = next(row['variant'] for row in ranking if row['variant'] != 'uniform')
    freeze(OUTPUT/'selection.json', {'selected_stroke_variant':winner, 'development_rank':ranking,
                                    'allocation':variants[winner][0][-1], 'development_sha256':sha(OUTPUT/'development.csv')})
    print(f'Development selected {winner}, {measured}', flush=True)
    details, rooms, per_seed = [], [], []
    baseline_paths = {}
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        for seed in seeds:
            folder = OUTPUT/f'seed{seed}'
            folder.mkdir(exist_ok=True)
            paths = uniform.tight.source_paths(seed)
            params = initialize(seed, paths, variants[winner], cap)
            score(folder, booth, params, 0)
            torch.save({name:value.detach().cpu() for name,value in params.items()}, folder/'model.pt')
            del params
            baseline_folder = uniform.OUTPUT/f'seed{seed}'
            receipt_path = baseline_folder/'receipt.json'
            require(sha(receipt_path) == prior_verification['sha256'][f'seed{seed}/receipt.json'], 'Changed uniform receipt')
            require(all(sha(baseline_folder/name) == digest for name,digest in read(receipt_path)['artifacts'].items()
                        if Path(name).parent.name in ('warm','initialized')), 'Changed uniform artifact')
            old = verify_model_scores(baseline_folder/'initialized', Path(scratch), booth, cap, 0)
            new = verify_model_scores(folder, Path(scratch), booth, cap, 0)
            name = 'stroke_vs_uniform'
            delta = compare_detail(seed, name, old[0], new[0])
            details.extend(delta)
            room, stats = compare_room(seed, name, old[1], new[1], protocol['room_guard'])
            with (baseline_folder/'warm/room.csv').open(newline='', encoding='utf-8-sig') as handle:
                warm = {int(row['frame']):row for row in csv.DictReader(handle)}
            warm_room, warm_stats = compare_room(seed, 'stroke_vs_warm', warm, new[1], protocol['room_guard'])
            rooms.extend(room + warm_room)
            body = [row for row in delta if row['side']=='right' and row['text']=='line']
            require(len(body)==2 and len(delta)==8 and len(room)==76 and len(warm_room)==76, 'Unexpected paired coverage')
            per_seed.append({'seed':seed, **warm_stats, 'right_body_exact':sum(row['exact'] for row in body),
                             'right_body_exact_gain':sum(row['exact_gain'] for row in body),
                             'room_pass_vs_uniform':stats['room_pass']})
            print(f'Seed {seed} verified at zero updates', flush=True)
    for name, records in (('text_pairs', details), ('room_pairs', rooms), ('per_seed', per_seed)):
        csv_rows(OUTPUT/f'{name}.csv', records)
    contact_sheet(booth, seeds)
    write(OUTPUT/'verification.json', {'status':'verified', 'gaussians':cap, 'updates':0,
          'paired_text_crops':len(details), 'paired_room_views':len(rooms), 'stage5_advance':False,
          'sha256':{p.relative_to(OUTPUT).as_posix():sha(p) for p in OUTPUT.rglob('*') if p.is_file()}})
    print(per_seed, flush=True)


if __name__ == '__main__':
    main()
