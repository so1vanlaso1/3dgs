"""Fit frame 939 body appearance and gate a fixed foreground adjustment."""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import grid_sample

import run_split_or_rescan_booth_plane_init as uniform
import run_split_or_rescan_booth_visibility as visibility
from register_split_or_rescan_stage2 import project, read, sha, transform, write
from run_split_or_rescan_booth_joint import capture_camera
from run_split_or_rescan_booth_stroke_init import DEVELOPMENT
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, load_png, render, render_state
from score_split_or_rescan_booth_joint import compare_detail, compare_room, require
from score_split_or_rescan_booth_projection import corners
from score_split_or_rescan_stage2 import centered_crop
from score_split_or_rescan_stage3 import read_csv
from screen_split_or_rescan_booth_right import DIMENSIONS, rectify

OUTPUT = uniform.OUTPUT.with_name('stage4_booth_right_body_fit_20261201')
SH_DC = .28209479177387814
CHECKPOINTS = (0, 100, 300, 700)
RETAINED = tuple(n / 10 for n in range(10, -1, -1))


def prepare_view(source, target, quad, crop_h, size, image_size, rgb, view, k, reference, ref):
    projected, blank_rgb, stroke, blank, center, normal, pixels = visibility.source_projection(
        source, target, quad, crop_h, size, image_size, rgb)
    low = np.floor(pixels.min(axis=0)).astype(int) - 2
    high = np.ceil(pixels.max(axis=0)).astype(int) + 3
    roi_size = tuple(map(int, high - low))
    roi_k = k.clone()
    roi_k[:2, 2] -= k.new_tensor(low)
    y, x = np.indices(size[::-1])
    sample = transform(np.column_stack([x.ravel(), y.ravel()]), np.linalg.inv(crop_h)) - low
    grid = (2 * sample / (np.array(roi_size) - 1) - 1).reshape(1, size[1], size[0], 2)
    return dict(view=view, k=k, pixels=pixels, pose=np.asarray(target['pose']), ref=ref, reference=reference,
                crop_h=crop_h, size=size, projected=projected, target=view.new_tensor(projected)/255,
                background=(view.new_tensor(blank_rgb)/255)[None], stroke=stroke, blank=blank,
                weight=1 + 2*view.new_tensor(stroke), center=center, normal=normal,
                roi_k=roi_k, roi_size=roi_size, grid=view.new_tensor(grid))


def isolated_patch(geometry, logits, colors, data):
    rgb, _, _ = visibility.render_signals((*geometry, logits.sigmoid(), colors), data['view'], data['roi_k'],
                                          data['roi_size'], data['background'])
    return grid_sample(rgb.permute(0, 3, 1, 2), data['grid'], align_corners=True)[0].permute(1, 2, 0)


@torch.no_grad()
def isolated_score(folder, mode, geometry, logits, colors, data, image_size):
    rgb, _, _ = visibility.render_signals((*geometry, logits.sigmoid(), colors), data['view'], data['k'],
                                          image_size, data['background'])
    raster = rgb[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    patch = centered_crop(raster, data['crop_h'], data['size'])
    return score_patch(folder, mode, patch, data)


def score_patch(folder, mode, patch, data):
    folder.mkdir(parents=True, exist_ok=True)
    return visibility.row_score(folder, mode, patch, data['reference'], data['ref'], data['stroke'], data['blank'])


def fit_appearance(geometry, initial_logits, initial_colors, data, size):
    logits = torch.nn.Parameter(initial_logits.clone())
    colors = torch.nn.Parameter(initial_colors.clone())
    optimizer = torch.optim.Adam([{'params':[colors], 'lr':.018}, {'params':[logits], 'lr':.04}])
    snapshots, predictions, trace = {}, [], []
    for step in range(CHECKPOINTS[-1] + 1):
        if step in CHECKPOINTS:
            snapshots[step] = logits.detach().clone(), colors.detach().clone()
            for frame, camera in data.items():
                folder = OUTPUT/'development'/str(frame)
                result = isolated_score(folder, f'fit_{step}', geometry, *snapshots[step], camera, size)
                predictions.append({'step':step, 'frame':frame, **result})
        if step == CHECKPOINTS[-1]:
            break
        frame = DEVELOPMENT[step % len(DEVELOPMENT)]
        camera = data[frame]
        optimizer.zero_grad(set_to_none=True)
        patch = isolated_patch(geometry, logits, colors, camera)
        error = patch - camera['target']
        rgb_loss = (error.square().mean(dim=-1) * camera['weight']).mean()
        edge_loss = error.diff(dim=0).abs().mean() + error.diff(dim=1).abs().mean()
        loss = rgb_loss + .15*edge_loss
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            colors.clamp_(0, 1)
            logits.clamp_(-8, 8)
        trace.append({'step':step+1, 'frame':frame, 'loss':float(loss.detach()),
                      'rgb_loss':float(rgb_loss.detach()), 'edge_loss':float(edge_loss.detach())})
    require(all(np.isfinite(row['loss']) for row in trace), 'Nonfinite appearance fit')
    csv_rows(OUTPUT/'development_isolated.csv', predictions)
    csv_rows(OUTPUT/'fit_trace.csv', trace)
    ranking = []
    for step in CHECKPOINTS:
        scores = [row for row in predictions if row['step'] == step]
        ranking.append({'step':step, 'exact_frames':[row['frame'] for row in scores if row['ocr_exact']],
                        'mean_cer':float(np.mean([row['cer'] for row in scores])),
                        'ssim':float(np.mean([row['ssim'] for row in scores]))})
    ranking.sort(key=lambda row:(-len(row['exact_frames']), row['mean_cer'], -row['ssim'], row['step']))
    return ranking, snapshots[ranking[0]['step']]


def baseline(seed, verification, cap):
    folder = uniform.OUTPUT/f'seed{seed}'
    receipt = folder/'receipt.json'
    require(sha(receipt) == verification['sha256'][f'seed{seed}/receipt.json'], 'Changed baseline receipt')
    record = read(receipt)
    for name, digest in record['artifacts'].items():
        if Path(name).parent.name == 'initialized':
            require(sha(folder/name) == digest, f'Changed baseline {name}')
    params = torch.load(folder/'initialized/model.pt', map_location='cuda', weights_only=True)
    with np.load(uniform.tight.source_paths(seed)['allocation']) as allocation:
        reserved = np.r_[allocation['left'], allocation['right']]
        body = allocation['right'][:record['grids'][0]['rows']]
    require(len(body) == 1282 and all(len(value) == cap for value in params.values()) and
            len(reserved) == len(np.unique(reserved)), 'Changed body reservation or cap')
    return params, body, reserved, folder/'initialized'


def fitted_params(params, body, logits, colors):
    result = {**params, 'opacities':params['opacities'].clone(), 'sh0':params['sh0'].clone()}
    result['opacities'][body] = logits
    result['sh0'][body, 0] = (colors - .5)/SH_DC
    return result


def retain_opacity(params, indices, factor):
    if factor == 1:
        return params
    logits = params['opacities'].clone()
    alpha = (logits[indices].sigmoid() * factor).clamp(1e-7, 1-1e-7)
    logits[indices] = torch.logit(alpha)
    return {**params, 'opacities':logits}


@torch.no_grad()
def select_foreground(seed, params, reserved, booth, dev, required_frames):
    state = render_state(params)
    indices = set()
    for camera in dev.values():
        _, _, meta = visibility.render_signals((*state[:4], state[4][:, 0]*SH_DC+.5), camera['view'],
                                                camera['k'], booth.size)
        indices.update(visibility.foreground_ids(meta, camera['pixels'], params, camera['pose'], camera['center'],
                                                 camera['normal'], reserved))
    indices = sorted(indices)
    trace = []
    for factor in RETAINED:
        candidate = retain_opacity(params, indices, factor)
        exact = set()
        for frame in sorted(required_frames):
            camera = dev[frame]
            patch = full_patch(candidate, camera, booth.size)
            folder = OUTPUT/f'seed{seed}'/'development_full'/str(frame)
            result = score_patch(folder, f'retain_{factor:.3f}', patch, camera)
            if result['ocr_exact']:
                exact.add(frame)
            trace.append({'seed':seed, 'frame':frame, 'retained_opacity':factor, **result})
        if required_frames <= exact:
            return factor, indices, trace
    return None, indices, trace


def full_patch(params, camera, size):
    rgb, _, _ = render(params, camera['view'], camera['k'], size)
    native = rgb[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    return centered_crop(native, camera['crop_h'], camera['size'])


def body_state(params, body):
    means, quats, scales, _, sh = render_state(params)
    return (means[body], quats[body], scales[body]), params['opacities'][body], (sh[body, 0]*SH_DC+.5).clamp(0, 1)


def verify_changes(initial, final, body, foreground, cap):
    for key, tensor in initial.items():
        allowed = torch.zeros(cap, device=tensor.device, dtype=torch.bool)
        if key in ('opacities', 'sh0'):
            allowed[body] = True
        if key == 'opacities':
            allowed[foreground] = True
        require(len(final[key]) == cap and torch.equal(tensor[~allowed], final[key][~allowed]), f'Changed frozen {key}')


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument('--refine-opacity', action='store_true', help='Reuse the appearance fit and test opacity in 2.5%% steps')
    options = args.parse_args()
    global OUTPUT, RETAINED
    previous_fit = OUTPUT
    if options.refine_opacity:
        OUTPUT = OUTPUT.with_name(OUTPUT.name + '_refined')
        RETAINED = tuple(n / 40 for n in range(40, -1, -1))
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
    quad = booth.regions['right']['line']
    rgb = cv2.cvtColor(load_png(source['image'], source['rgb_sha256'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    answer = panel['cameras']['score'][str(frames[0])]['crops']['line']['answer']
    freeze(OUTPUT/'fit_protocol.json', {
        'code_sha256':sha(Path(__file__)), 'initialization_verification_sha256':sha(uniform.OUTPUT/'verification.json'),
        'source_frame':uniform.FRAME, 'source_sha256':source['rgb_sha256'], 'develop':list(DEVELOPMENT),
        'heldout':frames, 'seeds':seeds, 'gaussian_cap':cap, 'optimized_rows':1282,
        'checkpoints':list(CHECKPOINTS), 'adam_lr_rgb':.018, 'adam_lr_opacity_logit':.04,
        'objective':'stroke-weighted RGB MSE plus .15 times RGB gradient L1',
        'checkpoint_selection':'development exact count, then lower CER, then higher SSIM, then earliest step',
        'foreground_factors':list(RETAINED), 'foreground_policy':'largest tested opacity retention preserving all exact isolated development reads',
        'foreground_rows':'fixed per seed, union of development footprint/plane screen, excludes both reservations',
        'room_reference':'same seed archived uniform initialization before any replay',
        'reused_appearance_verification':sha(previous_fit/'verification.json') if options.refine_opacity else None,
    })
    development = {}
    for frame in DEVELOPMENT:
        require(frame in booth.fit and frame not in frames and frame not in booth.room, 'Development view leakage')
        pose, k = capture_camera(booth.cameras, frame)
        pixels, depth = project(quad, pose, k)
        require((depth > 0).all(), 'Development plane behind camera')
        gray = cv2.cvtColor(booth.images[frame].cpu().numpy(), cv2.COLOR_RGB2GRAY)
        reference, crop_h = rectify(gray, pixels, 'line')
        target = {'pose':pose, 'k_opencv':k}
        data = prepare_view(source, target, quad, crop_h, DIMENSIONS['line'], booth.size, rgb,
                            booth.views[frame], booth.ks[frame], reference, {'answer':answer})
        development[frame] = data
        score_patch(OUTPUT/'development'/str(frame), 'frame939', data['projected'], data)

    first, body, _, _ = baseline(seeds[0], verified, cap)
    geometry, logits, colors = body_state(first, body)
    del first
    if options.refine_opacity:
        # Verify and retain the development-selected model exactly. Neither held-out view enters the sweep.
        prior = previous.check_record(previous_fit)
        ranking = read(previous_fit/'appearance_selection.json')['ranking']
        storage = torch.load(previous_fit/'fitted_body.pt', map_location='cuda', weights_only=True)
        fitted = storage['opacity_logits'], storage['rgb']
        fit_steps = 0
        require(prior['appearance_fit_steps'] == ranking[0]['step'], 'Changed appearance selection')
    else:
        ranking, fitted = fit_appearance(geometry, logits, colors, development, booth.size)
        fit_steps = CHECKPOINTS[-1]
    freeze(OUTPUT/'appearance_selection.json', {'ranking':ranking})
    torch.save({'opacity_logits':fitted[0].cpu(), 'rgb':fitted[1].cpu()}, OUTPUT/'fitted_body.pt')
    print(f'Isolated development winner: {ranking[0]}', flush=True)

    foreground, searches = {}, []
    required = set(ranking[0]['exact_frames'])
    with torch.no_grad():
        for seed in seeds:
            params, body, reserved, _ = baseline(seed, verified, cap)
            per_seed_geometry, original_logits, original_colors = body_state(params, body)
            require(all(torch.equal(a, b) for a, b in zip((*geometry, logits, colors),
                        (*per_seed_geometry, original_logits, original_colors))), 'Body initialization differs by seed')
            candidate = fitted_params(params, body, *fitted)
            verify_changes(params, candidate, body, [], cap)
            factor, indices = None, []
            if required:
                factor, indices, rows = select_foreground(seed, candidate, reserved, booth, development, required)
                searches.extend(rows)
            foreground[str(seed)] = {'retained_opacity':factor, 'indices':indices}
            print(f'Seed {seed} development opacity retention: {factor}', flush=True)
        freeze(OUTPUT/'foreground_selection.json', {'required_development_exact':sorted(required), 'seeds':foreground})
        if searches:
            csv_rows(OUTPUT/'development_foreground.csv', searches)

        details, heldout, room_pairs, summary = [], [], [], []
        for seed in seeds:
            params, body, _, before = baseline(seed, verified, cap)
            selection = foreground[str(seed)]
            factor, indices = selection['retained_opacity'], selection['indices']
            folder = OUTPUT/f'seed{seed}'
            candidate = fitted_params(params, body, *fitted)
            for frame in frames:
                (view, k), ref, reference = booth.refs['right', frame, 'line']
                data = prepare_view(source, panel['cameras']['score'][str(frame)], quad, np.asarray(ref['crop_homography_native']),
                                    tuple(ref['dimensions_px']), booth.size, rgb, view, k, reference, ref)
                for mode, values in [('isolated_baseline', (logits, colors)), ('isolated_fitted', fitted)]:
                    row = isolated_score(folder/str(frame), mode, geometry, *values, data, booth.size)
                    heldout.append({'seed':seed, 'frame':frame, **row})
            if factor is None:
                continue
            final = retain_opacity(candidate, indices, factor)
            verify_changes(params, final, body, indices if factor < 1 else [], cap)
            checkpoint = {key:value.cpu() for key, value in final.items()}
            torch.save(checkpoint, folder/'model.pt')
            final_detail = booth.detail(folder, final, 0)
            final_room = booth.room_score(final, folder)
            csv_rows(folder/'detail.csv', final_detail)
            csv_rows(folder/'room.csv', final_room)
            text_key = lambda row: (row['side'], int(row['frame']), row['text'])
            paired_text = compare_detail(seed, 'fixed_opacity', {text_key(row):row for row in read_csv(before/'detail.csv')},
                                         {text_key(row):row for row in final_detail})
            room, stats = compare_room(seed, 'fixed_opacity', {int(row['frame']):row for row in read_csv(before/'room.csv')},
                                       {row['frame']:row for row in final_room}, protocol['room_guard'])
            require(len(room) == 76 and len(paired_text) == 8, 'Missing paired scores')
            body_gain = sum(row['exact_gain'] for row in paired_text if row['side']=='right' and row['text']=='line')
            details.extend(paired_text)
            room_pairs.extend(room)
            summary.append({'seed':seed, 'retained_opacity':factor, 'changed_foreground_rows':len(indices) if factor<1 else 0,
                            'right_body_exact_gain':body_gain, **stats})
            print(f'Seed {seed} room score: {summary[-1]}', flush=True)
    csv_rows(OUTPUT/'heldout_isolated.csv', heldout)
    if summary:
        csv_rows(OUTPUT/'heldout_full.csv', details)
        csv_rows(OUTPUT/'room_pairs.csv', room_pairs)
        csv_rows(OUTPUT/'per_seed.csv', summary)
    fitted_exact = sum(row['ocr_exact'] for row in heldout if row['mode']=='isolated_fitted')
    write(OUTPUT/'verification.json', {'status':'verified', 'gaussians':cap, 'appearance_fit_steps':ranking[0]['step'],
          'fit_steps_executed':fit_steps, 'replay_updates':0, 'development_exact':len(required),
          'isolated_heldout_exact':fitted_exact, 'full_candidates':summary, 'room_pairs':len(room_pairs),
          'stage5_advance':False, 'sha256':{p.relative_to(OUTPUT).as_posix():sha(p) for p in OUTPUT.rglob('*')
                                          if p.is_file() and p.name!='verification.json'}})
    print(f'Fitted isolated held-out exact: {fitted_exact}/{len(seeds)*len(frames)}', flush=True)


if __name__ == '__main__':
    main()
