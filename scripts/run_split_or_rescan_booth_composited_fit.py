"""Fit only reserved body appearance in the fully composited Newscan booth."""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import grid_sample

import run_split_or_rescan_booth_body_fit as body_fit
import run_split_or_rescan_booth_plane_init as uniform
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_booth_body_fit import DEVELOPMENT, baseline, prepare_view, retain_opacity, verify_changes
from run_split_or_rescan_booth_joint import capture_camera
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, load_png, render
from score_split_or_rescan_booth_joint import compare_detail, compare_room, require
from score_split_or_rescan_stage3 import read_csv
from screen_split_or_rescan_booth_right import DIMENSIONS, rectify


OUTPUT = uniform.OUTPUT.with_name('stage4_booth_right_full_fit_20261201')
FACTORS = (1., .75, .5, .25, 0.)
CHECKPOINTS = (0, 100, 300, 700)


def development_views(booth, out):
    panel = booth.setup['right']
    frames = panel['roles']['score']
    source = panel['cameras']['targeted'][str(uniform.FRAME)]
    quad = booth.regions['right']['line']
    rgb = cv2.cvtColor(load_png(source['image'], source['rgb_sha256'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    answer = panel['cameras']['score'][str(frames[0])]['crops']['line']['answer']
    development, projections = {}, []
    for frame in DEVELOPMENT:
        require(frame in booth.fit and frame not in booth.room and
                all(frame not in setup['roles']['score'] for setup in booth.setup.values() if 'roles' in setup),
                f'Development view {frame} overlaps scoring data')
        pose, k = capture_camera(booth.cameras, frame)
        pixels, depth = project(quad, pose, k)
        require((depth > 0).all(), f'Development plane behind camera {frame}')
        gray = cv2.cvtColor(booth.images[frame].cpu().numpy(), cv2.COLOR_RGB2GRAY)
        reference, crop_h = rectify(gray, pixels, 'line')
        data = prepare_view(source, {'pose': pose, 'k_opencv': k}, quad, crop_h, DIMENSIONS['line'],
                            booth.size, rgb, booth.views[frame], booth.ks[frame], reference, {'answer': answer})
        development[frame] = data
        projection = body_fit.score_patch(out/'source'/str(frame), 'frame939', data['projected'], data)
        projections.append({'frame': frame, **projection})
    csv_rows(out/'source_development.csv', projections)
    return development


def ranking_key(row):
    return (-len(row['exact_frames']), row['mean_cer'], -row['retained_opacity'], -row['mean_ssim'], row['step'])


def fit_trial(initial, body, development, size, folder, factor):
    _, initial_logits, initial_rgb = body_fit.body_state(initial, body)
    logits = torch.nn.Parameter(initial_logits.detach().clone())
    rgb = torch.nn.Parameter(initial_rgb.detach().clone())
    optimizer = torch.optim.Adam([{'params': [rgb], 'lr': .018}, {'params': [logits], 'lr': .04}])
    ranking, predictions, trace = [], [], []
    best = None
    for step in range(CHECKPOINTS[-1] + 1):
        if step in CHECKPOINTS:
            with torch.no_grad():
                candidate = initial if step == 0 else body_fit.fitted_params(initial, body, logits, rgb)
                scores = []
                for frame, camera in development.items():
                    patch = body_fit.full_patch(candidate, camera, size)
                    row = body_fit.score_patch(folder/str(frame), f'fit_{step}', patch, camera)
                    scores.append({'step': step, 'frame': frame, **row})
                rank = {'step': step, 'retained_opacity': factor,
                        'exact_frames': [r['frame'] for r in scores if r['ocr_exact']],
                        'mean_cer': float(np.mean([r['cer'] for r in scores])),
                        'mean_ssim': float(np.mean([r['ssim'] for r in scores]))}
                ranking.append(rank)
                predictions.extend(scores)
                if best is None or ranking_key(rank) < ranking_key(best[0]):
                    best = (rank, candidate)
        if step == CHECKPOINTS[-1]:
            break
        frame = DEVELOPMENT[step % len(DEVELOPMENT)]
        camera = development[frame]
        optimizer.zero_grad(set_to_none=True)
        params = body_fit.fitted_params(initial, body, logits, rgb)
        pixels, _, _ = render(params, camera['view'], camera['roi_k'], camera['roi_size'])
        patch = grid_sample(pixels.permute(0, 3, 1, 2), camera['grid'], align_corners=True)[0].permute(1, 2, 0)
        error = patch - camera['target']
        rgb_loss = (error.square().mean(dim=-1) * camera['weight']).mean()
        edge_loss = error.diff(dim=0).abs().mean() + error.diff(dim=1).abs().mean()
        loss = rgb_loss + .15 * edge_loss
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            rgb.clamp_(0, 1)
            logits.clamp_(-8, 8)
        trace.append({'step': step + 1, 'frame': frame, 'loss': float(loss.detach()),
                      'rgb_loss': float(rgb_loss.detach()), 'edge_loss': float(edge_loss.detach())})
    require(all(np.isfinite(r['loss']) for r in trace), f'Nonfinite fit in {folder}')
    csv_rows(folder/'development.csv', predictions)
    csv_rows(folder/'trace.csv', trace)
    return ranking, best


@torch.no_grad()
def score_frozen(out, booth, protocol, selection, verification):
    details, room_pairs, summary = [], [], []
    for key, chosen in selection.items():
        if chosen is None:
            continue
        seed = int(key)
        folder = out/f'seed{seed}'/'frozen'
        path = folder/'model.pt'
        require(sha(path) == chosen['model_sha256'], f'Frozen checkpoint changed for {seed}')
        params = torch.load(path, map_location='cuda', weights_only=True)
        _, _, _, before = baseline(seed, verification, protocol['gaussians'])
        text = booth.detail(folder, params, 0)
        room = booth.room_score(params, folder)
        csv_rows(folder/'detail.csv', text)
        csv_rows(folder/'room.csv', room)
        text_key = lambda row: (row['side'], int(row['frame']), row['text'])
        before_text = {text_key(r): r for r in read_csv(before/'detail.csv')}
        after_text = {text_key(r): r for r in text}
        before_room = {int(r['frame']): r for r in read_csv(before/'room.csv')}
        after_room = {r['frame']: r for r in room}
        require(before_text.keys() == after_text.keys() and len(text) == 8 and
                all(before_text[k]['reference_sha256'] == after_text[k]['reference_sha256'] for k in before_text) and
                before_room.keys() == after_room.keys() == booth.room.keys() and len(room) == 76,
                f'Held-out pairs or reference crops changed for {seed}')
        arm = 'composited_appearance'
        paired_text = compare_detail(seed, arm, before_text, after_text)
        paired_room, stats = compare_room(seed, arm, before_room, after_room, protocol['room_guard'])
        details.extend(paired_text)
        room_pairs.extend(paired_room)
        right_body = [r for r in paired_text if r['side'] == 'right' and r['text'] == 'line']
        row = {'seed': seed, 'retained_opacity': chosen['retained_opacity'],
               'right_body_exact': sum(r['exact'] for r in right_body),
               'right_body_exact_gain': sum(r['exact_gain'] for r in right_body), **stats}
        summary.append(row)
        print(f'Seed {seed} held-out: {row}', flush=True)
    if summary:
        csv_rows(out/'heldout_full.csv', details)
        csv_rows(out/'room_pairs.csv', room_pairs)
        csv_rows(out/'per_seed.csv', summary)
    return summary, len(room_pairs)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    out = parser.parse_args().output.resolve()
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(2)
    previous = uniform.previous
    verification = previous.check_record(uniform.OUTPUT)
    foreground_archive = body_fit.OUTPUT
    previous.check_record(foreground_archive)
    foreground_path = foreground_archive/'foreground_selection.json'
    foreground = read(foreground_path)['seeds']
    previous.OUTPUT = uniform.tight.OUTPUT = out
    _, _, _, booth, _, protocol = previous.prepare()
    seeds, cap = protocol['seeds'], protocol['gaussians']
    require(len(booth.room) == 76, 'Changed room test population')
    freeze(out/'fit_protocol.json', {
        'code_sha256': sha(Path(__file__)), 'body_fit_code_sha256': sha(Path(body_fit.__file__)),
        'initialization_verification_sha256': sha(uniform.OUTPUT/'verification.json'),
        'foreground_selection_sha256': sha(foreground_path),
        'source_frame': uniform.FRAME, 'development_frames': list(DEVELOPMENT), 'seeds': seeds,
        'gaussian_cap': cap, 'optimized_rows': 1282, 'retained_opacity_trials': list(FACTORS),
        'checkpoints': list(CHECKPOINTS), 'adam_lr_rgb': .018, 'adam_lr_opacity_logit': .04,
        'objective': 'Stroke-weighted RGB MSE plus .15 RGB gradient L1 on full-booth ROI renders',
        'gate': 'At least one exact development read to score a frozen candidate',
        'selection': 'One per seed by exact development frame count, CER, opacity retention, SSIM, earliest step',
        'room_reference': 'Same seed uniform plane initialization before any replay',
        'room_guard': protocol['room_guard'],
    })
    development = development_views(booth, out)
    rankings, selected = {}, {}
    for seed in seeds:
        params, body, reserved, _ = baseline(seed, verification, cap)
        key = str(seed)
        indices = foreground[key]['indices']
        require(indices and len(indices) == len(set(indices)) and all(0 <= i < cap for i in indices) and
                not np.intersect1d(indices, reserved).size, f'Invalid foreground reservation for {seed}')
        seed_folder = out/f'seed{seed}'
        rankings[key] = []
        best = None
        for factor in FACTORS:
            initial = retain_opacity(params, indices, factor)
            folder = seed_folder/f'retain_{factor:.2f}'
            trial_ranking, trial_best = fit_trial(initial, body, development, booth.size, folder, factor)
            rankings[key].extend(trial_ranking)
            rank, model = trial_best
            verify_changes(initial, model, body, [], cap)
            print(f'Seed {seed}, alpha {factor:.2f}: {rank}', flush=True)
            if rank['exact_frames'] and (best is None or ranking_key(rank) < ranking_key(best[0])):
                best = trial_best
        selected[key] = None
        if best is not None:
            rank, model = best
            verify_changes(params, model, body, indices if rank['retained_opacity'] < 1 else [], cap)
            folder = seed_folder/'frozen'
            folder.mkdir()
            path = folder/'model.pt'
            torch.save({name: value.cpu() for name, value in model.items()}, path)
            selected[key] = {**rank, 'model_sha256': sha(path)}
    freeze(out/'development_ranking.json', rankings)
    freeze(out/'frozen_selection.json', selected)
    summary, count = score_frozen(out, booth, protocol, read(out/'frozen_selection.json'), verification)
    write(out/'verification.json', {
        'status': 'verified', 'gaussians': cap, 'appearance_updates': len(seeds)*len(FACTORS)*CHECKPOINTS[-1],
        'replay_updates': 0, 'stage5_advance': False, 'room_pairs': count, 'holdout_summary': summary,
        'sha256': {p.relative_to(out).as_posix(): sha(p) for p in out.rglob('*')
                   if p.is_file() and p.name != 'verification.json'},
    })


if __name__ == '__main__':
    main()
