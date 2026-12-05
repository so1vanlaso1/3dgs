"""Run the floral sampling control and the budget-matched MEATS split test."""

from argparse import ArgumentParser
from dataclasses import replace
from math import fsum, isfinite
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import run_split_or_rescan_stage5_floral as floral
from audit_split_or_rescan_stage5_floral_training_views import MATRIX, OUT as AUDIT, labeled
from diagnose_split_or_rescan_stage5_floral_training_views import MARKS, footprint, gap_contrast, gray, read_params
from score_split_or_rescan_stage2 import centered_crop
from screen_split_or_rescan_stage5_panel import rect, transcript


OUT = floral.OUT / 'followup/plane_allocation_v1'
read, sha, freeze, require = floral.read, floral.sha, floral.freeze, floral.require
replay, runner = floral.replay, floral.joint
SEEDS = replay.matrix.SEEDS
FRAMES = (23, 180)
WORD, CASE = 'MEATS', 'DA'


def read_patch(image, quad, dims):
    dest = rect((0, 0, dims[0] - 1, dims[1] - 1))
    return centered_crop(image, cv2.getPerspectiveTransform(np.float32(quad), dest), dims)


def save(directory, name, image):
    require(cv2.imwrite(str(directory / name), image), f'Could not save {name}')


def sampling():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = read(AUDIT / 'training_views.json')['OLIVER']
    tracks = read(MATRIX.parent / 'source_tracks.json')['oliver']
    localization = read(MATRIX.parent / 'source_map_v2/withheld_localization.json')
    dims = tuple(localization['targets']['oliver']['crop_size'])
    score_frames = read(MATRIX / 'protocol.json')['roles']['OLIVER']['score']
    rows, panels = [], []
    for frame, entry in entries.items():
        quad = np.asarray(entry['quad_crop_xy'])
        width = tracks[frame]['width_px']
        for seed in SEEDS:
            source = AUDIT / f'OLIVER_{int(frame):05d}_{seed}_2.png'
            image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            original = read_patch(image, quad, dims)
            require(transcript(original, False) == entry['seeds'][str(seed)]['RGB replay']['ocr'] == 'OLIVER',
                    f'Could not reproduce native render read {frame}/{seed}')
            panel = [labeled(cv2.cvtColor(original, cv2.COLOR_GRAY2BGR), f'{frame}/{seed} native OLIVER', 2)]
            for score_frame in score_frames:
                target_width = tracks[str(score_frame)]['width_px']
                factor = target_width / width
                size = np.rint(np.asarray(image.shape[::-1]) * factor).astype(int)
                reduced = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
                ratio = size / np.asarray(image.shape[::-1])
                projected = (quad + .5) * ratio - .5
                scored = read_patch(reduced, projected, dims)
                ocr = transcript(scored, False)
                name = f'OLIVER_{frame}_{seed}_at_{score_frame}'
                save(OUT, f'{name}_native.png', reduced)
                save(OUT, f'{name}_rectified.png', scored)
                panel.append(labeled(cv2.cvtColor(scored, cv2.COLOR_GRAY2BGR), f'{score_frame} size: {ocr or "[empty]"}', 2))
                rows.append({'training_frame': int(frame), 'seed': seed, 'score_frame_width_reference': score_frame,
                             'original_width_px': width, 'target_width_px': target_width,
                             'realized_width_px_approx': width * ratio[0], 'reduced_size': size.tolist(),
                             'original_ocr': 'OLIVER', 'reduced_ocr': ocr, 'exact': ocr == 'OLIVER',
                             'input_crop_sha256': sha(source)})
            panels.append(np.hstack(panel))
    require(len(rows) == 12, 'Incomplete OLIVER sampling test')
    save(OUT, 'OLIVER_sampling_comparison.png', np.vstack(panels))
    freeze(OUT / 'oliver_sampling.json', {
        'method': 'Area downsample the native replay viewport to each score-view tracked word width, '
                  'scale the tracked quad using pixel centers, then apply the archived centered crop and OCR.',
        'original_exact': 6, 'original_total': 6, 'reduced_exact': sum(row['exact'] for row in rows),
        'reduced_total': len(rows), 'rows': rows,
    })
    print('OLIVER original: 6/6, reduced:', sum(row['exact'] for row in rows), '/12', flush=True)


def prepare():
    old = read(MATRIX / 'protocol.json')
    for filename, digest in old['source_sha256'].items():
        replay.matrix.check_file(Path(filename), digest)
    compare = read(MATRIX / 'development_decision.json')
    require(compare['protocol_sha256'] == sha(MATRIX / 'protocol.json'), 'Comparator protocol mismatch')
    old_recipe = read(MATRIX / 'recovery_recipe.json')
    require(old_recipe['original_weight'] == old_recipe['photo_weight'] == 1.
            and old_recipe['joint_runner_sha256'] == sha(runner.RECIPE), 'Changed full-weight replay')
    candidate = replace(floral.source(), out=floral.OUT / 'source_map_v2',
                        spec=floral.OUT / 'source_spec_crop_v2.json')
    scene = floral.shared.confirmation.ConfirmationScene(candidate, OUT)
    require(read(OUT / 'protocol.json') == old and tuple(scene.roles[WORD]['targeted']) == FRAMES,
            'Registration or targeted photos changed')
    files = ['protocol.json', 'development_decision.json', 'score_release.json', 'recovery_recipe.json']
    releases = read(MATRIX / 'score_release.json')['model_sha256']
    for seed in SEEDS:
        source = MATRIX / f'seed{seed}'
        root = OUT / f'seed{seed}'
        for name in ('warm.pt', 'schedule.json', 'allocation.json'):
            runner.copy_verified(source / name, root / name)
        warm_digest = read(source / 'warm.json')['checkpoint_sha256']
        require(sha(root / 'warm.pt') == warm_digest, 'Warm checkpoint mismatch')
        for case in ('AA', CASE):
            origin = source / case
            record = read(origin / 'receipt.json')
            require(record['start_sha256'] == warm_digest and record['schedule_sha256'] == sha(root / 'schedule.json')
                    and record['sha256']['model.pt'] == releases[f'{seed}/{case}'], 'Archive receipt mismatch')
            for name, digest in record['sha256'].items():
                replay.matrix.check_file(origin / name, digest)
            files.extend(f'seed{seed}/{case}/{name}' for name in ('receipt.json', 'text.csv', 'context.csv'))
        require(read(source / CASE / 'receipt.json')['split'] == read(root / 'allocation.json')[WORD],
                'Changed original parent or donor allocation')
    freeze(OUT / 'design.json', {
        'development_only': True, 'runner_sha256': sha(Path(__file__)),
        'archived_sha256': {f: sha(MATRIX / f) for f in files},
        'oliver_sampling_sha256': sha(OUT / 'oliver_sampling.json'),
        'case': CASE, 'word': WORD, 'seeds': SEEDS, 'photo_frames': list(FRAMES),
        'change': 'Reuse the same 16 parent and donor IDs. After the standard split, place the 32 children on '
                  'the SVD plane of the fit quad at 16 evenly spaced columns (end margins half a column) '
                  'and two rows (one-third and two-thirds). Match sibling pairs to columns by minimum summed '
                  'squared distance from the warm parent centers. Cap each initial principal sigma at '
                  'the fitted short edge mean length divided by 24. All parameters update normally after installation.',
        'controls': 'Archived DA matched replay, AA Native, and strongest of the eight archived fixed rules.',
        'budget': 'Unchanged RGB plus SSIM losses, original and photo weights 1, warm starts, schedules and '
                  'two assigned photos, 16 splits, 120064 Gaussians, 1100 steps, 1200 forwards and backwards.',
        'training_view_readout': 'Paired same-camera render crops, fixed E/A 3 px gap contrast and projected '
                                 'footprint at the gap. Assess gap visually and record full-word OCR.',
        'confirmation_reserved': True,
    })
    return scene


def train(scene):
    scene.load_cuda()
    install = replay.matrix.install_split
    quad = scene.quads[WORD]
    center = quad.mean(axis=0)
    normal = np.linalg.svd(quad - center)[2][-1]
    plane = quad - ((quad - center) @ normal)[:, None] * normal
    cap = float(np.linalg.norm(plane[[0, 1]] - plane[[3, 2]], axis=1).mean() / 24)
    columns = (np.arange(replay.matrix.SPLITS) + .5) / replay.matrix.SPLITS
    top = plane[0] + columns[:, None] * (plane[1] - plane[0])
    bottom = plane[3] + columns[:, None] * (plane[2] - plane[3])
    rows = np.stack(((2 * top + bottom) / 3, (top + 2 * bottom) / 3))
    for seed in SEEDS:
        branch = OUT / f'seed{seed}' / CASE

        @torch.no_grad()
        def install_on_plane(params, optimizers, parents, donors):
            points = params['means'][parents].detach().cpu().numpy()
            distance = ((points[:, None] - rows.mean(0)[None]) ** 2).sum(axis=2)
            parent_order, column_order = linear_sum_assignment(distance)
            require(np.array_equal(parent_order, np.arange(len(parents))), 'Missing split pair')
            ids = torch.as_tensor(np.concatenate((parents, donors)), device='cuda')
            install(params, optimizers, parents, donors)
            original_scales = params['scales'][ids].exp().amax(1).cpu().tolist()
            positions = rows[:, column_order].reshape(-1, 3)
            params['means'][ids] = replay.f32(positions)
            params['scales'][ids] = params['scales'][ids].clamp(max=np.log(cap))
            scales = params['scales'][ids].exp().amax(1).cpu().tolist()
            freeze(branch / 'installation.json', {
                'row_ids': ids.cpu().tolist(), 'normal': normal.tolist(), 'center': center.tolist(),
                'positions': positions.tolist(), 'initial_sigma_cap': cap,
                'archived_strategy_post_split_max_sigmas': original_scales, 'installed_max_sigmas': scales,
            })

        with patch.object(replay.matrix, 'install_split', install_on_plane), patch.object(runner, 'RECIPE', Path(__file__)):
            runner.branch(scene, seed, CASE)
        receipt = read(branch / 'receipt.json')
        control = read(MATRIX / f'seed{seed}' / CASE / 'receipt.json')
        matched = ('photo_frames', 'start_sha256', 'schedule_sha256', 'split', 'gaussians', 'optimizer_steps',
                   'forward_renders', 'backward_passes', 'supplemental_unique_images')
        require(all(receipt[key] == control[key] for key in matched), f'Budget mismatch seed {seed}')
        schedule = read(branch.parent / 'schedule.json')
        events = replay.read_csv(branch / 'updates.csv')
        archived_events = replay.read_csv(MATRIX / f'seed{seed}' / CASE / 'updates.csv')
        replay.matrix.verify_timeline(events, schedule, receipt['photo_frames'], replay.WARM_UPDATES)
        require([r['original_frame'] for r in events] == [r['original_frame'] for r in archived_events],
                f'Original camera schedule mismatch seed {seed}')
        require(len(read(branch / 'installation.json')['row_ids']) == 32, 'Incomplete installation')
    freeze(OUT / 'score_release.json', {str(seed): {
        name: sha(OUT / f'seed{seed}' / CASE / name) for name in ('model.pt', 'receipt.json', 'installation.json')
    } for seed in SEEDS})


@torch.no_grad()
def training_views(scene):
    entries = read(AUDIT / 'training_views.json')[WORD]
    dims = tuple(scene.targets[WORD]['crop_size'])
    measurements = []
    for frame in FRAMES:
        entry = entries[str(frame)]
        mark = MARKS[WORD][str(frame)]['E/A']
        source = cv2.imread(str(AUDIT / f'{WORD}_{frame:05d}_source.png'))
        source_gap = gap_contrast(gray(source), *mark)
        (pose, k, _, _), size = scene.photo(WORD, frame)
        require(k.cpu().tolist() == entry['viewport_intrinsics'] and list(size) == entry['viewport_size'],
                'Changed replay viewport')
        panels = []
        for seed in SEEDS:
            row = [labeled(source, f'{frame} source', 3)]
            for arm, folder in (('Native', MATRIX), ('Archived Combined', MATRIX), ('Plane Combined', OUT)):
                case = 'AA' if arm == 'Native' else CASE
                branch = folder / f'seed{seed}' / case
                params = read_params(branch / 'model.pt')
                rgb = replay.render(params, pose, k, size)[0][0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                pred = transcript(read_patch(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), entry['quad_crop_xy'], dims), False)
                gap = gap_contrast(gray(image), *mark)
                measures = footprint(params, entry, mark, scene.quads[WORD])
                data = {'arm': arm, 'seed': seed, 'frame': frame, 'ocr': pred, 'source_gap_luma': source_gap,
                        'render_gap_luma': gap, **measures}
                if arm == 'Plane Combined':
                    installed = read(branch / 'installation.json')
                    ids = installed['row_ids']
                    normal = np.asarray(installed['normal'])
                    offsets = (params['means'][ids].cpu().numpy() - installed['center']) @ normal
                    data['split_child_final_median_abs_plane_offset'] = float(np.median(np.abs(offsets)))
                    data['split_child_final_median_max_sigma'] = float(params['scales'][ids].exp().amax(1).median())
                measurements.append(data)
                save(OUT, f'{WORD}_{frame:05d}_{seed}_{arm.replace(" ", "_")}.png', image)
                row.append(labeled(image, f'{seed} {arm}: {pred or "[empty]"}', 3))
            panels.append(np.hstack(row))
        save(OUT, f'{WORD}_{frame:05d}_comparison.png', np.vstack(panels))
    freeze(OUT / 'meats_training_views.json', measurements)


def score(scene):
    archive = read(MATRIX / 'development_decision.json')
    release = read(OUT / 'score_release.json')
    rows = []
    for seed in SEEDS:
        branch = OUT / f'seed{seed}' / CASE
        for name, digest in release[str(seed)].items():
            replay.matrix.check_file(branch / name, digest)
        replay.score_endpoint(scene, branch)
        original = MATRIX / f'seed{seed}'
        native = {r['frame']: float(r['off_target_psnr_db']) for r in replay.read_csv(original / 'AA/context.csv')}
        current = {r['frame']: float(r['off_target_psnr_db']) for r in replay.read_csv(branch / 'context.csv')}
        require(len(native) == len(current) == 25 and native.keys() == current.keys(), 'Unmatched context views')
        deltas = [current[f] - native[f] for f in native]
        mean, worst = fsum(deltas) / len(deltas), min(deltas)
        receipt = read(branch / 'receipt.json')
        control = next(r for r in archive['placements'][CASE]['seeds'] if r['seed'] == seed)
        charged = receipt['replay_seconds'] + control['compute_seconds'] - control['replay_seconds']
        reads = replay.read_csv(branch / 'text.csv')
        old_reads = replay.read_csv(original / CASE / 'text.csv')
        expected = {(word, str(frame)) for word in scene.words for frame in scene.roles[word]['score']}
        for group in (reads, old_reads):
            require(len(group) == 4 and {(r['target'], r['frame']) for r in group} == expected
                    and all(int(r['exact']) == (r['ocr'] == r['target']) for r in group), 'Invalid OCR rows')
        split = receipt['split']
        rows.append({'seed': seed, 'mean_db': mean, 'worst_db': worst, 'charged_seconds': charged,
                     'context_ok': isfinite(mean) and isfinite(worst) and mean >= -.1 and worst >= -.5,
                     'split_ok': not split['failed'] and split['realized_splits'] == 16,
                     'time_ok': isfinite(charged) and 0 <= charged <= 180,
                     'exact': sum(int(r['exact']) for r in reads), 'reads': reads, 'matched_control_reads': old_reads})
    exact = sum(row['exact'] for row in rows)
    passed = all(row['context_ok'] and row['split_ok'] and row['time_ok'] for row in rows)
    freeze(OUT / 'decision.json', {
        'development_only': True, 'step3_open': True, 'formal_stage5_complete': False,
        'design_sha256': sha(OUT / 'design.json'), 'release_sha256': sha(OUT / 'score_release.json'),
        'training_views_sha256': sha(OUT / 'meats_training_views.json'),
        'native': archive['native'], 'strongest_fixed': archive['strongest_fixed'],
        'matched_archived_combined': archive['placements'][CASE]['raw_exact'], 'variant': exact,
        'all_selected_guards': passed, 'lead_vs_native': exact - archive['native'],
        'lead_vs_strongest_fixed': exact - archive['strongest_fixed'],
        'headroom': passed and exact >= archive['native'] and exact > archive['strongest_fixed'], 'seeds': rows,
    })
    print(f'MEATS plane allocation: {exact}/12 room exact, guards: {passed}', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('sampling', 'allocation'))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.phase == 'sampling':
        sampling()
    else:
        scene = prepare()
        train(scene)
        training_views(scene)
        score(scene)
