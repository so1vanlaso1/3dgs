"""Check whether the independently readable Ancient Tombs title is weak under native A."""

import argparse
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from gsplat.strategy import BudgetStrategy
from iphone_rescan_a05 import load_scan
from prepare_split_or_rescan_stage4_tombs import OUTPUT, PHOTO_IDS, SCREEN
from probe_split_or_rescan_cap import COUNT, FIRST_EVENT, SCHEDULE_END, SEED, optimizers_for
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_stage3 import PROBE, csv_rows, f32, save_crop, save_state, update
from run_split_or_rescan_stage4 import Selection, contribution, ranked_pool
from score_split_or_rescan_stage2 import centered_crop, ocr
from score_split_or_rescan_stage3 import crop_score, image
from stray_painter import camera_arrays
from stray_quality_bootstrap import seed_tiles


def initialize(folder, rng):
    area, initial = seed_tiles(folder, COUNT, rng)
    tangent = .65 * math.sqrt(area / COUNT)
    normal = min(.002, .15 * tangent)
    scale = np.asarray([tangent, tangent, normal]) * initial['relative_spacing'].clip(.55, 1.2)[:, None]
    return torch.nn.ParameterDict({'means': f32(initial['points']), 'quats': f32(initial['quats']),
                                   'scales': f32(np.log(scale)), 'opacities': torch.full((COUNT,), math.log(.3 / .7), device='cuda'),
                                   'sh0': ((f32(initial['rgb']) - .5) / .28209479177387814)[:, None],
                                   'shN': torch.zeros((COUNT, 15, 3), device='cuda')})


def references(gate, out):
    audit = read(SCREEN / 'metric_flow_expanded/metric_screen.json')['cameras']
    world = np.asarray(gate['title_world'])
    destination = np.float32([[0, 0], [619, 0], [619, 74], [0, 74]])
    rows = []
    for frame in PHOTO_IDS['score']:
        record = audit[str(frame)]
        pose, k = np.asarray(record['pose']), np.asarray(record['k_opencv'])
        uv, _ = project(world, pose, k)
        transform = cv2.getPerspectiveTransform(uv.astype(np.float32), destination)
        path = SCREEN / 'metric_pose_screen' / f'{frame:06}.png'
        reference = centered_crop(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), transform, (620, 75))
        expected = gate['title_answer']
        if ocr(reference) != expected:
            raise ValueError(f'Archived title score image {frame} failed exact source OCR')
        source = out / f'source_{frame:06}.png'
        image(source, reference)
        k_splat = k.copy()
        k_splat[:2, 2] += .5
        pose_h = np.eye(4)
        pose_h[:3] = pose
        rows.append((frame, (f32(pose_h), f32(k_splat)), reference, {'crop_homography_native': transform.tolist(),
                                                                   'dimensions_px': [620, 75], 'answer': expected,
                                                                   'reference_crop_sha256': sha(source)}))
    return rows


def scores(out, params, refs, size, step):
    rows = []
    for frame, camera, reference, receipt in refs:
        path = out / f'{step:04}_{frame:06}.png'
        save_crop(path, params, camera, receipt, size)
        rows.append({'frame': frame, 'horizon': step, 'reference_crop_sha256': receipt['reference_crop_sha256'],
                     **crop_score(path, reference, np.ones(reference.shape, bool), receipt['answer'])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.input
    gate = read(run / 'gate.json')
    if not gate['passed'] or sha(run / 'geometry/metrics.json') != gate['geometry_metrics_sha256']:
        raise ValueError('Fit-only Ancient Tombs data did not pass preparation')
    out = run / 'native_control'
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    size, images, cameras, _ = load_scan(run, load_mesh=False)
    views, ks, _ = camera_arrays(cameras, size)
    ref = references(gate, out)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    fit = cameras['fit']
    sequence = np.concatenate([rng.permutation(fit) for _ in range(math.ceil(SCHEDULE_END / len(fit)))])[:SCHEDULE_END]
    np.save(out / 'sequence.npy', sequence)
    strategy = BudgetStrategy(**read(PROBE / 'protocol.json')['strategy'])
    params = initialize(run / 'geometry', rng)
    opt = optimizers_for(params)
    position = cameras['positions_m'][fit]
    state = strategy.initialize_state(float(1.1 * np.linalg.norm(position - position.mean(axis=0), axis=1).max()))

    def sample(frame):
        return views[frame], ks[frame], images[frame][None].float() / 255., None

    for step, frame in enumerate(sequence[:FIRST_EVENT + 1]):
        update(step, params, opt, sample(int(frame)), size, (strategy, state))
    scores_pre = scores(out, params, ref, size, -1)
    checkpoint = out / 'before_event.pt'
    save_state(checkpoint, params, opt, state, rng, FIRST_EVENT)
    local = []
    for frame in fit[::max(1, len(fit) // 7)][:7]:
        mask = cv2.imread(str(run / 'fit_masks' / f'{frame:06}.png'), cv2.IMREAD_GRAYSCALE) > 0
        local.append(((views[frame], ks[frame], None, None), size, torch.from_numpy(mask).cuda()))
    total, mass = contribution(params, local)
    grad = (state['grad2d'] / state['count'].clamp_min(1)).cpu().numpy()
    selection = Selection()
    strategy._apply_refinement(params, opt, state, FIRST_EVENT, scene=selection)
    growth = state['growth_history'][-1]
    native = selection.realized
    eligible = selection.event['eligible_ids'].numpy()
    pool, resp = ranked_pool(eligible, native, total, mass, grad)
    displaced = native[np.lexsort((native, selection.scores[native], resp[native]))]
    np.savez_compressed(out / 'allocation.npz', native=native, eligible=eligible, pool=pool, displacement=displaced,
                        target_mass=mass, total_mass=total, responsibility=resp, absgrad=grad)
    rows = scores_pre + scores(out, params, ref, size, 0)
    for horizon in range(1, 1001):
        step = FIRST_EVENT + horizon
        update(step, params, opt, sample(int(sequence[step])), size)
        if horizon in (100, 500, 1000):
            rows.extend(scores(out, params, ref, size, horizon))
            print(f'Ancient Tombs A: {horizon} updates')
    csv_rows(out / 'title_scores.csv', rows)
    at_end = [row for row in rows if row['horizon'] == 1000]
    exact = sum(row['ocr_exact'] for row in at_end)
    write(out / 'receipt.json', {'seed': SEED, 'prefix_updates': FIRST_EVENT + 1, 'continuation_updates': 1000,
                                 'exact_final': exact, 'score_views': len(at_end), 'known_readable_fit_views': len(gate['exact_fit_title']),
                                 'title_weak_at_end': exact < len(at_end), 'growth': growth, 'target_pool': len(pool),
                                 'frozen_checkpoint_sha256': sha(checkpoint), 'room_scope': gate['room_scope'],
                                 'peak_vram_bytes': torch.cuda.max_memory_allocated(), 'wall_seconds': time.perf_counter() - start})
    print(f'Ancient Tombs A ended with {exact}/{len(at_end)} exact reference titles.')


if __name__ == '__main__':
    main()
