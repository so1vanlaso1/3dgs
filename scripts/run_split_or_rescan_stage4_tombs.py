"""Run the paired A–E comparison on the readable Ancient Tombs title."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from gsplat.strategy import BudgetStrategy
from iphone_rescan_a05 import load_scan
from prepare_split_or_rescan_stage4_tombs import OUTPUT as PREPARED, PHOTO_IDS, SCREEN
from probe_split_or_rescan_cap import COUNT, FIRST_EVENT, SCHEDULE_END, optimizers_for
from probe_split_or_rescan_stage4_tombs import initialize, references, scores
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_stage3 import PROBE, csv_rows, render, restore, save_state, update
from run_split_or_rescan_stage4 import SEEDS, Selection, contribution, ranked_pool
from score_split_or_rescan_stage3 import psnr, read_csv, room_mask
from stray_painter import camera_arrays


OUTPUT = PREPARED.with_name('stage4_tombs_paired_20261130')
ARMS = 'ABCDE'


class Exhibit:
    def __init__(self, run, output, gate):
        self.run = run
        self.size, self.images, self.cameras, _ = load_scan(run, load_mesh=False)
        self.views, self.ks, _ = camera_arrays(self.cameras, self.size)
        self.poses_np, self.ks_np = self.views.cpu().numpy(), self.ks.cpu().numpy()
        self.ks_np[:, :2, 2] -= .5
        self.fit, self.heldout = self.cameras['fit'], self.cameras['heldout']
        self.panel = np.asarray(gate['panel_world'])
        self.references = references(gate, output)
        inputs = read(SCREEN / 'metric_flow_expanded/metric_screen.json')['cameras']
        self.photos, self.photo_ledger = {}, []
        for role in ('targeted', 'wide'):
            for frame in PHOTO_IDS[role]:
                pose = np.asarray(inputs[str(frame)]['pose'])
                k = np.asarray(inputs[str(frame)]['k_opencv'])
                uv, z = project(self.panel, pose, k)
                if (z <= .05).any():
                    raise ValueError(f'Board lies outside camera half space for {frame}')
                mask = np.zeros(self.size[::-1], dtype=np.uint8)
                cv2.fillConvexPoly(mask, np.rint(uv).astype(np.int32), 255)
                inner = cv2.erode(mask, np.ones((11, 11), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                if inner.sum() < 1000:
                    raise ValueError(f'Insufficient interior support for the archived RGB frame {frame}')
                path = SCREEN / 'metric_pose_screen' / f'{frame:06}.png'
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                x, y, w, h = cv2.boundingRect(mask)
                limits = np.s_[max(y - 5, 0):y + h + 5, max(x - 5, 0):x + w + 5]
                rgb = cv2.cvtColor(bgr[limits], cv2.COLOR_BGR2RGB)
                matrix = np.eye(4)
                matrix[:3] = pose
                k[:2, 2] += .5
                self.photos[frame] = (torch.as_tensor(matrix, dtype=torch.float32, device='cuda'),
                                      torch.as_tensor(k, dtype=torch.float32, device='cuda'),
                                      torch.as_tensor(rgb, dtype=torch.float32, device='cuda')[None] / 255.,
                                      (limits, torch.from_numpy((mask[limits] > 0).copy()).cuda(),
                                       torch.from_numpy(inner[limits].copy()).cuda()))
                self.photo_ledger.append({'role': role, 'frame': frame, 'rgb_sha256': sha(path),
                                          'target_pixels': int(np.count_nonzero(mask)), 'valid_ssim_pixels': int(inner.sum()),
                                          'held_out_pose_check': inputs[str(frame)]['title_checks']})
        self.support_views = []
        for frame in self.fit[::max(1, len(self.fit) // 7)][:7]:
            mask = cv2.imread(str(run / 'fit_masks' / f'{frame:06}.png'), cv2.IMREAD_GRAYSCALE) > 0
            self.support_views.append(((self.views[frame], self.ks[frame], None, None), self.size, torch.from_numpy(mask).cuda()))

    def fit_sample(self, frame):
        return self.views[frame], self.ks[frame], self.images[frame][None].float() / 255., None

    @torch.no_grad()
    def room_score(self, params):
        rows = []
        for frame in self.heldout:
            rgb = self.images[frame][None].float() / 255.
            pred, _, _ = render(params, self.views[frame], self.ks[frame], self.size)
            error = ((rgb - pred.clamp(0, 1)) ** 2).mean(dim=-1)[0]
            mask = room_mask(self.size, self.poses_np[frame], self.ks_np[frame], self.panel)
            check = torch.from_numpy(mask).cuda()
            rows.append({'frame': int(frame), 'off_target_psnr_db': psnr(float(error[check].mean())),
                         'room_psnr_db': psnr(float(error.mean())), 'off_target_valid_pixels': int(mask.sum())})
        return rows


def native_event(strategy, params, opt, state, observer):
    # Use native eligibility, scores and split operator. Skip pruning in every paired arm.
    duplicates, split = strategy._grow_gs(params, opt, state, FIRST_EVENT, scene=observer)
    if duplicates or split != 64 or len(params['means']) != COUNT + 64:
        raise ValueError(f'Binding matched-count condition failed with {duplicates} duplicates and {split} splits')
    counts = {**state['growth_history'][-1], 'pruned': 0, 'after': len(params['means'])}
    if counts['eligible'] <= split:
        raise ValueError('Split selection did not bind')
    return counts


def prefix(folder, seed, exhibit, strategy):
    frozen = folder / 'prefix.json'
    source = folder / 'before_event.pt'
    if frozen.exists():
        config = read(frozen)
        source = Path(config['checkpoint'])
        if sha(source) != config['checkpoint_sha256']:
            raise ValueError(f'Changed prefix checkpoint for seed {seed}')
        return source, np.load(folder / 'sequence.npy')
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if seed == 43:
        probe = exhibit.run / 'native_control'
        source = probe / 'before_event.pt'
        if sha(source) != read(probe / 'receipt.json')['frozen_checkpoint_sha256']:
            raise ValueError('Changed title native control handoff')
        sequence = np.load(probe / 'sequence.npy')
        params, opt, state = restore(source, rng)
    else:
        sequence = np.concatenate([rng.permutation(exhibit.fit) for _ in range(math.ceil(SCHEDULE_END / len(exhibit.fit)))])[:SCHEDULE_END]
        params = initialize(exhibit.run / 'geometry', rng)
        opt = optimizers_for(params)
        centers = exhibit.cameras['positions_m'][exhibit.fit]
        state = strategy.initialize_state(float(1.1 * np.linalg.norm(centers - centers.mean(axis=0), axis=1).max()))
        for step, frame in enumerate(sequence[:FIRST_EVENT + 1]):
            update(step, params, opt, exhibit.fit_sample(int(frame)), exhibit.size, (strategy, state))
        save_state(source, params, opt, state, rng, FIRST_EVENT)
    np.save(folder / 'sequence.npy', sequence)
    csv_rows(folder / 'pre_detail.csv', scores(folder, params, exhibit.references, exhibit.size, -1))
    total, mass = contribution(params, exhibit.support_views)
    total4, mass4 = contribution(params, exhibit.support_views, 4)
    gradient = (state['grad2d'] / state['count'].clamp_min(1)).cpu().numpy()
    receipt = Selection()
    growth = native_event(strategy, params, opt, state, receipt)
    native = receipt.realized
    eligible = receipt.event['eligible_ids'].numpy()
    rank, resp = ranked_pool(eligible, native, total, mass, gradient)
    rank4, _ = ranked_pool(eligible, native, total4, mass4, gradient)
    displaced = native[np.lexsort((native, receipt.scores[native], resp[native]))][:16]
    overlap = len(set(rank[:16]) & set(rank4[:16]))
    np.savez_compressed(folder / 'allocation.npz', native=native, eligible=eligible, pool=rank, pool4=rank4,
                        displaced=displaced, target_mass=mass, total_mass=total, responsibility=resp, average_gradient=gradient)
    write(frozen, {'seed': seed, 'checkpoint': str(source), 'checkpoint_sha256': sha(source), 'growth': growth,
                   'eligible_pool': len(rank), 'top16_k4_k8_overlap': overlap,
                   'native_board_supported': int(((total[native] >= 1) & (resp[native] >= .01)).sum()),
                   'displaced_board_supported': int(((total[displaced] >= 1) & (resp[displaced] >= .01)).sum()),
                   'wall_seconds': time.perf_counter() - started})
    print(f'Tombs {seed}: {len(eligible)} eligible, {len(rank)} target pool, K4/K8 {overlap}/16')
    return source, sequence


def branch(folder, seed, arm, exhibit, strategy, source, sequence):
    out = folder / arm
    if (out / 'receipt.json').exists() or (out / 'failure.json').exists():
        return
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)
    with np.load(folder / 'allocation.npz') as frozen:
        alloc = dict(frozen)
    if arm in 'BD' and (len(alloc['pool']) < 16 or read(folder / 'prefix.json')['top16_k4_k8_overlap'] < 14):
        write(out / 'failure.json', {'arm': arm, 'seed': seed, 'reason': 'insufficient reproducible eligible panel parents'})
        print(f'Tombs {seed}/{arm} infeasible')
        return
    add = alloc['pool'][:16] if arm in 'BD' else []
    drop = alloc['displaced'] if arm in 'BD' else []
    params, opt, state = restore(source, rng)
    selection = Selection(add, drop)
    growth = native_event(strategy, params, opt, state, selection)
    if (not np.array_equal(selection.event['selected_split_ids'], alloc['native'])
            or not np.array_equal(selection.event['eligible_ids'], alloc['eligible'])):
        raise ValueError(f'Tombs fork replay differed for {seed}/{arm}')
    details = scores(out, params, exhibit.references, exhibit.size, 0)
    order = hashlib.sha256()
    exposures = Counter()
    for horizon in range(1, 1001):
        step = FIRST_EVENT + horizon
        if arm in 'CDE' and horizon % 10 == 0:
            role = 'wide' if arm == 'E' else 'targeted'
            frame = PHOTO_IDS[role][((horizon // 10) - 1) % 2]
            sample = exhibit.photos[frame]
        else:
            role, frame = 'initial', int(sequence[step])
            sample = exhibit.fit_sample(frame)
        exposures[role, frame] += 1
        order.update(f'{step},{role},{frame}\n'.encode())
        loss = update(step, params, opt, sample, exhibit.size)
        if horizon in (100, 500, 1000):
            details.extend(scores(out, params, exhibit.references, exhibit.size, horizon))
    if not np.isfinite(loss) or len(params['means']) != COUNT + 64:
        raise ValueError(f'Invalid endpoint state {seed}/{arm}')
    csv_rows(out / 'detail.csv', details)
    csv_rows(out / 'room.csv', exhibit.room_score(params))
    write(out / 'receipt.json', {'seed': seed, 'arm': arm, 'growth': growth, 'updates': 1000,
                                  'source_checkpoint_sha256': sha(source), 'camera_order_sha256': order.hexdigest(),
                                  'exposures': [{'role': k[0], 'frame': k[1], 'updates': n} for k, n in sorted(exposures.items())],
                                  'added': np.asarray(add, dtype=int).tolist(), 'displaced': np.asarray(drop, dtype=int).tolist(),
                                  'wall_seconds': time.perf_counter() - started,
                                  'peak_vram_allocated_bytes': torch.cuda.max_memory_allocated(),
                                  'peak_vram_reserved_bytes': torch.cuda.max_memory_reserved()})
    final = [row for row in details if row['horizon'] == 1000]
    print(f'Tombs {seed}/{arm}: {sum(row["ocr_exact"] for row in final)}/2 exact, '
          f'SSIM {np.mean([row["ssim"] for row in final]):.5f}, {time.perf_counter() - started:.1f}s')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output
    control = read(args.input / 'native_control/receipt.json')
    gate = read(args.input / 'gate.json')
    if not control['title_weak_at_end'] or not gate['passed']:
        raise ValueError('The second artifact does not have both readable fit images and a failing native endpoint view')
    out.mkdir(exist_ok=True, parents=True)
    exhibit = Exhibit(args.input, out, gate)
    configuration = read(PROBE / 'protocol.json')['strategy']
    strategy = BudgetStrategy(**configuration)
    write(out / 'protocol.json', {'seeds': SEEDS, 'arms': list(ARMS), 'strategy': configuration,
                                  'growth': 'one native Long-Axis event; pruning skipped at this fork for all arms',
                                  'role_frames': PHOTO_IDS, 'supplemental': exhibit.photo_ledger,
                                  'fit': exhibit.fit.tolist(), 'heldout': exhibit.heldout.tolist(),
                                  'source_gate_sha256': sha(args.input / 'gate.json'),
                                  'script_sha256': sha(Path(__file__)), 'capture_cost': 'archive simulation; pass time not measured'})
    for seed in SEEDS:
        folder = out / f'seed{seed}'
        folder.mkdir(exist_ok=True)
        source, sequence = prefix(folder, seed, exhibit, strategy)
        for arm in ARMS:
            branch(folder, seed, arm, exhibit, strategy, source, sequence)
    write(out / 'complete.json', {'seeds': SEEDS, 'arms': list(ARMS)})


if __name__ == '__main__':
    main()
