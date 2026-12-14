"""Replicate Stage 3 on the qualified booth artifact and run fixed-topology controls."""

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
from probe_split_or_rescan_cap import COUNT, FIRST_EVENT, SCHEDULE_END, init_gaussians, optimizers_for
from register_split_or_rescan_stage2 import STAGE1, on_plane, project, read, sha, write
from run_split_or_rescan_stage3 import (
    HORIZONS, OUTPUT as STAGE3, PROBE, QUALIFICATION, csv_rows, f32, load_png, render,
    restore, save_crop, save_state, supplemental_view, update,
)
from run_split_or_rescan_stage4 import SEEDS, Selection, contribution, ranked_pool, update as weighted_update
from score_split_or_rescan_stage2 import centered_crop, ocr
from score_split_or_rescan_stage3 import crop_score, image, psnr, read_csv, room_mask
from stray_painter import camera_arrays


OUTPUT = STAGE3.with_name('stage4_booth_20261130')


class Booth:
    def __init__(self, output):
        self.size, self.images, self.cameras, _ = load_scan(STAGE1, load_mesh=False)
        self.views, self.ks, _ = camera_arrays(self.cameras, self.size)
        self.views_np, self.ks_np = self.views.cpu().numpy(), self.ks.cpu().numpy()
        self.ks_np[:, :2, 2] -= .5
        self.board_params = read(STAGE1 / 'initial_inputs.json')
        self.world = np.array(self.board_params['board']['plane_corners_world_m'])
        self.normal = np.array(self.board_params['board']['front_normal_world'])
        self.fit = self.cameras['fit']
        self.heldout = self.cameras['heldout']
        self.mask_by_frame = {}
        for row in self.board_params['fit_frames']:
            if 'target_mask' not in row:
                continue
            record = row['target_mask']
            mask = load_png(record['path'], record['sha256'], cv2.IMREAD_GRAYSCALE) > 0
            self.mask_by_frame[row['frame_id']] = torch.from_numpy(mask).cuda()
        self.handoff = read(QUALIFICATION / 'qualified_cameras.json')
        self.reference = read(QUALIFICATION / 'selected_reference.json')
        score_record = self.handoff['scoring_camera']
        self.score_camera = (f32(score_record['world_to_camera']), f32(score_record['gsplat_K_native']))
        self.source = cv2.imread(str(STAGE3 / 'source_crop.png'), cv2.IMREAD_GRAYSCALE)
        mask = load_png(self.reference['score_mask'], self.reference['score_mask_sha256'], cv2.IMREAD_GRAYSCALE)
        self.score_mask = cv2.warpPerspective(mask, np.asarray(self.reference['crop_homography_native']),
                                              tuple(self.reference['dimensions_px']), flags=cv2.INTER_NEAREST) > 0
        if not np.array_equal(self.score_mask, cv2.imread(str(STAGE3 / 'rectified_score_mask.png'), cv2.IMREAD_GRAYSCALE) > 0):
            raise ValueError('The rectified Stage 3 scoring mask changed')
        if ocr(self.source) != self.reference['answer']:
            raise ValueError('Stage 3 source OCR changed')
        self.photos = {}
        for group in ('targeted', 'extra_wide', 'unmatched_qualified'):
            for row in self.handoff[group]:
                pose, k, bounds, rgb, mask, inner = supplemental_view(row, self.size)[0]
                self.photos[row['frame_id']] = (pose, k, rgb, (bounds, mask, inner))
        self.output = output

    def fit_sample(self, frame):
        return self.views[frame], self.ks[frame], self.images[frame][None].float() / 255., None

    def support_samples(self):
        return [((self.views[idx], self.ks[idx], None, None), self.size, mask)
                for idx, mask in self.mask_by_frame.items()]

    def readability(self):
        folder = self.output / 'initial_readability'
        folder.mkdir(exist_ok=True)
        record = self.handoff['scoring_camera']
        scr_pose = np.asarray(record['world_to_camera'])[:3]
        scr_k = np.asarray(record['opencv_K'])
        src_uv = np.asarray(self.reference['polygon_native_px'])
        stroke_uv = np.asarray([row['endpoints_native_px'] for row in self.reference['stroke_samples']])
        crop_matrix = np.asarray(self.reference['crop_homography_native'])
        crop_size = tuple(self.reference['dimensions_px'])
        line_world = on_plane(src_uv, scr_pose, scr_k, self.world[0], self.normal)
        stroke_world = on_plane(stroke_uv.reshape(-1, 2), scr_pose, scr_k, self.world[0], self.normal)
        expected = cv2.perspectiveTransform(src_uv[None], crop_matrix)[0]
        rows = []
        for frame in self.mask_by_frame:
            view, k = self.views_np[frame, :3], self.ks_np[frame]
            uv, z = project(line_world, view, k)
            stroke, _ = project(stroke_world, view, k)
            valid = bool((z > .05).all() and (uv >= 0).all() and (uv < np.array(self.size) - 1).all())
            labels = np.zeros(self.size[::-1], dtype=np.uint8)
            if valid:
                cv2.fillConvexPoly(labels, np.rint(uv).astype(np.int32), 1)
            board_coverage = float(np.count_nonzero(labels & self.mask_by_frame[frame].cpu().numpy()) / max(1, labels.sum()))
            failure = '' if valid and board_coverage >= .90 else 'scoring line lacks 90% support in frozen initial mask'
            raw = ''
            crop_hash = ''
            if not failure:
                homography = cv2.getPerspectiveTransform(uv.astype(np.float32), expected.astype(np.float32))
                rgb = np.asarray(self.images.native[frame])
                gray = centered_crop(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), homography, crop_size)
                path = folder / f'{frame:06}.png'
                image(path, gray)
                raw = ocr(gray)
                crop_hash = sha(path)
            width = np.linalg.norm(np.diff(stroke.reshape(-1, 2, 2), axis=1)[:, 0], axis=1)
            rows.append({'frame': frame, 'median_projected_stroke_px': float(np.median(width)),
                         'valid_line_fraction': board_coverage, 'ocr_raw': raw,
                         'ocr_exact': int(raw == self.reference['answer']) if not failure else '',
                         'crop_sha256': crop_hash, 'failure_reason': failure})
        csv_rows(self.output / 'initial_readability.csv', rows)

    def supplemental_readability(self):
        folder = self.output / 'supplemental_readability'
        folder.mkdir(exist_ok=True)
        calibration = {row['frame']: row for row in read(QUALIFICATION / 'pose_qualification.json')}
        src_uv = np.asarray(self.reference['polygon_native_px'])
        expected = cv2.perspectiveTransform(src_uv[None], np.asarray(self.reference['crop_homography_native']))[0]
        rows = []
        groups = {'targeted': self.handoff['targeted'], 'extra_wide': self.handoff['extra_wide'],
                  'qualified_reserve': self.handoff['unmatched_qualified']}
        for group, records in groups.items():
            for record in records:
                frame = record['frame_id']
                geometry = calibration[frame]
                uv = np.asarray(geometry['line_crop_native'], dtype=np.float32)
                transform = cv2.getPerspectiveTransform(uv, expected.astype(np.float32))
                gray = load_png(record['image_path'], record['image_file_sha256'], cv2.IMREAD_GRAYSCALE)
                crop = centered_crop(gray, transform, tuple(self.reference['dimensions_px']))
                path = folder / f'{frame:06}.png'
                image(path, crop)
                raw = ocr(crop)
                rows.append({'group': group, 'frame': frame, 'ocr_raw': raw, 'ocr_exact': int(raw == self.reference['answer']),
                             'projected_median_stroke_px': geometry['median_stroke_px'],
                             'local_pose_median_px': geometry['near_line']['median'], 'crop_sha256': sha(path)})
        csv_rows(self.output / 'supplemental_readability.csv', rows)

    @torch.no_grad()
    def score_room(self, params):
        rows = []
        for frame in self.heldout:
            rgb = self.images[frame][None].float() / 255.
            pred, _, _ = render(params, self.views[frame], self.ks[frame], self.size)
            error = ((rgb - pred.clamp(0, 1)) ** 2).mean(dim=-1)[0]
            mask = room_mask(self.size, self.views_np[frame], self.ks_np[frame], self.world)
            outside = torch.from_numpy(mask).cuda()
            rows.append({'frame': int(frame), 'room_psnr_db': psnr(float(error.mean())),
                         'off_target_psnr_db': psnr(float(error[outside].mean())),
                         'off_target_valid_pixels': int(mask.sum())})
        return rows


def prefix(folder, booth, strategy, seed):
    if seed == 43:
        source = PROBE / 'before_first_refinement.pt'
        if read(PROBE / 'summary.json')['pre_event_sha256'] != sha(source):
            raise ValueError('Archived pre-event checkpoint hash differs')
        with np.load(STAGE3 / 'allocation.npz') as record:
            pool = record['target_rank'].copy()
        with np.load(STAGE3 / 'B/growth_ids.npz') as record:
            np.savez_compressed(folder / 'allocation.npz', pool=pool, eligible=record['eligible'],
                                native=record['native'], displaced=record['displaced'])
        return source, np.load(PROBE / 'training_sequence.npy')
    source = folder / 'before_event.pt'
    if (folder / 'prefix.json').exists():
        if sha(source) != read(folder / 'prefix.json')['checkpoint_sha256']:
            raise ValueError('The real seed checkpoint changed')
        return source, np.load(folder / 'sequence.npy')
    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sequence = np.concatenate([rng.permutation(booth.fit) for _ in range(math.ceil(SCHEDULE_END / len(booth.fit)))])[:SCHEDULE_END]
    np.save(folder / 'sequence.npy', sequence)
    params = init_gaussians(rng)
    opt = optimizers_for(params)
    center = booth.cameras['positions_m'][booth.fit]
    state = strategy.initialize_state(float(1.1 * np.linalg.norm(center - center.mean(axis=0), axis=1).max()))
    for step, frame in enumerate(sequence[:FIRST_EVENT + 1]):
        update(step, params, opt, booth.fit_sample(int(frame)), booth.size, (strategy, state))
    save_state(source, params, opt, state, rng, FIRST_EVENT)
    total, mass = contribution(params, booth.support_samples())
    total4, mass4 = contribution(params, booth.support_samples(), 4)
    grad = (state['grad2d'] / state['count'].clamp_min(1)).cpu().numpy()
    receipt = Selection()
    strategy._apply_refinement(params, opt, state, FIRST_EVENT, scene=receipt)
    native = receipt.realized
    eligible = receipt.event['eligible_ids'].numpy()
    counts = state['growth_history'][-1]
    if not (len(eligible) > len(native) == 64 and not counts['pruned'] and not counts['duplicated']):
        raise ValueError(f'Unmatched real refinement, seed {seed}: {counts}')
    pool, resp = ranked_pool(eligible, native, total, mass, grad)
    pool4, _ = ranked_pool(eligible, native, total4, mass4, grad)
    free = native[mass[native] == 0]
    displaced = free[np.lexsort((free, receipt.scores[free]))][:16]
    np.savez_compressed(folder / 'allocation.npz', pool=pool, pool4=pool4, eligible=eligible,
                        native=native, displaced=displaced, total_mass=total, target_mass=mass,
                        responsibility=resp, mean_absgrad=grad)
    write(folder / 'prefix.json', {'checkpoint_sha256': sha(source), 'sequence_sha256': sha(folder / 'sequence.npy'),
                                  'growth': counts, 'target_pool': len(pool), 'target_pool_k4': len(pool4),
                                  'replaceable': len(free), 'top16_k4_k8_overlap': len(set(pool[:16]) & set(pool4[:16])),
                                  'wall_seconds': time.perf_counter() - start})
    print(f'Booth seed {seed} prefix: {len(eligible)} eligible, {len(pool)} target pool, {len(free)} replaceable')
    return source, sequence


def branch(folder, booth, strategy, seed, arm, source, sequence, alloc):
    path = folder / arm
    if (path / 'receipt.json').exists() or (path / 'failure.json').exists():
        return
    path.mkdir(exist_ok=False)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)
    params, opt, state = restore(source, rng)
    adapt = arm in 'BDH'
    seed_h = seed * 10007 + 199
    pool, replaceable = alloc['pool'], alloc['displaced']
    agreement = 'pool4' not in alloc or len(set(pool[:16]) & set(alloc['pool4'][:16])) >= 14
    if adapt and (len(pool) < 16 or len(replaceable) < 16 or not agreement):
        write(path / 'failure.json', {'seed': seed, 'arm': arm, 'target_pool': len(pool), 'replaceable': len(replaceable),
                                     'k4_k8_agreement': agreement, 'reason': 'Stage 3 allocation feasibility gate'})
        print(f'Booth {seed}/{arm} allocation infeasible')
        return
    add = (np.random.default_rng(seed_h).choice(pool, 16, replace=False) if arm == 'H' else pool[:16]) if adapt else []
    drop = replaceable if adapt else []
    counts = {'before': COUNT, 'after': COUNT, 'split': 0, 'pruned': 0, 'duplicated': 0}
    if arm not in 'FG':
        receipt = Selection(add, drop)
        strategy._apply_refinement(params, opt, state, FIRST_EVENT, scene=receipt)
        counts = state['growth_history'][-1]
        if (not np.array_equal(receipt.event['selected_split_ids'].numpy(), alloc['native'])
                or not np.array_equal(receipt.event['eligible_ids'].numpy(), alloc['eligible'])
                or counts['split'] != 64 or counts['pruned'] or counts['duplicated']):
            raise ValueError(f'Unmatched booth fork in seed {seed} arm {arm}')
    lines = []
    camera_order = hashlib.sha256()
    exposures = Counter()
    weighted_updates = 0
    for horizon in range(1001):
        if horizon in HORIZONS:
            crop = path / f'crop_{horizon:04}.png'
            save_crop(crop, params, booth.score_camera, booth.reference, booth.size)
            lines.append({'horizon': horizon, 'reference_sha256': sha(STAGE3 / 'source_crop.png'),
                          **crop_score(crop, booth.source, booth.score_mask, booth.reference['answer'])})
        if horizon == 1000:
            break
        step = FIRST_EVENT + horizon + 1
        frame = int(sequence[step])
        reserve = (horizon + 1) % 10 == 0 and arm in ('C', 'D', 'E', 'C_sharp')
        role = 'initial'
        if reserve:
            group = 'extra_wide' if arm == 'E' else 'targeted'
            pair = (horizon // 10) % 2
            frame = 976 if arm == 'C_sharp' and pair == 1 else booth.handoff[group][pair]['frame_id']
            sample = booth.photos[frame]
            role = group
        else:
            sample = booth.fit_sample(frame)
        exposures[(role, frame)] += 1
        camera_order.update(f'{step},{role},{frame}\n'.encode())
        if arm == 'G' and frame in booth.mask_by_frame:
            mask = booth.mask_by_frame[frame]
            weighted_update(step, params, opt, sample, booth.size, mask=(mask, mask), weighted=True)
            weighted_updates += 1
        else:
            update(step, params, opt, sample, booth.size)
    if counts['after'] != len(params['means']):
        raise ValueError('The booth continuation changed population after the fork')
    rooms = booth.score_room(params)
    csv_rows(path / 'detail.csv', lines)
    csv_rows(path / 'room.csv', rooms)
    if arm in ('A', 'B', 'C', 'D', 'C_sharp'):
        torch.save({key: value.detach().cpu() for key, value in params.items()}, path / 'final_params.pt')
    write(path / 'receipt.json', {'seed': seed, 'arm': arm, 'updates': 1000, 'weighted_updates': weighted_updates,
                                  'growth': counts, 'start_checkpoint_sha256': sha(source),
                                  'exposures': [{'role': role, 'frame': frame, 'updates': n}
                                                for (role, frame), n in sorted(exposures.items())],
                                  'camera_order_sha256': camera_order.hexdigest(),
                                  'h_seed': seed_h if arm == 'H' else None, 'added': np.asarray(add, dtype=int).tolist(),
                                  'displaced': np.asarray(drop, dtype=int).tolist(),
                                  'peak_vram_allocated_bytes': torch.cuda.max_memory_allocated(),
                                  'peak_vram_reserved_bytes': torch.cuda.max_memory_reserved(),
                                  'wall_seconds': time.perf_counter() - start})
    print(f'Booth {seed}/{arm}: exact {lines[-1]["ocr_exact"]}, SSIM {lines[-1]["ssim"]:.5f}, {time.perf_counter() - start:.1f}s')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checked = read(STAGE3 / 'verification.json')
    for name in ('protocol.json', 'line_scores.csv', 'room_scores.csv', 'allocation.npz', 'B/growth_ids.npz'):
        if not checked['matched_experiment_verified'] or checked['payload_sha256'][name] != sha(STAGE3 / name):
            raise ValueError(f'Changed Stage 3 payload {name}')
    booth = Booth(output)
    if not (output / 'initial_readability.csv').exists():
        booth.readability()
    booth.supplemental_readability()
    if args.audit_only:
        return
    photo_audit = {int(row['frame']): row for row in read_csv(output / 'supplemental_readability.csv')}
    sharp_frames = (912, 976)
    if not all(photo_audit[frame]['ocr_exact'] == '1' and frame in booth.photos for frame in sharp_frames):
        raise ValueError('The diagnostic photo swap requires two independently readable, pose-qualified crops')
    configuration = read(PROBE / 'protocol.json')['strategy']
    protocol = {'seeds': SEEDS, 'arms': list('ABCDEFGH'), 'source_stage3': str(STAGE3), 'reused_seed43_arms': list('ABCDE'),
                'source_stage3_verification_sha256': sha(STAGE3 / 'verification.json'),
                'strategy': configuration, 'fit_count': len(booth.fit), 'heldout_count': len(booth.heldout),
                'stages': '601 fit updates then 1000-window after the native step 600 event',
                'weighted_G': 'F plus 0.4 mean L1 on seven verified stage 1 panel masks when those fit images are drawn',
                'posthoc_photo_package_diagnostic': {'arm': 'C_sharp', 'photo_frames': sharp_frames, 'replaced_frame': 944,
                                                      'per_photo_updates': 50, 'updates': 1000},
                'crop_source_sha256': sha(STAGE3 / 'source_crop.png'), 'score_mask_sha256': sha(QUALIFICATION / 'score_mask.png'),
                'revisit_capture_minutes': None, 'revisit_cost_status': 'archived two-photo packages; no prospective timing',
                'training_script_sha256': sha(Path(__file__))}
    write(output / 'protocol.json', protocol)
    strategy = BudgetStrategy(**configuration)
    for seed in args.seeds:
        folder = output / f'seed{seed}'
        folder.mkdir(exist_ok=True)
        source, sequence = prefix(folder, booth, strategy, seed)
        with np.load(folder / 'allocation.npz') as data:
            alloc = dict(data)
        arms = (*(list('FGH') if seed == 43 else list('ABCDEFGH')), 'C_sharp')
        for arm in arms:
            branch(folder, booth, strategy, seed, arm, source, sequence, alloc)
    write(output / 'complete.json', {'finished_seeds': args.seeds})


if __name__ == '__main__':
    main()
