"""Run the shared-budget Stage 4 room comparisons from common paired checkpoints."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch

from gsplat.strategy import BudgetStrategy
from iphone_rescan_a05 import load_scan
from prepare_split_or_rescan_joint import OUTPUT
from probe_split_or_rescan_cap import COUNT, FIRST_EVENT, SCHEDULE_END, optimizers_for
from probe_split_or_rescan_stage4_tombs import initialize, scores
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_stage3 import PROBE, csv_rows, f32, render, restore, save_state, update
from run_split_or_rescan_stage4 import SEEDS, Selection, contribution, ranked_pool
from run_split_or_rescan_stage4_tombs import native_event
from score_split_or_rescan_stage2 import centered_crop, ocr
from score_split_or_rescan_stage3 import image, psnr, room_mask
from stray_painter import camera_arrays


PANELS = ('tombs', 'mummy')
CASES = ('AA', 'CA', 'AC', 'BC', 'CB', 'BA', 'AB', 'BB', 'DA', 'AD', 'EA', 'AE', 'BE', 'EB')
DOSE = 16
WALL_CAP_S = 180.
PASS_CAP_S = 4.


def gpu_camera(record):
    pose, k = np.eye(4), np.asarray(record['k_opencv']).copy()
    pose[:3] = record['pose']
    k[:2, 2] += .5
    return f32(pose), f32(k)


class JointRoom:
    def __init__(self, root, out, setup):
        self.size, self.images, self.cameras, _ = load_scan(root, load_mesh=False)
        self.fit, self.room = self.cameras['fit'], self.cameras['heldout']
        self.views, self.ks, _ = camera_arrays(self.cameras, self.size)
        self.views_np, self.ks_np = self.views.cpu().numpy(), self.ks.cpu().numpy()
        self.ks_np[:, :2, 2] -= .5
        self.setup = setup['panels']
        self.surfaces = [np.asarray(self.setup[name]['panel_world']) for name in PANELS]
        self.photos, self.refs, self.support, self.photo_ledger = {}, {}, {}, []
        source = out / 'references'
        source.mkdir(exist_ok=True)
        for name, surface in zip(PANELS, self.surfaces):
            panel = self.setup[name]
            self.refs[name] = []
            for role, frames in panel['roles'].items():
                for frame in frames:
                    record = panel['cameras'][str(frame)]
                    file = Path(record['image'])
                    pose, k = np.asarray(record['pose']), np.asarray(record['k_opencv'])
                    bgr = cv2.imread(str(file), cv2.IMREAD_COLOR)
                    if role == 'score':
                        w, h = panel['dimensions']
                        uv, z = project(np.asarray(panel['title_world']), pose, k)
                        if (z <= .05).any() or (uv < 0).any() or (uv >= np.asarray(self.size)-1).any():
                            raise ValueError(f'Invalid room reference {name} frame {frame}')
                        warp = cv2.getPerspectiveTransform(uv.astype(np.float32), np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]))
                        reference = centered_crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), warp, (w, h))
                        if ocr(reference) != panel['answer']:
                            raise ValueError(f'Frozen reference {name} frame {frame} lost exact source OCR')
                        path = source / f'{name}_{frame:06}.png'
                        image(path, reference)
                        receipt = {'crop_homography_native': warp.tolist(), 'dimensions_px': [w, h],
                                   'answer': panel['answer'], 'reference_crop_sha256': sha(path), 'source_rgb_sha256': sha(file)}
                        self.refs[name].append((frame, gpu_camera(record), reference, receipt))
                    else:
                        pose_tensor, k_tensor = gpu_camera(record)
                        mask = ~room_mask(self.size, pose, k, surface)
                        # Training uses the panel alone. The room guard uses the dilated projection.
                        mask = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)))
                        inner = cv2.erode(mask, np.ones((11, 11), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                        if inner.sum() < 1000:
                            raise ValueError(f'Insufficient valid target support for {frame}')
                        x, y, w, h = cv2.boundingRect(mask)
                        bounds = np.s_[max(y-5, 0):y+h+5, max(x-5, 0):x+w+5]
                        rgb = f32(cv2.cvtColor(bgr[bounds], cv2.COLOR_BGR2RGB))[None] / 255.
                        self.photos[name, role, frame] = (pose_tensor, k_tensor, rgb, (bounds, torch.from_numpy(mask[bounds] > 0).cuda(),
                                                                                     torch.from_numpy(inner[bounds].copy()).cuda()))
                        self.photo_ledger.append({'artifact': name, 'role': role, 'frame': frame, 'source_rgb_sha256': sha(file),
                                                  'pose_check': record['title_checks'], 'valid_mask_pixels': int(mask.sum()),
                                                  'valid_ssim_windows': int(inner.sum())})
            self.support[name] = []
            indices = np.unique(np.rint(np.linspace(0, len(panel['fit']) - 1, 7)).astype(int))
            for frame in np.asarray(panel['fit'])[indices]:
                mask = ~room_mask(self.size, self.views_np[frame], self.ks_np[frame], surface)
                mask = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))) > 0
                self.support[name].append(((self.views[frame], self.ks[frame], None, None), self.size, torch.from_numpy(mask).cuda()))
        self.room_masks = {int(frame): np.logical_and.reduce([room_mask(self.size, self.views_np[frame], self.ks_np[frame], panel)
                                                              for panel in self.surfaces]) for frame in self.room}
        self.coverage = {}
        for name in PANELS:
            panel = self.setup[name]
            self.coverage[name] = float(max(np.linalg.norm(np.diff(project(np.asarray(panel['title_world'])[[0, 1]],
                                                                          self.views_np[frame, :3], self.ks_np[frame])[0], axis=0))
                                            / panel['dimensions'][0] for frame in panel['exact_fit']))

    def fit_sample(self, frame):
        return self.views[frame], self.ks[frame], self.images[frame][None].float() / 255., None

    def detail(self, folder, params, step):
        rows = []
        for name, refs in self.refs.items():
            rows.extend({'artifact': name, **row} for row in scores(folder, params, refs, self.size, step))
        return rows

    @torch.no_grad()
    def room_score(self, params, folder):
        rows = []
        for frame, mask in self.room_masks.items():
            pred, _, _ = render(params, self.views[frame], self.ks[frame], self.size)
            error = (self.images[frame].float() / 255. - pred[0].clamp(0, 1)).square().mean(dim=-1)
            if mask.sum() < 10000:
                raise ValueError(f'Insufficient room score pixels in {frame}')
            row = {'frame': frame, 'off_target_psnr_db': psnr(float(error[torch.from_numpy(mask).cuda()].mean())),
                   'full_view_psnr_db': psnr(float(error.mean())), 'valid_pixels': int(mask.sum()),
                   'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(), 'preview_sha256': ''}
            if frame in (1832, 8580, 11390, 13525, 19630):
                bgr = cv2.cvtColor(pred[0].clamp(0, 1).mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2BGR)
                path = folder / f'room_{frame:06}.jpg'
                image(path, cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_AREA))
                row['preview_sha256'] = sha(path)
            rows.append(row)
        return rows


def prefix(folder, seed, exhibit, strategy):
    checkpoint = folder / 'before_event.pt'
    if (folder / 'prefix.json').exists():
        if sha(checkpoint) != read(folder / 'prefix.json')['checkpoint_sha256']:
            raise ValueError(f'Changed fork: {seed}')
        return checkpoint, np.load(folder / 'sequence.npy')
    started = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sequence = np.concatenate([rng.permutation(exhibit.fit) for _ in range(math.ceil(SCHEDULE_END / len(exhibit.fit)))])[:SCHEDULE_END]
    np.save(folder / 'sequence.npy', sequence)
    params = initialize(folder.parent / 'geometry', rng)
    opt = optimizers_for(params)
    positions = exhibit.cameras['positions_m'][exhibit.fit]
    state = strategy.initialize_state(float(1.1 * np.linalg.norm(positions - positions.mean(axis=0), axis=1).max()))
    for step, frame in enumerate(sequence[:FIRST_EVENT + 1]):
        update(step, params, opt, exhibit.fit_sample(int(frame)), exhibit.size, (strategy, state))
    save_state(checkpoint, params, opt, state, rng, FIRST_EVENT)
    pre = exhibit.detail(folder, params, -1)
    csv_rows(folder / 'pre_detail.csv', pre)
    masses = {k: [contribution(params, exhibit.support[name], k) for name in PANELS] for k in (4, 8)}
    gradient = (state['grad2d'] / state['count'].clamp_min(1)).cpu().numpy()
    receipt = Selection()
    growth = native_event(strategy, params, opt, state, receipt)
    native, eligible = receipt.realized, receipt.event['eligible_ids'].numpy()
    arrays = {'native': native, 'eligible': eligible, 'gradient': gradient, 'native_score': receipt.scores}
    ranking = {}
    for index, name in enumerate(PANELS):
        ranking[name] = {}
        for k in (4, 8):
            total, mass = masses[k][index]
            pool, responsibility = ranked_pool(eligible, native, total, mass, gradient)
            arrays.update({f'{name}_pool{k}': pool, f'{name}_resp{k}': responsibility, f'{name}_mass{k}': mass})
            ranking[name][str(k)] = {'eligible_unselected': len(pool), 'native_supported': int((responsibility[native] >= .01).sum())}
    np.savez_compressed(folder / 'allocation.npz', **arrays)
    write(folder / 'prefix.json', {'seed': seed, 'checkpoint_sha256': sha(checkpoint), 'growth': growth,
                                  'ranking': ranking, 'wall_seconds': time.perf_counter() - started})
    print(f'{seed} shared fork: {len(eligible)} eligible for {len(native)} slots. {ranking}', flush=True)
    return checkpoint, sequence


def allocation(case, arrays):
    split = [name for name, action in zip(PANELS, case) if action in 'BD']
    if not split:
        return {}, np.array([], dtype=int)
    dose = DOSE // len(split)
    by_k = {k: {} for k in (4, 8)}
    for k, ranked in by_k.items():
        for name in split:
            used = list(itertools.chain.from_iterable(ranked.values()))
            ranked[name] = [int(x) for x in arrays[f'{name}_pool{k}'] if x not in used][:dose]
    for name in split:
        if len(by_k[8][name]) < dose or len(set(by_k[4][name]) & set(by_k[8][name])) < math.ceil(.875 * dose):
            raise ValueError(f'{name} lacks {dose} reproducibly eligible unselected split parents')
    native = arrays['native']
    support = np.maximum(*(arrays[f'{name}_resp8'][native] for name in PANELS))
    outside = native[support < .01]
    drop = outside[np.lexsort((outside, arrays['native_score'][outside]))][:DOSE]
    if len(drop) < DOSE:
        raise ValueError('Insufficient shared native slots outside both panels')
    return by_k[8], drop


def photo_cost(exhibit, case):
    requests = [(name, 'wide' if action == 'E' else 'targeted') for name, action in zip(PANELS, case) if action in 'CDE']
    if not requests:
        return None, {'accepted_frames': [], 'archive_seconds': 0., 'passes': 0, 'window_frame_count': 0}
    if len(requests) != 1:
        raise ValueError('Only one archived pass was budgeted for the room')
    name, role = requests[0]
    frames = exhibit.setup[name]['roles'][role]
    start, end = exhibit.setup[name]['windows'][role]
    stamp = exhibit.cameras['timestamps_s']
    elapsed = float(stamp[end] - stamp[start])
    if elapsed <= 0 or elapsed > PASS_CAP_S or len(frames) != 2 or not all(start <= f <= end for f in frames):
        raise ValueError(f'Invalid pass cost {name}/{role}: {elapsed}s {frames}')
    return (name, role, frames), {'artifact': name, 'role': role, 'accepted_frames': frames, 'archive_seconds': elapsed,
                                  'passes': 1, 'window_frame_count': end - start + 1, 'archive_first_last_frame': [start, end]}


def branch(folder, seed, case, exhibit, strategy, checkpoint, sequence):
    target = folder / case
    if (target / 'receipt.json').exists() or (target / 'failure.json').exists():
        return
    target.mkdir(exist_ok=True)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with np.load(folder / 'allocation.npz') as blob:
        arrays = dict(blob)
    try:
        additions, displaced = allocation(case, arrays)
        photos, capture = photo_cost(exhibit, case)
    except ValueError as err:
        write(target / 'failure.json', {'case': case, 'seed': seed, 'reason': str(err)})
        print(f'{seed}/{case} infeasible: {err}', flush=True)
        return
    rng = np.random.default_rng(seed)
    params, opt, state = restore(checkpoint, rng)
    selector = Selection(list(itertools.chain.from_iterable(additions.values())), displaced)
    growth = native_event(strategy, params, opt, state, selector)
    if (not np.array_equal(arrays['native'], selector.event['selected_split_ids'].numpy())
            or not np.array_equal(arrays['eligible'], selector.event['eligible_ids'].numpy())):
        raise ValueError(f'Fork changed for {seed}/{case}')
    rows = exhibit.detail(target, params, 0)
    order = hashlib.sha256()
    exposures = Counter()
    for horizon in range(1, 1001):
        step = FIRST_EVENT + horizon
        role, frame = 'initial', int(sequence[step])
        if photos and horizon % 10 == 0:
            name, kind, candidates = photos
            frame = candidates[(horizon // 10 - 1) % 2]
            role = f'{name}/{kind}'
            sample = exhibit.photos[name, kind, frame]
        else:
            sample = exhibit.fit_sample(frame)
        exposures[role, frame] += 1
        order.update(f'{step},{role},{frame}\n'.encode())
        loss = update(step, params, opt, sample, exhibit.size)
        if horizon in (100, 500, 1000):
            rows.extend(exhibit.detail(target, params, horizon))
    if not np.isfinite(loss) or len(params['means']) != COUNT + 64:
        raise ValueError(f'Invalid endpoint {seed}/{case}')
    csv_rows(target / 'detail.csv', rows)
    csv_rows(target / 'room.csv', exhibit.room_score(params, target))
    seconds = time.perf_counter() - started
    write(target / 'receipt.json', {'case': case, 'seed': seed, 'growth': growth, 'updates': 1000,
                                    'added': additions, 'displaced': displaced.tolist(), 'capture': capture,
                                    'checkpoint_sha256': sha(checkpoint), 'camera_order_sha256': order.hexdigest(),
                                    'exposures': [{'role': r, 'frame': f, 'updates': n} for (r, f), n in sorted(exposures.items())],
                                    'detail_sha256': sha(target / 'detail.csv'), 'room_sha256': sha(target / 'room.csv'),
                                    'wall_seconds': seconds, 'wall_cap_pass': seconds + capture['archive_seconds'] <= WALL_CAP_S,
                                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                                    'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    count = [sum(row['ocr_exact'] for row in rows if row['horizon'] == 1000 and row['artifact'] == name) for name in PANELS]
    print(f'{seed}/{case}: {count} exact out of 2 each, {seconds:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output
    setup = read(out / 'preparation.json')
    if not all(sha(out / 'geometry' / name) == setup[key] for name, key in (('metrics.json', 'geometry_metrics_sha256'),
                                                                          ('camera_split.npz', 'camera_split_sha256'))):
        raise ValueError('The frozen gallery geometry or camera split changed')
    cv2.setNumThreads(2)
    exhibit = JointRoom(out, out, setup)
    configuration = read(PROBE / 'protocol.json')['strategy']
    strategy = BudgetStrategy(**configuration)
    protocol = {'panels_in_case_order': PANELS, 'cases': CASES, 'seeds': SEEDS, 'strategy': configuration,
                'initial_gaussians': COUNT, 'event_slots': 64, 'global_splits_redirected_max': DOSE, 'final_gaussians': COUNT + 64,
                'updates': 1000, 'max_accepted_photos': 2, 'max_passes': 1, 'archive_pass_seconds_max': PASS_CAP_S,
                'pass_cost_scope': 'full sampled archive window in recorded time, including unused frames; new operator travel and acquisition time unmeasured',
                'action_wall_seconds_max_including_archive_window': WALL_CAP_S, 'room_mean_loss_db_max': .10, 'room_view_loss_db_max': .50,
                'minimum_worthwhile_ssim_gain': .02, 'room_masks': 'union of both projected panels, 24 pixel margin',
                'coverage_proxy': exhibit.coverage, 'coverage_rule': 'offer the two-photo package first to the panel with less initial projected text width per canonical pixel; ranked splits on the other panel if feasible',
                'pruning': 'disabled at the shared event for all arms', 'photos': exhibit.photo_ledger,
                'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
                'opencv': cv2.__version__, 'ocr': subprocess.run(['tesseract', '--version'], check=True, capture_output=True,
                                                                 text=True).stdout.splitlines()[0],
                'reference_receipts': {name: [entry[3] for entry in refs] for name, refs in exhibit.refs.items()},
                'preparation_sha256': sha(out / 'preparation.json'), 'command': 'scripts/run-school-completion.ps1 scripts/run_split_or_rescan_joint.py',
                'script_sha256': sha(Path(__file__))}
    if (out / 'protocol.json').exists():
        if read(out / 'protocol.json') != json.loads(json.dumps(protocol)):
            raise ValueError('The joint-room protocol has changed since scoring began')
    else:
        write(out / 'protocol.json', protocol)
    forks = {}
    for seed in SEEDS:
        folder = out / f'seed{seed}'
        folder.mkdir(exist_ok=True)
        checkpoint, sequence = prefix(folder, seed, exhibit, strategy)
        forks[seed] = (folder, seed, checkpoint, sequence)
        branch(folder, seed, 'AA', exhibit, strategy, checkpoint, sequence)
    for case in CASES[1:]:
        for folder, seed, checkpoint, sequence in forks.values():
            branch(folder, seed, case, exhibit, strategy, checkpoint, sequence)
    write(out / 'complete.json', {'seeds': SEEDS, 'cases': CASES, 'protocol_sha256': sha(out / 'protocol.json')})


if __name__ == '__main__':
    main()
