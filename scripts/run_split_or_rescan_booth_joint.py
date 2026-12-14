"""Test booth text from the two panels at a shared, fixed Gaussian cap."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from gsplat.strategy import BudgetStrategy
from gsplat.strategy.ops import remove, split
from iphone_rescan_a05 import load_scan
from prepare_split_or_rescan_booth_joint import OUTPUT, REVISIT, capture_camera
from probe_split_or_rescan_cap import COUNT, FIRST_EVENT, optimizers_for
from probe_split_or_rescan_stage4_tombs import initialize
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_exposure import checkpoint, freeze, score, train
from run_split_or_rescan_joint import gpu_camera
from run_split_or_rescan_panel_reserve import room_rank
from run_split_or_rescan_stage3 import OUTPUT as STAGE3, PROBE, csv_rows, f32, render, restore, update
from run_split_or_rescan_stage4 import SEEDS, Selection, contribution
from run_split_or_rescan_stage4_booth import OUTPUT as SPARSE
from run_split_or_rescan_stage4_tombs import native_event
from score_split_or_rescan_stage2 import centered_crop
from score_split_or_rescan_stage3 import crop_score, psnr, room_mask
from stray_painter import camera_arrays
from stray_scanner_reconstruct import columns, read_csv


CAP = COUNT + 64
WARM = 1601
CORE = 1000
EXTRA = 100
SPLITS = 16
ARMS = {'original': (None, None), 'left': ('left', None), 'right': ('right', None),
        'left_photo_right_split': ('left', 'right'), 'right_photo_left_split': ('right', 'left')}
ROOM_GUARD = {'mean_db': -.10, 'worst_db': -.50}


def project_mask(size, pose, k, regions):
    mask = np.zeros(size[::-1], dtype=np.uint8)
    for region in regions:
        uv, depth = project(region, pose, k)
        if np.all(depth > .05) and np.isfinite(uv).all():
            cv2.fillConvexPoly(mask, np.rint(uv).astype(np.int32), 1)
    return mask


def photo(row, regions, size):
    image = cv2.imread(row['image'], cv2.IMREAD_COLOR)
    if sha(Path(row['image'])) != row['rgb_sha256']:
        raise ValueError(f"Changed revisit image {row['image']}")
    pose, k = np.asarray(row['pose']), np.asarray(row['k_opencv'])
    mask = project_mask(size, pose, k, regions)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    inner = cv2.erode(mask, np.ones((11, 11), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if inner.sum() < 1000:
        raise ValueError('Booth photo mask has insufficient valid support')
    x, y, w, h = cv2.boundingRect(mask)
    bounds = np.s_[max(y-5, 0):y+h+5, max(x-5, 0):x+w+5]
    rgb = f32(cv2.cvtColor(image[bounds], cv2.COLOR_BGR2RGB))[None] / 255.
    return (*gpu_camera(row), rgb, (bounds, torch.from_numpy(mask[bounds] > 0).cuda(),
                                     torch.from_numpy(inner[bounds] > 0).cuda())), int(mask.sum())


class BoothText:
    def __init__(self, out, frozen):
        self.size, self.images, self.cameras, _ = load_scan(out, load_mesh=False)
        self.fit = self.cameras['fit']
        self.views, self.ks, _ = camera_arrays(self.cameras, self.size)
        self.setup = frozen['panels']
        self.regions = {name: {key: np.asarray(world) for key, world in panel['quads_world'].items()}
                        for name, panel in self.setup.items()}
        self.room = {}
        for frame in frozen['shared_room']:
            pose, k = capture_camera(self.cameras, frame)
            self.room[frame] = np.logical_and.reduce([room_mask(self.size, pose, k, world)
                                                       for regions in self.regions.values() for world in regions.values()])
        self.photos, self.photo_pixels, self.refs = {}, {}, {}
        for name, panel in self.setup.items():
            for idx in panel['roles']['targeted']:
                self.photos[name, 'targeted', idx], self.photo_pixels[name, idx] = photo(
                    panel['cameras']['targeted'][str(idx)], [self.regions[name][key] for key in ('panel', 'heading')], self.size)
            for idx in panel['roles']['score']:
                row = panel['cameras']['score'][str(idx)]
                for key, ref in row['crops'].items():
                    path = Path(ref['crop'])
                    if sha(path) != ref['reference_crop_sha256']:
                        raise ValueError(f'Changed reference {path}')
                    self.refs[name, idx, key] = gpu_camera(row), ref, cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    def fit_sample(self, idx):
        return self.views[idx], self.ks[idx], self.images[idx][None].float() / 255., None

    @torch.no_grad()
    def detail(self, folder, params, horizon):
        rows = []
        for (name, idx, key), ((view, k), ref, source) in self.refs.items():
            prediction, _, _ = render(params, view, k, self.size)
            rgb = prediction[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            patch = centered_crop(gray, np.asarray(ref['crop_homography_native']), tuple(ref['dimensions_px']))
            path = folder / f'{name}_{idx:06}_{key}.png'
            if not cv2.imwrite(str(path), patch):
                raise OSError(f'Cannot write scored crop {path}')
            rows.append({'side': name, 'frame': idx, 'text': key, 'answer': ref['answer'], 'horizon': horizon,
                         'reference_sha256': ref['reference_crop_sha256'], 'render': str(path),
                         **crop_score(path, source, np.ones_like(source, bool), ref['answer'])})
        return rows

    @torch.no_grad()
    def room_score(self, params, folder):
        rows = []
        for frame, mask in self.room.items():
            prediction, _, _ = render(params, self.views[frame], self.ks[frame], self.size)
            rgb = self.images[frame].float() / 255.
            err = (rgb - prediction[0].clamp(0, 1)).square().mean(dim=-1)
            rows.append({'frame': frame, 'off_target_psnr_db': psnr(float(err[torch.from_numpy(mask).cuda()].mean())),
                         'full_view_psnr_db': psnr(float(err.mean())), 'valid_pixels': int(mask.sum())})
            if frame in (118, 2277, 10022, 11702, 9062):
                for kind, raster in [('source', rgb), ('render', prediction[0].clamp(0, 1))]:
                    bgr = cv2.cvtColor(raster.mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2BGR)
                    preview = cv2.rotate(cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_AREA), cv2.ROTATE_90_CLOCKWISE)
                    cv2.imwrite(str(folder / f'room_{frame:06}_{kind}.jpg'), preview)
        return rows


def fit_dense(folder, seed, booth, configuration):
    folder.mkdir(exist_ok=True)
    target = folder / 'state.pt'
    if (folder / 'receipt.json').exists():
        if read(folder / 'receipt.json')['state_sha256'] != sha(target):
            raise ValueError(f'Changed dense booth checkpoint {seed}')
        return target
    start = perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ids = np.concatenate([rng.permutation(booth.fit) for _ in range((WARM + len(booth.fit) - 1) // len(booth.fit))])[:WARM]
    params = initialize(folder.parent.parent / 'geometry', rng)
    opt = optimizers_for(params)
    strategy = BudgetStrategy(**configuration)
    positions = booth.cameras['positions_m'][booth.fit]
    state = strategy.initialize_state(float(1.1 * np.linalg.norm(positions - positions.mean(axis=0), axis=1).max()))
    rows = [{'step': i, 'role': 'warm_fit', 'frame': int(idx),
             'loss': update(i, params, opt, booth.fit_sample(idx), booth.size, (strategy, state))}
            for i, idx in enumerate(ids[:FIRST_EVENT + 1])]
    growth = native_event(strategy, params, opt, state, Selection())
    for first in range(FIRST_EVENT+1, WARM, 500):
        rows.extend(train(booth, params, opt, [(i, 'warm_fit', int(ids[i])) for i in range(first, min(first+500, WARM))], None))
        print(f'Booth {seed} dense warm {len(rows)}/{WARM}', flush=True)
    csv_rows(folder / 'updates.csv', rows)
    state_hash = checkpoint(target, params, opt, state, rng, WARM-1)
    write(folder / 'receipt.json', {'growth': growth, 'seconds': perf_counter()-start,
                                     'state_sha256': state_hash, 'update_sha256': sha(folder / 'updates.csv')})
    return target


def ordered_grid(quad, w, h):
    v, u = np.mgrid[:h, :w].reshape(2, -1)[:, :, None]
    u, v = (u + .5) / w, (v + .5) / h
    top = (1-u)*quad[0] + u*quad[1]
    bottom = (1-u)*quad[3] + u*quad[2]
    xyz = (1-v)*top + v*bottom
    spacing = [.70 * np.linalg.norm(quad[1]-quad[0]) / w, .70 * np.linalg.norm(quad[3]-quad[0]) / h, .0008]
    x = quad[1] - quad[0]
    x /= np.linalg.norm(x)
    z = np.cross(x, quad[3]-quad[0])
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    quat = Rotation.from_matrix(np.column_stack((x, y, z))).as_quat()[[3, 0, 1, 2]]
    return xyz, np.broadcast_to(np.log(spacing), xyz.shape), np.broadcast_to(quat, (len(xyz), 4))


@torch.no_grad()
def reserve(folder, seed, booth, source):
    folder.mkdir(exist_ok=True)
    target = folder / 'state.pt'
    source_hash = sha(source)
    if (folder / 'receipt.json').exists():
        receipt = read(folder / 'receipt.json')
        if receipt['state_sha256'] != sha(target) or receipt['start_sha256'] != source_hash:
            raise ValueError(f'Changed reserved booth checkpoint {seed}')
        return target
    start = perf_counter()
    rng = np.random.default_rng(seed)
    params, opt, _ = restore(source, rng)
    peak, mass, opacity_area = room_rank(params, booth)
    rank = np.lexsort((np.arange(CAP), opacity_area, mass, peak))
    assigned = []
    for side, panel in booth.setup.items():
        anchor = panel['anchor']
        reference = booth.images.native[anchor]
        pose, k = capture_camera(booth.cameras, anchor)
        grids = [ordered_grid(booth.regions[side][key], w, h)
                 for key, w, h in [('line', 180, 9), ('heading', 90, 9)]]
        xyz, scales, quats = (np.concatenate([item[i] for item in grids]) for i in range(3))
        uv, _ = project(xyz, pose, k)
        rgb = cv2.remap(reference, uv[:, :1].astype(np.float32), uv[:, 1:].astype(np.float32), cv2.INTER_LINEAR)[:, 0] / 255.
        camera = -pose[:, :3].T @ pose[:, 3]
        normal = np.cross(xyz[1]-xyz[0], xyz[180]-xyz[0])
        normal /= np.linalg.norm(normal)
        if normal @ (camera - xyz[0]) < 0:
            normal = -normal
        xyz += .003 * normal
        ids = rank[len(assigned)*len(xyz):(len(assigned)+1)*len(xyz)]
        rows = torch.from_numpy(ids).cuda()
        values = {'means': f32(xyz), 'quats': f32(quats.copy()), 'scales': f32(scales.copy()),
                  'opacities': torch.full((len(ids),), torch.logit(torch.tensor(.78)).item(), device='cuda'),
                  'sh0': ((f32(rgb)-.5)/.28209479177387814)[:, None], 'shN': torch.zeros_like(params['shN'][rows])}
        for key, value in params.items():
            value[rows] = values[key]
            for moment in ('exp_avg', 'exp_avg_sq'):
                opt[key].state[value][moment][rows] = 0
        assigned.append(ids)
    np.savez_compressed(folder / 'allocation.npz', left=assigned[0], right=assigned[1], peak=peak, mass=mass,
                        remaining_rank=rank[sum(map(len, assigned)):])
    receipt = {'start_sha256': source_hash, 'state_sha256': checkpoint(target, params, opt, {}, rng, WARM-1),
               'replaced_per_side': list(map(len, assigned)), 'gaussians': len(params['means']),
               'evicted_zero_measured_mass': int((mass[np.concatenate(assigned)] == 0).sum()),
               'allocation_sha256': sha(folder / 'allocation.npz'), 'seconds': perf_counter()-start}
    write(folder / 'receipt.json', receipt)
    print(f'Booth {seed} reserved {receipt["replaced_per_side"]} existing slots for left and right text', flush=True)
    return target


@torch.no_grad()
def redirect(params, opt, side, booth, allocation, configuration):
    # Hold the population fixed by paying for each Long-Axis Split with a
    # low-contribution room slot. Rank donors by fit-only rendering support.
    regions = [booth.regions[side][key] for key in ('line', 'heading')]
    sample_ids = booth.setup[side]['roles']['fit'][:5]
    samples = []
    for idx in sample_ids:
        pose, k = capture_camera(booth.cameras, idx)
        mask = project_mask(booth.size, pose, k, regions) > 0
        samples.append(((booth.views[idx], booth.ks[idx], None, None), booth.size, torch.from_numpy(mask).cuda()))
    total, mass = contribution(params, samples)
    candidate = np.flatnonzero((mass >= 1) & (mass / np.maximum(total, 1) >= .10))
    footprint = params['scales'].exp().amax(dim=1).cpu().numpy()
    parents = candidate[np.lexsort((candidate, -(mass*footprint)[candidate]))[:SPLITS]]
    if len(parents) != SPLITS:
        raise ValueError(f'Insufficient booth split support for {side}')
    ranked = allocation['remaining_rank']
    evicted = ranked[~np.isin(ranked, parents)][:SPLITS]
    if len(evicted) != SPLITS:
        raise ValueError(f'Insufficient remaining booth slots for {side}')
    evicted_mask = np.isin(np.arange(CAP), evicted)
    remove(params, opt, {}, torch.from_numpy(evicted_mask).cuda())
    parent_mask = torch.from_numpy(np.isin(np.flatnonzero(~evicted_mask), parents)).cuda()
    split(params, opt, {}, parent_mask, mode='long_axis', split_distance=configuration['split_distance'],
          opacity_reduction=configuration['opacity_reduction'])
    if len(params['means']) != CAP:
        raise ValueError('The mixed booth action exceeded the final cap')
    return {'side': side, 'split_count': SPLITS, 'candidate_count': len(candidate), 'parents': parents.tolist(),
            'evicted': evicted.tolist(), 'evicted_peak_weight_max': float(allocation['peak'][evicted].max()),
            'evicted_mass_fraction': float(allocation['mass'][evicted].sum(dtype=float) / allocation['mass'].sum(dtype=float))}


def run_arm(folder, booth, source, seed, core, extra, side=None, split_side=None, cap_seconds=0., allocation=None, config=None):
    folder.mkdir(parents=True, exist_ok=True)
    start_hash = sha(source)
    if (folder / 'receipt.json').exists():
        receipt = read(folder / 'receipt.json')
        if receipt['start_sha256'] != start_hash or receipt['updates_sha256'] != sha(folder / 'updates.csv'):
            raise ValueError(f'Changed booth branch input or updates {folder}')
        return
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    params, opt, _ = restore(source, np.random.default_rng(seed))
    moved = redirect(params, opt, split_side, booth, allocation, config) if split_side else {}
    photo_ids = booth.setup[side]['roles']['targeted'] if side else []
    events = []
    for i, idx in enumerate(core, 1):
        events.append(('core_original', idx))
        if extra and i % 10 == 0:
            j = i // 10 - 1
            events.append(('extra_targeted', photo_ids[j % 2]) if side else ('extra_original', extra[j]))
    rows = train(booth, params, opt, [(i, *e) for i, e in enumerate(events, WARM)], (side, 'targeted', photo_ids) if side else None)
    csv_rows(folder / 'updates.csv', rows)
    elapsed = perf_counter() - started
    metrics = score(folder, booth, params, len(rows))
    model = folder / 'model.pt'
    torch.save({key: value.detach().cpu() for key, value in params.items()}, model)
    write(folder / 'receipt.json', {'seed': seed, 'start_sha256': start_hash, 'updates_sha256': sha(folder / 'updates.csv'),
                                     'model_sha256': sha(model), 'scores': metrics, 'gaussians': len(params['means']),
                                     'counts': dict(Counter(row['role'] for row in rows)), 'photo_side': side,
                                     'photo_ids': photo_ids, 'archive_seconds': cap_seconds if side else 0.,
                                     'split': moved, 'training_seconds': elapsed,
                                     'wall_seconds': perf_counter()-started,
                                     'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                                     'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    print(f'Booth {seed} {folder.name} completed {len(rows)} updates in {perf_counter()-started:.1f}s', flush=True)


def main():
    out = OUTPUT
    frozen = read(out / 'input_freeze.json')
    prep = read(out / 'preparation.json')
    if prep['roles_sha256'] != sha(out / 'input_freeze.json') or prep['calibration_sha256'] != sha(out / 'geometry/camera_split.npz'):
        raise ValueError('Booth setup changed after preparation')
    cv2.setNumThreads(2)
    booth = BoothText(out, frozen)
    config = read(PROBE / 'protocol.json')['strategy']
    revisit = columns(read_csv(REVISIT / 'odometry.csv'), 'timestamp').ravel()
    a, b = frozen['targeted_window']
    charge = float(revisit[b] - revisit[a])
    if charge > 4 or charge <= 0:
        raise ValueError('Booth archived photo window exceeds the four-second allowance')
    freeze(out / 'protocol.json', {'seeds': list(SEEDS), 'gaussians': CAP, 'core_updates': CORE, 'extra_updates': EXTRA,
                                   'warm_updates': WARM, 'arms': {arm: list(policy) for arm, policy in ARMS.items()}, 'room_guard': ROOM_GUARD,
                                   'archive_seconds': charge, 'max_photos': 2, 'split_dose': SPLITS,
                                   'split_payment': 'retire lowest-ranked remaining room slots before splitting',
                                   'refit_room_guard': ROOM_GUARD, 'sharpness_ssim_loss': .03,
                                   'sharpness_edge_error_increase': .10, 'repeated_exact_gain_seeds': 2,
                                   'primary': 'case-sensitive exact OCR on both held-out body lines',
                                   'photo_assignment_rule': 'smaller maximum line projection on qualified original fit photos',
                                   'code_sha256': sha(Path(__file__)), 'preparation_sha256': sha(out / 'preparation.json'),
                                   'photo_pixels': {f'{side}/{idx}': n for (side, idx), n in booth.photo_pixels.items()},
                                   'gpu': torch.cuda.get_device_name()})
    for seed in SEEDS:
        folder = out / f'seed{seed}'
        folder.mkdir(exist_ok=True)
        rng = np.random.default_rng(seed+441)
        order = np.concatenate([rng.permutation(booth.fit) for _ in range((CORE+EXTRA+len(booth.fit)-1)//len(booth.fit))])[:CORE+EXTRA].tolist()
        core, extra = order[:CORE], order[CORE:]
        freeze(folder / 'schedule.json', {'core': core, 'extra': extra})
        sparse = folder / 'sparse_reference'
        sparse.mkdir(exist_ok=True)
        path = STAGE3 / 'A/final.pt' if seed == 43 else SPARSE / f'seed{seed}/A/final_params.pt'
        archived = torch.load(path, map_location='cpu', weights_only=True)
        params = {k: value.cuda() for k, value in archived.get('params', archived).items()}
        if not (sparse / 'receipt.json').exists():
            write(sparse / 'receipt.json', {'source': str(path), 'sha256': sha(path), 'scores': score(sparse, booth, params, 0)})
        del params
        dense = fit_dense(folder / 'dense', seed, booth, config)
        reserved = reserve(folder / 'reserved', seed, booth, dense)
        run_arm(folder / 'dense_core', booth, dense, seed, core, [])
        run_arm(folder / 'reserved_core', booth, reserved, seed, core, [])
        with np.load(folder / 'reserved/allocation.npz') as alloc:
            for arm, (side, split_side) in ARMS.items():
                run_arm(folder / 'interleave' / arm, booth, reserved, seed, core, extra, side, split_side, charge, alloc, config)
    write(out / 'complete.json', {'protocol_sha256': sha(out / 'protocol.json'), 'seeds': list(SEEDS), 'arms_per_seed': len(ARMS)})


if __name__ == '__main__':
    main()
