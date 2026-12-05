"""Interleave text-only booth photos with the existing original-view replay."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_joint import OUTPUT as BOOTH, BoothText, gpu_camera, project_mask
from run_split_or_rescan_exposure import freeze, score
from run_split_or_rescan_stage3 import RATES, SCHEDULE_END, csv_rows, f32, render, restore, ssim_map, update
from score_split_or_rescan_booth_joint import require


OUTPUT = BOOTH.with_name('stage4_booth_text_freeze_20261130')
SIDES = ('left', 'right')
KEYS = ('line', 'heading')
MASK_PAD_PX = 5
PLANE_PAD_M = .030
EDGE_PAD_M = .010


def source_paths(seed):
    parent = BOOTH / f'seed{seed}'
    return {'start': parent / 'reserved/state.pt', 'allocation': parent / 'reserved/allocation.npz',
            'schedule': parent / 'schedule.json',
            **{arm: parent / 'interleave' / arm / 'receipt.json' for arm in ('original', *SIDES)}}


def schedule_events(schedule, photo_ids, protocol):
    core, extra = protocol['core_updates'], protocol['extra_updates']
    require(len(schedule['core']) == core and len(schedule['extra']) == extra and core % extra == 0,
            'Changed original replay length')
    for i, frame in enumerate(schedule['core'], 1):
        yield 'core_original', frame
        if i % (core // extra) == 0:
            j = i // (core // extra) - 1
            yield ('extra_targeted', photo_ids[j % len(photo_ids)]) if photo_ids else ('extra_original', schedule['extra'][j])


def text_photos(booth, previous):
    photos, records = {}, {}
    for side in SIDES:
        cameras = booth.setup[side]['cameras']['targeted']
        seen_regions = set()
        for frame in booth.setup[side]['roles']['targeted']:
            row = cameras[str(frame)]
            require(sha(Path(row['image'])) == row['rgb_sha256'], f'Changed photo {side}/{frame}')
            image = cv2.imread(row['image'], cv2.IMREAD_COLOR)
            pose, k = np.asarray(row['pose']), np.asarray(row['k_opencv'])
            masks = []
            for key in KEYS:
                mask = project_mask(booth.size, pose, k, [booth.regions[side][key]])
                masks.append(cv2.dilate(mask, np.ones((2 * MASK_PAD_PX + 1,) * 2, np.uint8)))
            mask = np.maximum.reduce(masks)
            inner = cv2.erode(mask, np.ones((11, 11), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            present = [key for key, domain in zip(KEYS, masks) if (inner & domain).any()]
            require('line' in present, f'Absent body-line loss {side}/{frame}')
            seen_regions.update(present)
            pixels, centers = int(mask.sum()), int(inner.sum())
            broad = previous['photo_pixels'][f'{side}/{frame}']
            require(0 < centers < pixels < broad, f'Mask failed to tighten {side}/{frame}')
            x, y, w, h = cv2.boundingRect(mask)
            bounds = np.s_[max(y-5, 0):y+h+5, max(x-5, 0):x+w+5]
            rgb = f32(cv2.cvtColor(image[bounds], cv2.COLOR_BGR2RGB))[None] / 255.
            photos[side, frame] = (*gpu_camera(row), rgb, (bounds, torch.from_numpy(mask[bounds] > 0).cuda(),
                                                         torch.from_numpy(inner[bounds] > 0).cuda()))
            directory = OUTPUT / 'masks'
            directory.mkdir(exist_ok=True)
            path = directory / f'{side}_{frame:06}.png'
            if path.exists():
                require(np.array_equal(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), mask * 255), f'Changed mask {path}')
            else:
                require(cv2.imwrite(str(path), mask * 255), f'Cannot save {path}')
            records[f'{side}/{frame}'] = {'path': str(path), 'sha256': sha(path), 'l1_pixels': pixels,
                                          'ssim_centers': centers, 'previous_l1_pixels': broad,
                                          'source_sha256': row['rgb_sha256'], 'visible_text_regions': present}
        require(seen_regions == set(KEYS), f'Archived package lacks a text region on {side}')
    return photos, records


class TextSlab:
    def __init__(self, quad):
        center = quad.mean(axis=0)
        normal = np.linalg.svd(quad - center)[2][-1]
        edges = np.roll(quad, -1, axis=0) - quad
        inward = np.cross(normal, edges)
        inward /= np.linalg.norm(inward, axis=1, keepdims=True)
        inward *= np.sign(np.sum((center - quad) * inward, axis=1, keepdims=True))
        self.center, self.normal, self.inward = map(f32, (center, normal, inward))
        self.offset = f32(np.sum((quad - center) * inward, axis=1))

    def contains(self, means):
        delta = means - self.center
        return ((delta @ self.normal).abs() <= PLANE_PAD_M) & ((delta @ self.inward.T - self.offset) >= -EDGE_PAD_M).all(dim=1)


def bit_equal(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


class PhotoAdam:
    """Keep photo moments and bias-correction clocks per reserved row."""

    def __init__(self, params, rows):
        self.rows = rows
        self.state = {key: (torch.zeros_like(p[rows]), torch.zeros_like(p[rows]),
                            torch.zeros(len(rows), dtype=torch.int32, device=rows.device)) for key, p in params.items()}

    @torch.no_grad()
    def step(self, params, active, step):
        rows = self.rows[active]
        for key, p in params.items():
            if p.grad is None:
                continue
            avg, sq, clock = self.state[key]
            grad = p.grad[rows]
            ticks = clock[active] + 1
            clock[active] = ticks
            first = avg[active].lerp_(grad, .1)
            second = sq[active].mul_(.999).addcmul_(grad, grad, value=.001)
            avg[active], sq[active] = first, second
            shape = (-1,) + (1,) * (p.ndim - 1)
            t = ticks.reshape(shape).to(torch.float64)
            correction = (1 - .9 ** t).float()
            variance_scale = (1 - .999 ** t).sqrt().float()
            lr = RATES[key] * .01 ** (step / (SCHEDULE_END - 1)) if key == 'means' else RATES[key]
            p[rows] -= (lr / correction) * first / ((second.sqrt() / variance_scale) + 1e-15)


def photo_update(step, params, original, photo, slabs, sample, size):
    with torch.no_grad():
        means = params['means'][photo.rows]
        active = slabs[0].contains(means) | slabs[1].contains(means)
        allow = torch.zeros(len(params['means']), dtype=torch.bool, device=means.device)
        allow[photo.rows[active]] = True
        excluded = (~allow).nonzero().flatten()
        inactive = (~active).nonzero().flatten()
        active = active.nonzero().flatten()
        require(len(active) > 0, f'No selected panel Gaussians at update {step}')
        before = {key: p[excluded] for key, p in params.items()}
        original_state = [value for key, opt in original.items() for value in opt.state[params[key]].values()]
        original_before = [value.clone() for value in original_state]
        photo_state = [value for state in photo.state.values() for value in state]
        inactive_before = [value[inactive] for value in photo_state]
    pose, intrinsics, rgb, (bounds, mask, inner) = sample
    pixels, _, _ = render(params, pose, intrinsics, size)
    pred = pixels[:, bounds[0], bounds[1], :]
    loss = .8 * (pred - rgb).abs()[:, mask].mean() + .2 * (1 - ssim_map(pred, rgb, True)[:, :, inner].mean())
    loss.backward()
    photo.step(params, active, step)
    with torch.no_grad():
        for p in params.values():
            p.grad = None
        off_ok = all(bit_equal(p[excluded], before[key]) for key, p in params.items())
        original_ok = all(bit_equal(old.reshape(-1), new.reshape(-1)) for old, new in zip(original_before, original_state))
        photo_ok = all(bit_equal(old, new[inactive]) for old, new in zip(inactive_before, photo_state))
        require(off_ok and original_ok and photo_ok, f'Frozen parameter or Adam state changed at update {step}')
    return float(loss.detach()), {'step': step, 'eligible_rows': len(active), 'frozen_rows': len(excluded),
                                  'off_panel_params_bitwise': int(off_ok), 'original_adam_bitwise': int(original_ok),
                                  'inactive_photo_adam_bitwise': int(photo_ok)}


def run(seed, side, booth, photos, protocol):
    directory = OUTPUT / f'seed{seed}' / side
    directory.mkdir(parents=True, exist_ok=True)
    paths = source_paths(seed)
    inputs = protocol['sources'][str(seed)]
    require(all(sha(path) == inputs[key] for key, path in paths.items()), f'Changed source at seed {seed}')
    if (directory / 'receipt.json').exists():
        receipt = read(directory / 'receipt.json')
        require(receipt['protocol_sha256'] == sha(OUTPUT / 'protocol.json') and
                all(sha(directory / name) == digest for name, digest in receipt['artifacts'].items()),
                f'Invalid previously completed endpoint {directory}')
        return
    clock = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    params, original, _ = restore(paths['start'], np.random.default_rng(seed))
    with np.load(paths['allocation']) as allocation:
        rows = allocation[side]
        require(len(rows) == len(np.unique(rows)) and np.all((0 <= rows) & (rows < protocol['gaussians'])) and
                not np.intersect1d(rows, allocation[SIDES[1 - SIDES.index(side)]]).size, f'Invalid reserved rows {directory}')
    photo = PhotoAdam(params, torch.from_numpy(rows).cuda())
    slabs = tuple(TextSlab(booth.regions[side][key]) for key in KEYS)
    ids = booth.setup[side]['roles']['targeted']
    events = list(schedule_events(read(paths['schedule']), ids, protocol))
    updates, checks = [], []
    for step, (role, frame) in enumerate(events, protocol['warm_updates']):
        if role == 'extra_targeted':
            loss, check = photo_update(step, params, original, photo, slabs, photos[side, frame], booth.size)
            checks.append({**check, 'frame': frame})
        else:
            loss = update(step, params, original, booth.fit_sample(frame), booth.size)
        updates.append({'step': step, 'role': role, 'frame': frame, 'loss': loss})
    training_seconds = perf_counter() - clock
    require(np.isfinite([row['loss'] for row in updates]).all() and len(params['means']) == protocol['gaussians'],
            f'Matched update count or cap failed {directory}')
    csv_rows(directory / 'updates.csv', updates)
    csv_rows(directory / 'freeze_checks.csv', checks)
    score(directory, booth, params, len(updates))
    torch.save({key: p.detach().cpu() for key, p in params.items()}, directory / 'model.pt')
    names = ('model.pt', 'room.csv', 'detail.csv', 'updates.csv', 'freeze_checks.csv')
    receipt = {'seed': seed, 'side': side, 'gaussians': len(params['means']), 'photo_ids': ids, 'reserved_rows': len(rows),
               'counts': dict(Counter(row['role'] for row in updates)), 'training_seconds': training_seconds,
               'wall_seconds': perf_counter() - clock, 'archive_seconds': protocol['archive_seconds'],
               'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
               'protocol_sha256': sha(OUTPUT / 'protocol.json'), 'artifacts': {name: sha(directory / name) for name in names}}
    write(directory / 'receipt.json', receipt)
    print(f'{seed} {side}: {len(updates)} updates, {len(checks)} bitwise photo checks, {receipt["wall_seconds"]:.1f}s', flush=True)


def main():
    cv2.setNumThreads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    previous = read(BOOTH / 'protocol.json')
    old_verification = read(BOOTH / 'verification.json')
    require(old_verification['status'] == 'verified' and sha(BOOTH / 'protocol.json') == old_verification['sha256']['protocol.json'],
            'Previous booth comparison unavailable or changed')
    frozen = read(BOOTH / 'input_freeze.json')
    require(sha(BOOTH / 'input_freeze.json') == read(BOOTH / 'preparation.json')['roles_sha256'], 'Changed booth inputs')
    booth = BoothText(BOOTH, frozen)
    photos, masks = text_photos(booth, previous)
    protocol = {k: previous[k] for k in ('seeds', 'gaussians', 'core_updates', 'extra_updates', 'warm_updates',
                                        'room_guard', 'archive_seconds', 'max_photos', 'repeated_exact_gain_seeds', 'primary')}
    protocol.update({'previous_protocol_sha256': sha(BOOTH / 'protocol.json'), 'input_sha256': sha(BOOTH / 'input_freeze.json'),
                     'code_sha256': sha(Path(__file__)), 'mask_pad_px': MASK_PAD_PX, 'normal_pad_m': PLANE_PAD_M,
                     'edge_pad_m': EDGE_PAD_M, 'photo_rows': 'assigned reservation only, inside corresponding text slabs at update start',
                     'photo_optimizer': 'independent zero-start Adam moments and per-row steps; original Adam untouched by photos',
                     'action_wall_cap_s': 180, 'masks': masks, 'sources': {str(seed): {k: sha(p) for k, p in source_paths(seed).items()}
                                                                          for seed in previous['seeds']}})
    freeze(OUTPUT / 'protocol.json', protocol)
    print('Frozen mask support (tight / previous): ' + ', '.join(f'{k} {v["l1_pixels"]}/{v["previous_l1_pixels"]}'
                                                              for k, v in masks.items()), flush=True)
    for seed in protocol['seeds']:
        for side in SIDES:
            run(seed, side, booth, photos, protocol)


if __name__ == '__main__':
    main()
