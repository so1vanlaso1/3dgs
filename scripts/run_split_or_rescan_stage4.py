"""Run known-pose Split or Rescan Stage 4 controls with matched native forks."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from skimage.metrics import structural_similarity
import torch

from gsplat.cuda._wrapper import rasterize_top_contributing_gaussian_ids
from gsplat.strategy import BudgetStrategy
from probe_split_or_rescan_cap import GrowthReceipt, optimizers_for
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import csv_rows, f32, fit_loss, render, restore, save_state, ssim_map
from score_split_or_rescan_stage2 import centered_crop, cer
from score_split_or_rescan_stage3 import image, psnr, read_csv
from split_or_rescan_room import (
    BOARD, FONT, MOTIF_BOX, SIZE, SURFACES, TEXT_BOXES, fixture, low_resolution, rectification, seed_room,
)


OUTPUT = Path('results/split_or_rescan/stage4_synthetic_20261130')
SEEDS = (43, 71, 101)
HORIZONS = (0, 100, 500, 1000, 2000)
COUNT = 30000
CONDITIONS = {'S1': (1, 1150), 'S2': (4, 18000), 'S3': (4, 1150), 'S4': (1, 18000)}


@dataclass(frozen=True)
class Branch:
    name: str
    operator: str = 'native'
    fraction: float = .25
    photo: str = ''
    weighted: bool = False
    pose_offset: float = 0.
    blur: float = 0.
    photo_percent: int = 10
    horizon: int = 1000


CORE = (Branch('A'), Branch('B', 'ranked'), Branch('C', photo='target'),
        Branch('D', 'ranked', photo='target'), Branch('E', photo='wide'),
        Branch('F', 'fixed'), Branch('G', 'fixed', weighted=True), Branch('H', 'random'))


@dataclass(frozen=True)
class Case:
    name: str
    seed: int
    factor: int
    board_count: int
    slots: int = 96
    age: int = 200


class Selection(GrowthReceipt):
    def __init__(self, additions=(), displaced=()):
        self.additions = np.asarray(additions, dtype=np.int64)
        self.displaced = np.asarray(displaced, dtype=np.int64)

    def on_growth_selection(self, step, target, candidates, score, duplicated, split):
        super().on_growth_selection(step, target, candidates, score, duplicated, split)
        native = self.event['selected_split_ids'].numpy()
        eligible = self.event['eligible_ids'].numpy()
        self.scores = score.detach().cpu().numpy() if score is not None else np.zeros(len(split))
        if (not np.isin(self.displaced, native).all() or not np.isin(self.additions, eligible).all()
                or np.isin(self.additions, native).any() or len(self.displaced) != len(self.additions)):
            raise ValueError('Invalid matched swap at refinement')
        split[self.displaced.tolist()] = False
        split[self.additions.tolist()] = True
        self.realized = split.nonzero().flatten().cpu().numpy()


def update(step, params, optimizers, sample, size, *, mask=None, weighted=False, stats=None):
    pose, k, rgb, _ = sample
    means = optimizers['means'].param_groups[0]
    means['lr'] = .00016 * .01 ** (step / 15999)
    pred, _, info = render(params, pose, k, size, absgrad=stats is not None)
    if stats:
        strategy, state = stats
        strategy.step_pre_backward(params, optimizers, state, step, info)
        strategy.observe_image(params, state, step, info, pred, rgb)
    if mask is None or weighted:
        loss = fit_loss(pred, rgb)
        if weighted:
            loss = loss + .4 * (pred - rgb).abs()[:, mask[0]].mean()
    else:
        board, interior = mask
        loss = .8 * (pred - rgb).abs()[:, board].mean() + .2 * (1 - ssim_map(pred, rgb, True)[:, :, interior].mean())
    loss.backward()
    for opt in optimizers.values():
        opt.step()
        opt.zero_grad(set_to_none=True)
    if stats:
        strategy._update_state(params, state, info, packed=True)
    return loss.detach()


def mask_for(view):
    interior = cv2.erode(view.board.astype(np.uint8), np.ones((11, 11), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return torch.from_numpy(view.board).cuda(), torch.from_numpy(interior).cuda()


@torch.no_grad()
def contribution(params, samples, k=8):
    total = torch.zeros(len(params['means']), device='cuda')
    inside = torch.zeros_like(total)
    for (pose, matrix, _, _), size, mask in samples:
        _, _, info = render(params, pose, matrix, size)
        ids, weights = rasterize_top_contributing_gaussian_ids(
            means2d=info['means2d'], conics=info['conics'], opacities=info['opacities'],
            tile_offsets=info['isect_offsets'], flatten_ids=info['flatten_ids'], image_width=size[0],
            image_height=size[1], tile_size=info['tile_size'], num_depth_samples=k)
        valid = (ids >= 0) & (weights > 0)
        ids = info['gaussian_ids'][ids.clamp_min(0).long()]
        total.index_add_(0, ids[valid], weights[valid])
        selected = valid & mask[None, ..., None]
        inside.index_add_(0, ids[selected], weights[selected])
    return total.cpu().numpy(), inside.cpu().numpy()


def support_summary(total, mass):
    effective = mass.sum(dtype=float) ** 2 / max(1e-10, np.square(mass, dtype=float).sum())
    return {'visible_board_parents_mass_at_least_one': int((mass >= 1).sum()),
            'effective_board_contributors': effective, 'board_weight_pixels': float(mass.sum()),
            'summed_visible_mass': float(total.sum())}


def ranked_pool(eligible, native, total, mass, gradient):
    responsibility = np.clip(mass / np.maximum(total, 1e-8), 0, 1)
    ranked = responsibility * gradient
    qualified = np.flatnonzero((total >= 1.) & (responsibility >= .01))
    pool = np.intersect1d(np.setdiff1d(eligible, native), qualified)
    return pool[np.lexsort((pool, -ranked[pool]))], responsibility


def photo_sample(view, offset_px, blur):
    sample = view.sample(offset_px, blur)
    return sample, view.size, mask_for(view)


@torch.no_grad()
def render_rgb(params, view):
    rgb, _, _ = render(params, f32(view.pose), f32(view.k), view.size)
    return rgb[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()


def read_code(gray):
    # Tesseract's native preprocessing is frozen for the two synthetic code crops.
    _, encoded = cv2.imencode('.png', gray)
    result = subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '7', '-l', 'eng',
                             '-c', 'tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
                             '-c', 'load_system_dawg=0', '-c', 'load_freq_dawg=0'],
                            input=encoded.tobytes(), check=True, capture_output=True)
    return result.stdout.decode('utf-8').strip()


def detail_metrics(prediction, truth):
    error = ((prediction.astype(float) - truth) / 255.) ** 2
    pred_edge = cv2.Canny(prediction, 50, 120)
    true_edge = cv2.Canny(truth, 50, 120)
    disk = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    prematch = np.count_nonzero(pred_edge & cv2.dilate(true_edge, disk)) / max(1, np.count_nonzero(pred_edge))
    recall = np.count_nonzero(true_edge & cv2.dilate(pred_edge, disk)) / max(1, np.count_nonzero(true_edge))
    exact = 2 * np.count_nonzero(pred_edge & true_edge) / max(1, np.count_nonzero(pred_edge) + np.count_nonzero(true_edge))
    return {'psnr_db': psnr(error.mean()), 'ssim': structural_similarity(truth, prediction, data_range=255),
            'stroke_edge_error': 1 - 2 * prematch * recall / max(1e-8, prematch + recall), 'exact_edge_f1': exact}


class Scorer:
    def __init__(self, output, answers, score, room):
        self.score, self.room = score, room
        self.refs = {}
        self.answers = answers
        for view in score:
            for i, box in enumerate((*TEXT_BOXES, MOTIF_BOX)):
                transform, size = rectification(view, box)
                rgb = centered_crop(view.rgb, transform, size)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                path = output / f'{view.name}_detail{i}.png'
                image(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if i < len(answers) and (raw := read_code(gray)) != answers[i]:
                    raise ValueError(f'Synthetic source OCR failed: {path}, {answers[i]} vs {raw}')
                self.refs[view.name, i] = (transform, size, gray, sha(path))

    def snapshot(self, params, path, horizon):
        rows, room_rows = [], []
        for view in self.score:
            rgb = render_rgb(params, view)
            for i in range(len(self.answers) + 1):
                transform, size, ref, ref_hash = self.refs[view.name, i]
                prediction = cv2.cvtColor(centered_crop(rgb, transform, size), cv2.COLOR_RGB2GRAY)
                crop = path / f'{horizon:04}_{view.name}_detail{i}.png'
                image(crop, prediction)
                row = {'horizon': horizon, 'view': view.name, 'detail': i, 'reference_sha256': ref_hash}
                raw = read_code(prediction) if i < len(self.answers) else ''
                row.update(render_sha256=sha(crop), ocr_raw=raw,
                           ocr_exact=int(raw == self.answers[i]) if i < len(self.answers) else '',
                           cer=cer(raw, self.answers[i]) if i < len(self.answers) else '',
                           valid_pixels=ref.size, failure_reason='', **detail_metrics(prediction, ref))
                rows.append(row)
        for view in self.room:
            rgb = render_rgb(params, view)
            off = cv2.dilate(view.board.astype(np.uint8), np.ones((19, 19), np.uint8)) == 0
            error = ((rgb.astype(float) - view.rgb) / 255.) ** 2
            room_rows.append({'horizon': horizon, 'view': view.name, 'off_target_psnr': psnr(error[off].mean()),
                              'full_psnr': psnr(error.mean()), 'off_target_pixels': int(off.sum())})
            if horizon in (-1, 1000, 2000):
                image(path / f'{horizon:04}_{view.name}.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return rows, room_rows


def train_prefix(folder, case, strategy, initial, fit, scorer):
    torch.manual_seed(case.seed)
    rng = np.random.default_rng(case.seed)
    sequence = np.concatenate([rng.permutation(len(fit)) for _ in range(300)])
    np.save(folder / 'sequence.npy', sequence)
    params = seed_room(fit, COUNT, case.board_count, case.seed)
    opt = optimizers_for(params)
    state = strategy.initialize_state(1.0)
    tracked = initial[::2]
    inputs = [(sample, size, mask[0]) for sample, size, mask in tracked]
    original = support_summary(*contribution(params, inputs))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step, index in enumerate(sequence[:case.age + 1]):
        sample, size, _ = initial[index]
        update(step, params, opt, sample, size, stats=(strategy, state))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    checkpoint = folder / 'before_event.pt'
    save_state(checkpoint, params, opt, state, rng, case.age)
    total, mass = contribution(params, inputs)
    total4, mass4 = contribution(params, inputs, 4)
    grad = (state['grad2d'] / state['count'].clamp_min(1)).detach().cpu().numpy()
    pre, room = scorer.snapshot(params, folder, -1)
    csv_rows(folder / 'pre_detail.csv', pre)
    csv_rows(folder / 'pre_room.csv', room)
    # Take native selection from the saved state, without carrying any mutation into a branch.
    receipt = Selection()
    strategy._apply_refinement(params, opt, state, case.age, scene=receipt)
    native = receipt.realized
    eligible = receipt.event['eligible_ids'].numpy()
    counts = state['growth_history'][-1]
    if not (len(eligible) > len(native) == case.slots and not counts['pruned'] and not counts['duplicated']):
        raise ValueError(f'Nonbinding or unmatched refinement in {case}: {counts}')
    pool, responsibility = ranked_pool(eligible, native, total, mass, grad)
    pool4, _ = ranked_pool(eligible, native, total4, mass4, grad)
    ordered_displacements = native[np.lexsort((native, receipt.scores[native], responsibility[native]))]
    np.savez_compressed(folder / 'allocation.npz', native=native, eligible=eligible, pool=pool, pool4=pool4,
                        displacement=ordered_displacements, total=total, mass=mass, total4=total4,
                        mass4=mass4, responsibility=responsibility, absgrad=grad)
    write(folder / 'prefix.json', {'case': asdict(case), 'strategy': asdict(strategy), 'growth': counts,
                                  'time_seconds': elapsed, 'initial_support': original,
                                  'fork_support': support_summary(total, mass), 'pool_k8': len(pool),
                                  'pool_k4': len(pool4), 'native_board_supported': int((mass[native] >= 1).sum()),
                                  'top_rank_overlap_at_25_percent': len(set(pool[:case.slots // 4]) & set(pool4[:case.slots // 4])),
                                  'peak_vram_bytes': torch.cuda.max_memory_allocated(), 'checkpoint_sha256': sha(checkpoint)})


def run_branch(folder, case, strategy, branch, initial, extra, scorer):
    started = time.perf_counter()
    path = folder / branch.name
    path.mkdir(exist_ok=False)
    rng = np.random.default_rng(case.seed)
    random_seed = case.seed * 10007 + 199
    params, opt, state = restore(folder / 'before_event.pt', rng)
    with np.load(folder / 'allocation.npz') as record:
        alloc = dict(record)
    swaps = round(case.slots * branch.fraction) if branch.operator in ('ranked', 'random') else 0
    if swaps > len(alloc['pool']):
        write(path / 'failure.json', {'branch': asdict(branch), 'reason': 'insufficient qualifying target pool',
                                      'required': swaps, 'available': len(alloc['pool'])})
        print(f'{folder.name}/{branch.name}: infeasible {swaps} > {len(alloc["pool"])}')
        return
    added = (np.random.default_rng(random_seed).choice(alloc['pool'], swaps, replace=False)
             if branch.operator == 'random' else alloc['pool'][:swaps])
    displaced = alloc['displacement'][:swaps]
    counts = {'split': 0, 'pruned': 0, 'duplicated': 0, 'before': COUNT, 'after': COUNT}
    if branch.operator != 'fixed':
        receipt = Selection(added, displaced)
        strategy._apply_refinement(params, opt, state, case.age, scene=receipt)
        counts = state['growth_history'][-1]
        if (not np.array_equal(receipt.event['selected_split_ids'].numpy(), alloc['native'])
                or not np.array_equal(receipt.event['eligible_ids'].numpy(), alloc['eligible'])
                or counts['split'] != case.slots or counts['pruned'] or counts['duplicated']
                or len(params['means']) != COUNT + case.slots):
            raise ValueError('Restored branch did not match the native event')
    if branch.name == 'A':
        save_state(path / 'post_event.pt', params, opt, state, rng, case.age)
    sequence = np.load(folder / 'sequence.npy')
    snapshots, rooms = [], []
    exposures = Counter()
    order = hashlib.sha256()
    for idx in range(branch.horizon + 1):
        if idx in HORIZONS:
            rows, room = scorer.snapshot(params, path, idx)
            snapshots.extend(rows)
            rooms.extend(room)
        if idx == branch.horizon:
            break
        step = case.age + idx + 1
        index = int(sequence[step])
        mask = None
        photo_index = ((idx + 1) * branch.photo_percent // 100) - 1
        reserve = (idx + 1) * branch.photo_percent // 100 > idx * branch.photo_percent // 100
        if branch.photo and reserve:
            photo_id = photo_index % 2
            sample, size, mask = extra[photo_id]
            role = f'{branch.photo}{photo_id}'
        else:
            sample, size, board = initial[index]
            if branch.weighted:
                mask = board
            role = f'initial{index:02}'
        order.update(f'{step},{role}\n'.encode())
        exposures[role] += 1
        loss = update(step, params, opt, sample, size, mask=mask, weighted=branch.weighted)
    if not loss.isfinite().item() or len(params['means']) != counts['after']:
        raise ValueError(f'Invalid final loss or population for {case.name}/{branch.name}')
    csv_rows(path / 'detail.csv', snapshots)
    csv_rows(path / 'room.csv', rooms)
    if branch.name in ('A', 'B', 'C', 'D'):
        torch.save({key: value.detach().cpu() for key, value in params.items()}, path / 'final.pt')
    tracked = [(sample, size, mask[0]) for sample, size, mask in initial[::2]]
    post = support_summary(*contribution(params, tracked))
    write(path / 'receipt.json', {'branch': asdict(branch), 'counts': counts, 'updates': branch.horizon,
                                  'final_gaussians': len(params['means']), 'snapshot_horizons': sorted({r['horizon'] for r in snapshots}),
                                  'order_sha256': order.hexdigest(), 'exposures': dict(exposures), 'after_support': post,
                                  'random_pool_seed': random_seed if branch.operator == 'random' else None,
                                  'added': added.tolist(), 'displaced': displaced.tolist(),
                                  'wall_seconds': time.perf_counter() - started,
                                  'peak_vram_allocated_bytes': torch.cuda.max_memory_allocated(),
                                  'peak_vram_reserved_bytes': torch.cuda.max_memory_reserved()})
    exact = [row['ocr_exact'] for row in snapshots if row['horizon'] == branch.horizon and row['ocr_exact'] != '']
    print(f'{folder.name}/{branch.name}: {sum(exact)}/{len(exact)} exact, {counts["after"]} Gs, {time.perf_counter() - started:.1f}s')


def do_case(output, case, branches, fit, photos, scorer):
    folder = output / f'{case.name}_{case.seed}'
    folder.mkdir(exist_ok=True)
    fit = fit if case.factor == 1 else [low_resolution(view, case.factor) for view in fit]
    initial = [photo_sample(view, 0., 0.) for view in fit]
    # The first event is the only event admitted by this synthetic budget schedule.
    strategy = BudgetStrategy(cap_max=COUNT + case.slots, absgrad=True, grow_grad2d=.000015,
                              refine_start_iter=case.age - 100, refine_every=100, refine_stop_iter=case.age + 1,
                              prune_opa=0., edge_weight=.25, split_mode='long_axis', clone_policy='split')
    prefix = folder / 'prefix.json'
    if prefix.exists():
        prior = read(prefix)
        if prior['case'] != asdict(case) or sha(folder / 'before_event.pt') != prior['checkpoint_sha256']:
            raise ValueError(f'Changed prefix {folder}')
    else:
        train_prefix(folder, case, strategy, initial, fit, scorer)
    for branch in branches:
        folder_arm = folder / branch.name
        if (folder_arm / 'receipt.json').exists():
            if read(folder_arm / 'receipt.json')['branch'] != asdict(branch):
                raise ValueError(f'Changed branch {folder_arm}')
            continue
        if (folder_arm / 'failure.json').exists():
            continue
        extra = [photo_sample(view, branch.pose_offset, branch.blur) for view in photos.get(branch.photo, [])]
        torch.cuda.reset_peak_memory_stats()
        run_branch(folder, case, strategy, branch, initial, extra, scorer)


def freeze_scene(output, texture, answers, groups):
    scene = output / 'scene'
    scene.mkdir(exist_ok=True)
    image(scene / 'board.png', cv2.cvtColor(texture, cv2.COLOR_RGB2BGR))
    rows = []
    for role, views in groups.items():
        for view in views:
            candidates = [(role, view)]
            if role == 'initial_high':
                candidates.append(('initial_low', low_resolution(view, 4)))
            for group, item in candidates:
                rgb_path = scene / f'{group}_{item.name}.png'
                mask_path = scene / f'{group}_{item.name}_mask.png'
                image(rgb_path, cv2.cvtColor(item.rgb, cv2.COLOR_RGB2BGR))
                image(mask_path, item.board.astype(np.uint8) * 255)
                origin, u, v, _ = SURFACES[0].geometry()
                xyz = np.asarray([origin, origin + u, origin + v]) @ item.pose[:3, :3].T + item.pose[:3, 3]
                pixels = xyz @ item.k.T
                pixels = pixels[:, :2] / pixels[:, 2:3]
                projected = float(np.linalg.norm(pixels[1] - pixels[0]))
                rows.append({'role': group, 'name': item.name, 'size': item.size, 'pose': item.pose.tolist(),
                             'gsplat_intrinsics': item.k.tolist(), 'board_width_px': projected,
                             'projected_width_of_five_texture_pixel_stroke_px': 5 * projected / BOARD[0],
                             'board_pixels': int(item.board.sum()), 'rgb_sha256': sha(rgb_path), 'mask_sha256': sha(mask_path)})
    bin_version = subprocess.check_output(['tesseract', '--version'], text=True).splitlines()[0]
    write(output / 'protocol.json', {'initial_count': COUNT, 'conditions': CONDITIONS, 'seed_pairs': SEEDS,
                                     'default_slots': 96, 'default_fork_age': 200, 'snapshots': HORIZONS,
                                     'cases': [asdict(branch) for branch in CORE], 'score_text': answers,
                                     'score_text_boxes': TEXT_BOXES, 'non_text_crop': MOTIF_BOX,
                                     'source_board_sha256': sha(scene / 'board.png'), 'font_sha256': sha(FONT),
                                     'score_OCR': bin_version + '; native grayscale preprocessing; eng PSM 7; '
                                                                 'uppercase/digit whitelist; both DAWGs disabled',
                                     'surfaces': [asdict(surface) for surface in SURFACES],
                                     'exact_pose_gate': 'all four S4 seed 43 A OCR comparisons at 1000 updates',
                                     'support': 'top-8 visible opacity contributions from five initial views; K=4 sensitivity',
                                     'loss': 'Stage 3 fit; stage 3 masked supplemental; G adds 0.4 board RGB L1',
                                     'camera_convention': 'gsplat centers sampled at index + 0.5; low K first two rows / 4',
                                     'split_selection': 'target mass / visible mass times event AbsGrad, min mass 1 and responsibility .01; '
                                                        'lowest native responsibility then score then row ID displaced',
                                     'views': rows, 'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name(),
                                     'script_sha256': sha(Path(__file__)),
                                     'fixture_sha256': sha(Path(__file__).with_name('split_or_rescan_room.py'))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--phase', choices=('gate', 'core', 'sensitivity'), required=True)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    texture, answers, fit, target, wide, score, room = fixture()
    protocol = output / 'protocol.json'
    if not protocol.exists():
        freeze_scene(output, texture, answers, {'initial_high': fit, 'target': target, 'wide': wide,
                                                'score': score, 'room': room})
    else:
        frozen = read(protocol)
        if frozen['script_sha256'] != sha(Path(__file__)) or frozen['fixture_sha256'] != sha(Path(__file__).with_name('split_or_rescan_room.py')):
            raise ValueError('Stage 4 scripts changed after this seed was frozen')
    scorer = Scorer(output / 'scene', answers, score, room)
    photos = {'target': target, 'wide': wide}
    if args.phase == 'gate':
        do_case(output, Case('S4', 43, *CONDITIONS['S4']), [CORE[0]], fit, photos, scorer)
        rows = [row for row in read_csv(output / 'S4_43/A/detail.csv') if row['horizon'] == '1000' and row['ocr_exact'] != '']
        passed = len(rows) == 4 and all(row['ocr_exact'] == '1' for row in rows)
        write(output / 'positive_control.json', {'passed': passed, 'rows': rows})
        if not passed:
            raise ValueError('Known-pose high-observation control did not produce four exact OCR comparisons')
    elif not read(output / 'positive_control.json')['passed']:
        raise ValueError('Synthetic controls require a passed S4 gate')
    elif args.phase == 'core':
        for seed in args.seeds:
            for name in ('S4', 'S1', 'S2', 'S3'):
                do_case(output, Case(name, seed, *CONDITIONS[name]), CORE, fit, photos, scorer)
    else:
        case = Case('S3', 43, *CONDITIONS['S3'])
        sensitivities = [replace(CORE[0], name='A_replay'), replace(CORE[0], name='A_2k', horizon=2000),
                         replace(CORE[1], name='B_2k', horizon=2000), replace(CORE[2], name='C_2k', horizon=2000)]
        sensitivities += [replace(CORE[1], name=f'B_redirect{dose}', fraction=dose / 100) for dose in (0, 10, 50)]
        sensitivities += [replace(CORE[2], name=f'C_dose{dose}', photo_percent=dose) for dose in (0, 25, 50)]
        sensitivities += [replace(CORE[2], name=f'C_pose{offset:g}px', pose_offset=offset) for offset in (1., 3.)]
        sensitivities += [replace(CORE[2], name='C_blur2px', blur=2.)]
        do_case(output, case, sensitivities, fit, photos, scorer)
        for spec in (replace(case, name='S3_cap48', slots=48), replace(case, name='S3_cap192', slots=192),
                     replace(case, name='S3_age600', age=600)):
            do_case(output, spec, CORE[:3], fit, photos, scorer)


if __name__ == '__main__':
    main()
