"""Replay the original panels and refit the dense gallery at fixed Gaussian count."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from gsplat.cuda._wrapper import rasterize_top_contributing_gaussian_ids
from gsplat.strategy import BudgetStrategy
from prepare_split_or_rescan_exposure import OUTPUT as DENSE, SOURCE
from probe_split_or_rescan_cap import COUNT, FIRST_EVENT
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import ARMS, CORE, EXTRA, branch, checkpoint, freeze, score, shared_core, train
from run_split_or_rescan_joint import JointRoom, PANELS, WALL_CAP_S
from run_split_or_rescan_stage3 import PROBE, csv_rows, render, restore
from run_split_or_rescan_stage4 import SEEDS, Selection
from run_split_or_rescan_stage4_tombs import native_event
from score_split_or_rescan_panel_reserve import qualify


OUTPUT = DENSE.with_name('stage4_panel_reserve_20261130')
CAP = COUNT + 64
MARGIN = .045
DONOR_DEPTH = .14
DENSE_DEPTH = .18
RANK_SCALE = .25
RANK_TOP_K = 8


def replay_native(exhibit, out):
    configuration = read(PROBE / 'protocol.json')['strategy']
    for seed in SEEDS:
        folder = out / f'seed{seed}/donor'
        folder.mkdir(parents=True, exist_ok=True)
        model, receipt = folder / 'model.pt', folder / 'receipt.json'
        source = SOURCE / f'seed{seed}'
        prefix = read(source / 'prefix.json')
        checkpoint = source / 'before_event.pt'
        if sha(checkpoint) != prefix['checkpoint_sha256']:
            raise ValueError(f'Changed Stage 4 donor checkpoint for {seed}')
        if receipt.exists():
            if read(receipt)['model_sha256'] != sha(model):
                raise ValueError(f'Changed donor model for {seed}')
            continue
        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        params, opt, state = restore(checkpoint, rng)
        selection = Selection()
        growth = native_event(BudgetStrategy(**configuration), params, opt, state, selection)
        with np.load(source / 'allocation.npz') as original:
            if (growth != prefix['growth'] or not np.array_equal(selection.realized, original['native'])
                    or not np.array_equal(selection.event['eligible_ids'].numpy(), original['eligible'])):
                raise ValueError(f'Old split event differs for seed {seed}')
        order = np.load(source / 'sequence.npy')[FIRST_EVENT + 1:FIRST_EVENT + 1 + CORE].tolist()
        if len(order) != CORE or not set(order) <= set(exhibit.fit):
            raise ValueError(f'Invalid old continuation schedule for seed {seed}')
        entries = [(step, 'core_original', frame) for step, frame in enumerate(order, FIRST_EVENT + 1)]
        csv_rows(folder / 'updates.csv', train(exhibit, params, opt, entries, None))
        csv_rows(folder / 'detail.csv', exhibit.detail(folder, params, CORE))
        torch.save({key: value.detach().cpu() for key, value in params.items()}, model)
        write(receipt, {'seed': seed, 'checkpoint_sha256': sha(checkpoint), 'sequence_sha256': sha(source / 'sequence.npy'),
                        'updates_sha256': sha(folder / 'updates.csv'), 'detail_sha256': sha(folder / 'detail.csv'),
                        'model_sha256': sha(model), 'growth': growth, 'seconds': time.perf_counter() - start})
        print(f'{seed} original Stage 4 donor replay complete', flush=True)


def panel_ids(xyz, panel, depth):
    corners = np.asarray(panel['panel_world'])
    origin = corners.mean(axis=0)
    axes = np.linalg.svd(corners - origin, full_matrices=False)[2]
    perimeter = (corners - origin) @ axes.T
    local = (xyz - origin) @ axes.T
    low, high = perimeter.min(axis=0), perimeter.max(axis=0)
    side = ((local[:, :2] >= low[:2] - MARGIN) & (local[:, :2] <= high[:2] + MARGIN)).all(axis=1)
    depth_ok = (local[:, 2] >= low[2] - depth) & (local[:, 2] <= high[2] + depth)
    return np.flatnonzero(side & depth_ok)


@torch.no_grad()
def room_rank(params, exhibit):
    peak = torch.zeros(CAP, device='cuda')
    mass = torch.zeros_like(peak)
    width, height = (int(value * RANK_SCALE) for value in exhibit.size)
    for frame in exhibit.fit:
        intrinsics = exhibit.ks[frame].clone()
        intrinsics[:2] *= RANK_SCALE
        _, _, info = render(params, exhibit.views[frame], intrinsics, (width, height))
        packed_ids, weights = rasterize_top_contributing_gaussian_ids(
            means2d=info['means2d'], conics=info['conics'], opacities=info['opacities'],
            tile_offsets=info['isect_offsets'], flatten_ids=info['flatten_ids'],
            image_width=width, image_height=height, tile_size=info['tile_size'], num_depth_samples=RANK_TOP_K)
        visible = (packed_ids >= 0) & (weights > 0)
        ids = info['gaussian_ids'][packed_ids[visible].long()]
        frame_mass = torch.zeros_like(mass)
        frame_mass.index_add_(0, ids, weights[visible])
        torch.maximum(peak, frame_mass, out=peak)
        mass += frame_mass
    scales = params['scales'].exp().sort(dim=1).values[:, 1:]
    proxy = params['opacities'].sigmoid() * scales.prod(dim=1)
    return peak.cpu().numpy(), mass.cpu().numpy(), proxy.cpu().numpy()


@torch.no_grad()
def refit(folder, seed, exhibit, out):
    folder.mkdir(exist_ok=True)
    target, receipt = folder / 'state.pt', folder / 'receipt.json'
    donor_folder = folder.parent / 'donor'
    donor_path = donor_folder / 'model.pt'
    dense_folder = DENSE / f'seed{seed}/warm'
    dense_path = dense_folder / 'state.pt'
    policy = sha(out / 'protocol.json')
    source_hashes = {'donor': sha(donor_path), 'dense': sha(dense_path)}
    if (source_hashes['donor'] != read(donor_folder / 'receipt.json')['model_sha256']
            or source_hashes['dense'] != read(dense_folder / 'receipt.json')['state_sha256']):
        raise ValueError(f'Changed refit input for seed {seed}')
    if receipt.exists():
        saved = read(receipt)
        if (saved['state_sha256'] != sha(target) or saved['source_hashes'] != source_hashes
                or saved['protocol_sha256'] != policy):
            raise ValueError(f'Changed allocated checkpoint for {seed}')
        return target
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)
    params, opt, _ = restore(dense_path, rng)
    donor = torch.load(donor_path, map_location='cpu', weights_only=True)
    sparse_xyz, dense_xyz = donor['means'].numpy(), params['means'].cpu().numpy()
    insert = {name: panel_ids(sparse_xyz, exhibit.setup[name], DONOR_DEPTH) for name in PANELS}
    replace = {name: panel_ids(dense_xyz, exhibit.setup[name], DENSE_DEPTH) for name in PANELS}
    insert_ids, replace_ids = (np.concatenate(list(group.values())) for group in (insert, replace))
    freed = len(insert_ids) - len(replace_ids)
    if (freed < 0 or len(np.unique(insert_ids)) != len(insert_ids)
            or len(np.unique(replace_ids)) != len(replace_ids)
            or any(len(insert[name]) <= len(replace[name]) for name in PANELS)):
        raise ValueError(f'Incompatible panel volumes or insufficient donor support for {seed}')
    peak, mass, proxy = room_rank(params, exhibit)
    outside = np.setdiff1d(np.arange(CAP), replace_ids)
    rank = np.lexsort((outside, proxy[outside], mass[outside], peak[outside]))
    evicted = outside[rank[:freed]]
    slots = np.concatenate((replace_ids, evicted))
    rows = torch.from_numpy(slots).cuda()
    for key, value in params.items():
        value[rows] = donor[key][insert_ids].cuda()
        # The retained room keeps its moments. A new occupant starts with zero row moments.
        for name in ('exp_avg', 'exp_avg_sq'):
            opt[key].state[value][name][rows] = 0
    if len(params['means']) != CAP:
        raise ValueError(f'Changed Gaussian population for {seed}')
    np.savez_compressed(folder / 'allocation.npz', **{f'{k}_donor': v for k, v in insert.items()},
                        **{f'{k}_dense_local': v for k, v in replace.items()},
                        low_rank_room_ids=evicted, assigned_slots=slots, peak=peak, mass=mass, proxy=proxy)
    warm_step = read(DENSE / 'protocol.json')['shared_warm_updates'] - 1
    state_hash = checkpoint(target, params, opt, {}, rng, warm_step)
    scores = score(folder, exhibit, params, 0)
    write(receipt, {'seed': seed, 'protocol_sha256': policy, 'state_sha256': state_hash, 'source_hashes': source_hashes,
                    'allocation_sha256': sha(folder / 'allocation.npz'), 'scores': scores, 'gaussians': CAP,
                    'donor_transferred': {k: len(v) for k, v in insert.items()},
                    'dense_panel_slots_replaced': {k: len(v) for k, v in replace.items()},
                    'dense_room_slots_replaced': len(evicted), 'room_slots_with_no_measured_weight': int((peak[evicted] == 0).sum()),
                    'evicted_room_peak_max': float(max(peak[evicted], default=0)),
                    'evicted_room_mass_fraction': float(mass[evicted].sum(dtype=float) / mass.sum(dtype=float)),
                    'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    print(f'{seed} reserved {len(insert_ids)} slots for both panels using {len(evicted)} room slots', flush=True)
    return target


def fit_and_compare(out):
    setup = read(DENSE / 'preparation.json')
    source_protocol = read(DENSE / 'protocol.json')
    for key, name in {'geometry_metrics_sha256': 'geometry/metrics.json', 'camera_split_sha256': 'geometry/camera_split.npz',
                      'fit_freeze_sha256': 'fit_freeze.json'}.items():
        if sha(DENSE / name) != setup[key]:
            raise ValueError(f'Changed dense input: {name}')
    exhibit = JointRoom(DENSE, out, setup)
    protocol = {'seeds': list(SEEDS), 'arms': list(ARMS), 'gaussians_cap': CAP, 'core_original': CORE,
                'extra_updates': EXTRA, 'shared_warm_updates': source_protocol['shared_warm_updates'],
                'native_event_step': FIRST_EVENT, 'timing': 'interleave', 'room_guard': source_protocol['room_guard'],
                'action_wall_seconds_including_capture_limit': WALL_CAP_S, 'recorded_pass_seconds_limit': 4.,
                'selection': {'margin_in_plane_m': MARGIN, 'donor_margin_depth_m': DONOR_DEPTH,
                              'dense_margin_depth_m': DENSE_DEPTH, 'rank_scale': RANK_SCALE, 'rank_top_k': RANK_TOP_K,
                              'ranking': 'Ascending peak then accumulated alpha weight from all 640 dense fit cameras, '
                                         'with opacity times projected-area proxy in world units and row ID for ties',
                              'donor': 'Replay native AA to 1000 original updates from the original Stage 4 fit checkpoint',
                              'momentum': 'retain dense row moments except reset every reassigned slot; retain Adam step',
                              'dropped_strategy': 'fixed population for all later updates; no strategy callbacks'},
                'qualification': {'panel_mean_ssim_loss': .03, 'panel_seed_ssim_loss': .06, 'panel_mean_cer_increase': .10,
                                  'panel_mean_stroke_edge_error_increase': .10, 'room_comparator': 'dense core'},
                'advancement': {'min_seeds_with_positive_target_exact_delta': 2, 'must_pass_room_guard_in_all_seeds': True,
                                'min_other_title_total_exact_delta': 0, 'require_refit_qualification': True,
                                'room_comparator': 'matched interleaved extra-original control'},
                'photo_support': exhibit.photo_ledger, 'room_frames': setup['room_holdout'], 'qualification_panels': list(PANELS),
                'source_protocol_sha256': sha(SOURCE / 'protocol.json'), 'dense_protocol_sha256': sha(DENSE / 'protocol.json'),
                'preparation_sha256': sha(DENSE / 'preparation.json'), 'fit_freeze_sha256': sha(DENSE / 'fit_freeze.json'),
                'runner_sha256': sha(Path(__file__)), 'scorer_sha256': sha(Path(qualify.__code__.co_filename)),
                'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda, 'torch': str(torch.__version__)}
    freeze(out / 'protocol.json', protocol)
    schedules, starts = {}, {}
    for seed in SEEDS:
        folder = out / f'seed{seed}'
        schedule = SOURCE / f'seed{seed}/sequence.npy'
        seq = np.load(schedule)[FIRST_EVENT + 1:FIRST_EVENT + 1 + CORE + EXTRA].tolist()
        schedules[seed] = core, extra = seq[:CORE], seq[CORE:]
        if len(seq) != CORE + EXTRA or not set(seq) <= set(setup['retained_original_fit']):
            raise ValueError(f'Invalid original schedule for seed {seed}')
        freeze(folder / 'original_schedule.json', {'sequence_source_sha256': sha(schedule), 'core': core, 'extra': extra})
        starts[seed] = refit(folder / 'reserved', seed, exhibit, out)
        shared_core(folder / 'core', seed, exhibit, starts[seed], core)
    result = qualify(out, setup, protocol)
    print(f'Refit qualification: {result}', flush=True)
    if result['passed']:
        for seed in SEEDS:
            for arm in ARMS:
                branch(out / f'seed{seed}/interleave/{arm}', seed, 'interleave', arm, exhibit, starts[seed], *schedules[seed])
    write(out / 'complete.json', {'protocol_sha256': sha(out / 'protocol.json'),
                                 'qualification_sha256': sha(out / 'qualification.json'),
                                 'branches': len(SEEDS) * len(ARMS) if result['passed'] else 0,
                                 'status': 'complete' if result['passed'] else 'refit_did_not_qualify'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--donor-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    replay_native(JointRoom(SOURCE, args.output, read(SOURCE / 'preparation.json')), args.output)
    if not args.donor_only:
        fit_and_compare(args.output)


if __name__ == '__main__':
    main()
