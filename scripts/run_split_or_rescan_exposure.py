"""Compare additional original and targeted RGB updates at the same gallery Gaussian cap."""

import argparse
from collections import Counter
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from gsplat.strategy import BudgetStrategy
from prepare_split_or_rescan_exposure import OUTPUT, SOURCE
from probe_split_or_rescan_cap import COUNT, FIRST_EVENT, optimizers_for
from probe_split_or_rescan_stage4_tombs import initialize
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_joint import JointRoom, PANELS, WALL_CAP_S, photo_cost
from run_split_or_rescan_stage3 import PROBE, csv_rows, restore, save_state, update
from run_split_or_rescan_stage4 import SEEDS, Selection
from run_split_or_rescan_stage4_tombs import native_event


WARM_END = 3600
CORE = 1000
EXTRA = 100
ARMS = ('original', *PANELS)
TIMINGS = ('append', 'interleave')


def freeze(path, record):
    if path.exists():
        if read(path) != record:
            raise ValueError(f'Frozen record changed: {path}')
    else:
        write(path, record)


def train(exhibit, params, opt, entries, photos):
    rows = []
    for step, role, frame in entries:
        if role == 'extra_targeted':
            name, kind, _ = photos
            sample = exhibit.photos[name, kind, frame]
        else:
            sample = exhibit.fit_sample(frame)
        loss = update(step, params, opt, sample, exhibit.size)
        rows.append({'step': step, 'role': role, 'frame': frame, 'loss': loss})
    if not np.isfinite([row['loss'] for row in rows]).all() or len(params['means']) != COUNT + 64:
        raise ValueError('Nonfinite loss or changed Gaussian population')
    return rows


def checkpoint(path, params, opt, state, rng, step):
    temp = path.with_suffix('.partial')
    save_state(temp, params, opt, state, rng, step)
    temp.replace(path)
    return sha(path)


def score(folder, exhibit, params, horizon):
    csv_rows(folder / 'detail.csv', exhibit.detail(folder, params, horizon))
    csv_rows(folder / 'room.csv', exhibit.room_score(params, folder))
    return {key: sha(folder / f'{key}.csv') for key in ('detail', 'room')}


def warmup(folder, seed, exhibit, configuration):
    folder.mkdir(exist_ok=True)
    source, receipt = folder / 'state.pt', folder / 'receipt.json'
    if receipt.exists():
        if read(receipt)['state_sha256'] != sha(source):
            raise ValueError(f'Changed warm gallery checkpoint for seed {seed}')
        return source
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = []
    while len(ids) < WARM_END + 1:
        ids.extend(rng.permutation(exhibit.fit).tolist())
    ids = ids[:WARM_END + 1]
    params = initialize(folder.parent.parent / 'geometry', rng)
    opt = optimizers_for(params)
    strategy = BudgetStrategy(**configuration)
    positions = exhibit.cameras['positions_m'][exhibit.fit]
    state = strategy.initialize_state(float(1.1 * np.linalg.norm(positions - positions.mean(axis=0), axis=1).max()))
    rows = []
    for step, frame in enumerate(ids[:FIRST_EVENT + 1]):
        loss = update(step, params, opt, exhibit.fit_sample(frame), exhibit.size, (strategy, state))
        rows.append({'step': step, 'role': 'warm_fit', 'frame': frame, 'loss': loss})
    growth = native_event(strategy, params, opt, state, Selection())
    for first in range(FIRST_EVENT + 1, WARM_END + 1, 600):
        entries = [(i, 'warm_fit', ids[i]) for i in range(first, min(first + 600, WARM_END + 1))]
        rows.extend(train(exhibit, params, opt, entries, None))
        print(f'{seed} gallery refit {rows[-1]["step"] + 1}/{len(ids)} updates', flush=True)
    if not np.isfinite([row['loss'] for row in rows]).all():
        raise ValueError(f'Nonfinite warmup loss for seed {seed}')
    csv_rows(folder / 'updates.csv', rows)
    hash_state = checkpoint(source, params, opt, state, rng, WARM_END)
    scores = score(folder, exhibit, params, 0)
    write(receipt, {'seed': seed, 'shared_warm_updates': len(rows), 'state_sha256': hash_state, 'scores': scores,
                    'growth': growth, 'updates_sha256': sha(folder / 'updates.csv'),
                    'wall_seconds': time.perf_counter() - start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    return source


def shared_core(folder, seed, exhibit, source, core):
    folder.mkdir(exist_ok=True)
    target, receipt = folder / 'state.pt', folder / 'receipt.json'
    if receipt.exists():
        if read(receipt)['state_sha256'] != sha(target) or read(receipt)['start_sha256'] != sha(source):
            raise ValueError(f'Changed common original-view checkpoint for seed {seed}')
        return target
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)
    params, opt, state = restore(source, rng)
    rows = train(exhibit, params, opt, [(WARM_END + i, 'core_original', f) for i, f in enumerate(core, 1)], None)
    csv_rows(folder / 'updates.csv', rows)
    hash_state = checkpoint(target, params, opt, state, rng, WARM_END + CORE)
    scores = score(folder, exhibit, params, CORE)
    write(receipt, {'seed': seed, 'state_sha256': hash_state, 'start_sha256': sha(source), 'scores': scores,
                    'updates_sha256': sha(folder / 'updates.csv'), 'updates': len(rows), 'gaussians': len(params['means']),
                    'wall_seconds': time.perf_counter() - start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    print(f'{seed} shared 1,000 original updates complete', flush=True)
    return target


def branch(folder, seed, timing, arm, exhibit, source, core, extra):
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'receipt.json'
    if receipt.exists():
        if read(receipt)['start_sha256'] != sha(source):
            raise ValueError(f'Changed branch input: {folder}')
        return
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    photos, capture = photo_cost(exhibit, {'original': 'AA', 'tombs': 'CA', 'mummy': 'AC'}[arm])
    additions = [('extra_targeted', photos[2][i % 2]) if photos else ('extra_original', frame)
                 for i, frame in enumerate(extra)]
    if timing == TIMINGS[0]:
        events, offset = additions, WARM_END + CORE
    else:
        events, offset = [], WARM_END
        for i, frame in enumerate(core, 1):
            events.append(('core_original', frame))
            if i % 10 == 0:
                events.append(additions[i // 10 - 1])
    rng = np.random.default_rng(seed)
    params, opt, _ = restore(source, rng)
    rows = train(exhibit, params, opt, [(i, role, frame) for i, (role, frame) in enumerate(events, offset + 1)], photos)
    train_seconds = time.perf_counter() - started
    csv_rows(folder / 'updates.csv', rows)
    scores = score(folder, exhibit, params, CORE + EXTRA)
    model = folder / 'model.pt'
    torch.save({key: value.detach().cpu() for key, value in params.items()}, model)
    measured = time.perf_counter() - started
    prefix = read(folder.parent.parent / 'core/receipt.json') if timing == TIMINGS[0] else None
    shared_wall = prefix['wall_seconds'] if prefix else 0.
    cap_time = measured + shared_wall + capture['archive_seconds']
    write(receipt, {'seed': seed, 'timing': timing, 'arm': arm, 'start_sha256': sha(source), 'scores': scores,
                    'updates_sha256': sha(folder / 'updates.csv'), 'model_sha256': sha(model), 'gaussians': len(params['means']),
                    'role_counts_this_checkpoint': dict(Counter(row['role'] for row in rows)),
                    'core_updates': CORE, 'extra_updates': EXTRA, 'capture': capture,
                    'branch_training_seconds': train_seconds, 'branch_wall_seconds': measured,
                    'shared_core_wall_seconds': shared_wall, 'wall_including_core_and_capture_seconds': cap_time,
                    'wall_cap_pass': cap_time <= WALL_CAP_S,
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    print(f'{seed} {timing}/{arm} complete, {cap_time:.1f}s charged including original updates and capture', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    out = parser.parse_args().output
    setup = read(out / 'preparation.json')
    for key, path in {'geometry_metrics_sha256': 'geometry/metrics.json', 'camera_split_sha256': 'geometry/camera_split.npz',
                      'fit_freeze_sha256': 'fit_freeze.json'}.items():
        if setup[key] != sha(out / path):
            raise ValueError(f'Frozen fit payload changed: {path}')
    cv2.setNumThreads(2)
    exhibit = JointRoom(out, out, setup)
    configuration = read(PROBE / 'protocol.json')['strategy']
    freeze(out / 'protocol.json', {'seeds': list(SEEDS), 'timings': list(TIMINGS), 'arms': list(ARMS), 'primary': ['append', 'tombs'],
                                  'secondary': ['append/mummy', 'interleave/tombs', 'interleave/mummy'],
                                  'core_original': CORE, 'extra_updates': EXTRA, 'shared_warm_updates': WARM_END + 1,
                                  'core_schedule': 'original joint Stage 4 seed sequence after the split event, identical IDs and order',
                                  'extra_original_schedule': 'following 100 original joint Stage 4 seed sequence IDs',
                                  'extra_targeted_schedule': 'alternate the two Stage 4 pose-qualified targeted frames 50 times each',
                                  'native_event_step': FIRST_EVENT, 'gaussians_cap': COUNT + 64, 'pruning': False,
                                  'room_guard': {'mean_loss_db': .10, 'worst_view_loss_db': .50, 'must_pass_every_seed': True},
                                  'fit_improvement': {'minimum_mesh_coverage_gain_fraction': .10, 'minimum_room_mean_psnr_gain_db': .50},
                                  'room_comparator': 'same seed and schedule timing original-extra branch',
                                  'camera_pass_limit': 1, 'accepted_photo_limit': 2, 'recorded_pass_seconds_limit': 4.,
                                  'action_wall_seconds_including_capture_limit': WALL_CAP_S,
                                  'source_protocol_sha256': sha(SOURCE / 'protocol.json'), 'preparation_sha256': sha(out / 'preparation.json'),
                                  'strategy': configuration, 'room_frames': setup['room_holdout'], 'photo_support': exhibit.photo_ledger,
                                  'script_sha256': sha(Path(__file__)), 'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda,
                                  'torch': str(torch.__version__)})
    for seed in SEEDS:
        folder = out / f'seed{seed}'
        folder.mkdir(exist_ok=True)
        file = SOURCE / f'seed{seed}' / 'sequence.npy'
        initial = np.load(file)[FIRST_EVENT + 1:FIRST_EVENT + 1 + CORE + EXTRA].tolist()
        if len(initial) != CORE + EXTRA or not set(initial) <= set(setup['retained_original_fit']):
            raise ValueError(f'Original sequence changed or references withheld images for seed {seed}')
        freeze(folder / 'original_schedule.json', {'sequence_source_sha256': sha(file), 'core': initial[:CORE], 'extra': initial[CORE:]})
        warm = warmup(folder / 'warm', seed, exhibit, configuration)
        common = shared_core(folder / 'core', seed, exhibit, warm, initial[:CORE])
        for timing, source in zip(TIMINGS, (common, warm)):
            for arm in ARMS:
                branch(folder / timing / arm, seed, timing, arm, exhibit, source, initial[:CORE], initial[CORE:])
    write(out / 'complete.json', {'protocol_sha256': sha(out / 'protocol.json'), 'seeds': list(SEEDS),
                                 'arms_per_seed': len(ARMS) * len(TIMINGS), 'status': 'complete'})


if __name__ == '__main__':
    main()
