"""Replay a five-action matrix per panel under a matched room budget."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from gsplat.strategy.ops import split
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_joint import CAP, ROOM_GUARD, SPLITS
from run_split_or_rescan_booth_text_freeze import schedule_events
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import PROBE, csv_rows, restore, update
from run_split_or_rescan_stage4 import SEEDS, contribution
from score_split_or_rescan_booth_joint import compare_room, require
from score_split_or_rescan_stage3 import read_csv


PROTOCOL = {'gaussians': CAP, 'core_updates': 1000, 'extra_updates': 100,
            'room_guard': ROOM_GUARD, 'split_dose': SPLITS, 'action_cap_s': 180}
CASES = ('AA', 'BA', 'CA', 'DA', 'EA', 'AB', 'AC', 'AD', 'AE')
ROOT = Path('results/split_or_rescan')


def check_file(path, digest):
    require(sha(path) == digest, f'Changed input {path}')
    return path


@torch.no_grad()
def rank_parents(params, samples, allowed, dose):
    total, mass = contribution(params, samples)
    eligible = np.flatnonzero(allowed & (mass >= 1) & (mass / np.maximum(total, 1) >= .10))
    metric = mass * params['scales'].exp().amax(dim=1).cpu().numpy()
    selected = eligible[np.lexsort((eligible, -metric[eligible]))][:dose]
    require(len(selected) == dose, f'Insufficient split parents: {len(selected)}/{dose}')
    return selected


@torch.no_grad()
def install_split(params, opt, parents, donors):
    require(len(parents) == len(donors) == SPLITS and not np.intersect1d(parents, donors).size,
            'Invalid fixed-count split allocation')
    config = read(PROBE / 'protocol.json')['strategy']
    parent = torch.as_tensor(parents, device='cuda')
    destinations = torch.as_tensor(np.concatenate((parents, donors)), device='cuda')
    tiny = torch.nn.ParameterDict({key: torch.nn.Parameter(value[parent]) for key, value in params.items()})
    tiny_opt = {key: torch.optim.Adam([value]) for key, value in tiny.items()}
    split(tiny, tiny_opt, {}, torch.ones(len(parent), dtype=torch.bool, device='cuda'),
          mode='long_axis', split_distance=config['split_distance'], opacity_reduction=config['opacity_reduction'])
    for key, value in params.items():
        value[destinations] = tiny[key]
        for field in ('exp_avg', 'exp_avg_sq'):
            opt[key].state[value][field][destinations] = 0


def score_endpoint(folder, exhibit, params):
    require(len(params['means']) == CAP and all(torch.isfinite(p).all() for p in params.values()), 'Invalid endpoint')
    csv_rows(folder / 'detail.csv', exhibit.detail(folder, params, 1100))
    csv_rows(folder / 'room.csv', exhibit.room_score(params, folder))


def verify_timeline(events, schedule, frames, warm):
    expected = [(warm + i, role, frame) for i, (role, frame) in
                enumerate(schedule_events(schedule, frames, PROTOCOL))]
    actual = [(int(r['step']), r['role'], int(r['frame'])) for r in events]
    require(actual == expected and len(actual) == 1100, 'Changed interleaved camera schedule')


def aggregate(out, panel_order):
    summary, details, rooms = [], [], []
    for seed in SEEDS:
        base = out / f'seed{seed}/AA'
        original = {int(r['frame']): r for r in read_csv(base / 'room.csv')}
        for case in CASES:
            folder = base.parent / case
            receipt = read(folder / 'receipt.json')
            for file, digest in receipt['sha256'].items():
                check_file(folder / file, digest)
            room = {int(r['frame']): r for r in read_csv(folder / 'room.csv')}
            require(room.keys() == original.keys(), 'Unmatched room views')
            pairs, stats = compare_room(seed, case, original, room, ROOM_GUARD)
            observed = read_csv(folder / 'detail.csv')
            row = {'seed': seed, 'case': case, **stats, 'seconds': receipt['charged_seconds'],
                   'time_pass': receipt['charged_seconds'] <= PROTOCOL['action_cap_s']}
            for side in panel_order:
                line = [r for r in observed if r.get('side', r.get('artifact')) == side
                        and r.get('text', 'line') == 'line']
                require(len(line) == 2, f'Unmatched text views in {folder}/{side}')
                row[f'{side}_exact'] = sum(int(r['ocr_exact']) for r in line)
                row[f'{side}_cer'] = float(np.mean([float(r['cer']) for r in line]))
            summary.append(row)
            rooms.extend(pairs)
            details.extend({'seed': seed, 'case': case, **r} for r in observed)
    csv_rows(out / 'per_seed.csv', summary)
    csv_rows(out / 'room_pairs.csv', rooms)
    csv_rows(out / 'text_scores.csv', details)
    for case in CASES:
        rows = [r for r in summary if r['case'] == case]
        print(case, {s: sum(r[f'{s}_exact'] for r in rows) for s in panel_order},
              'room passes', sum(r['room_pass'] for r in rows), flush=True)
    write(out / 'verification.json', {'branches': len(summary), 'sha256': {
        p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob('*'))
        if p.is_file() and p.name not in ('verification.json', 'run.log')}})


def gallery(out):
    from run_split_or_rescan_joint import JointRoom, PANELS, photo_cost
    from run_split_or_rescan_panel_reserve import DENSE, OUTPUT as ARCHIVE

    setup = read(DENSE / 'preparation.json')
    exhibit = JointRoom(DENSE, out, setup)
    warm = read(DENSE / 'protocol.json')['shared_warm_updates']
    freeze(out / 'protocol.json', {**PROTOCOL, 'cases': list(CASES), 'panels': list(PANELS), 'warm': warm,
           'room_frames': list(map(int, exhibit.room)), 'photo_optimizer': 'gallery archived masked loss with original Adam',
           'capture_scope': 'recorded archived windows, including unused frames', 'seeds': list(SEEDS),
           'preparation_sha256': sha(DENSE / 'preparation.json')})
    for seed in SEEDS:
        source = ARCHIVE / f'seed{seed}/reserved'
        receipt = read(source / 'receipt.json')
        state = check_file(source / 'state.pt', receipt['state_sha256'])
        with np.load(check_file(source / 'allocation.npz', receipt['allocation_sha256'])) as blob:
            excluded = np.union1d(blob['assigned_slots'], blob['low_rank_room_ids'])
            rank = np.lexsort((np.arange(CAP), blob['proxy'], blob['mass'], blob['peak']))
        schedule = read(source.parent / 'original_schedule.json')
        require(set(schedule['core'] + schedule['extra']) <= set(exhibit.fit) - set(exhibit.room), 'Gallery holdout leak')
        (out / f'seed{seed}').mkdir(exist_ok=True)
        freeze(out / f'seed{seed}/schedule.json', schedule)
        parents = {}
        for case in CASES:
            folder = out / f'seed{seed}' / case
            done = folder / 'receipt.json'
            if done.exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            started = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            params, opt, _ = restore(state, np.random.default_rng(seed))
            photos, capture = photo_cost(exhibit, case)
            frames = photos[2] if photos else []
            touched = {}
            for side, action in zip(PANELS, case):
                if action in 'BD':
                    if side not in parents:
                        parents[side] = rank_parents(params, exhibit.support[side], np.ones(CAP, bool), SPLITS)
                    picks = parents[side]
                    donors = rank[~np.isin(rank, np.union1d(excluded, picks))][:SPLITS]
                    install_split(params, opt, picks, donors)
                    touched = {'parents': picks.tolist(), 'donors': donors.tolist()}
            events = []
            for i, (role, frame) in enumerate(schedule_events(schedule, frames, PROTOCOL), warm):
                sample = exhibit.photos[photos[0], photos[1], frame] if role == 'extra_targeted' else exhibit.fit_sample(frame)
                events.append({'step': i, 'role': role, 'frame': frame, 'loss': update(i, params, opt, sample, exhibit.size)})
            verify_timeline(events, schedule, frames, warm)
            require(np.isfinite([r['loss'] for r in events]).all(), 'Non-finite training loss')
            csv_rows(folder / 'updates.csv', events)
            torch.save({key: p.detach().cpu() for key, p in params.items()}, folder / 'model.pt')
            elapsed = perf_counter() - started
            score_endpoint(folder, exhibit, params)
            write(done, {'seed': seed, 'case': case, 'start_sha256': sha(state), 'capture': capture,
                         'split': touched, 'gaussians': CAP, 'replay_seconds': elapsed,
                         'charged_seconds': elapsed + capture['archive_seconds'],
                         'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                         'sha256': {p.name: sha(p) for p in folder.iterdir() if p.is_file()}})
            print(f'gallery {seed}/{case} complete in {elapsed:.1f}s', flush=True)
    aggregate(out, PANELS)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    cv2.setNumThreads(2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gallery(args.output)
