"""Test midpoint contributor protection, then qualify a combined booth replay if eligible."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_late_replay as trials
from register_split_or_rescan_stage2 import read, sha
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_stage3 import read_csv


previous, protected, replay = trials.previous, trials.protected, trials.replay
OUTPUT = trials.OUTPUT
MIDPOINT = 550
RowLock = previous.base.RowLock


class MidpointLock(RowLock):
    def __init__(self, params, original, photo, body, region):
        super().__init__(params, original, photo, body, region)
        self.params, self.optimizers, self.photo_optimizer = params, original, photo
        self.added_original, self.added_photo = [], []

    def activate(self, rows):
        require(not self.added_original, 'Midpoint locks already active')
        for key, value in self.params.items():
            self.added_original.append((value, rows))
            state = self.optimizers[key].state[value]
            self.added_original.extend((state[name], rows) for name in protected.MOMENTS)
        self.original.extend(self.added_original)
        photo = self.photo_optimizer
        if photo is not None:
            positions = torch.isin(photo.rows, rows).nonzero().flatten()
            for key, state in photo.state.items():
                self.added_photo.append((self.params[key], rows))
                self.added_photo.extend((v, positions) for v in state)
                self.photo_observed.extend((v, positions) for v in state)
            self.photo.extend(self.added_photo)
        return self.snapshot(self.added_original + self.added_photo)


def train(folder, seed, arm, mode, start, schedule, booth, photos, protocol,
          right, region, rows, dev, wall, masks, bounds):
    midpoint_path = folder/'midpoint_lock.json'
    if (folder/'receipt.json').exists():
        trials.verified(folder, 'midpoint_lock.json')
        return
    locks, midpoint = [], []
    measure = protected.text_measure

    def new_lock(*args):
        lock = MidpointLock(*args)
        locks.append(lock)
        return lock

    def measure_and_lock(params, cameras, size, capture):
        scores = measure(params, cameras, size, capture)
        if capture.name == f'update{MIDPOINT}':
            midpoint.extend(locks[0].activate(rows))
        if capture.name == 'update1100':
            require(midpoint and locks[0].equal(midpoint), 'Protected rows or moments drifted after midpoint')
            freeze(midpoint_path, {'from_update': MIDPOINT, 'through_update': 1100, 'rows': rows.tolist(),
                   'all_fields_and_optimizer_moments_bitwise': True})
        return scores

    # Extend the archived loop at its existing evaluation boundary.
    with patch.object(previous.base, 'RowLock', side_effect=new_lock) as factory:
        factory.snapshot, factory.restore, factory.equal = RowLock.snapshot, RowLock.restore, RowLock.equal
        with patch.object(protected, 'text_measure', side_effect=measure_and_lock):
            previous.run(folder, seed, arm, mode, start, schedule, booth, photos, protocol,
                         right, region, dev, wall, masks, bounds)


def choose_wall():
    candidates = []
    for weight in (.25, .5):
        path = OUTPUT/f'wall_{weight:g}'/'development_gate.json'
        decision = read(path)
        require(decision['measurements_sha256'] == sha(path.parent/'wall_comparison.csv'), 'Changed wall results')
        if decision['passes']:
            candidates.append((min(decision['mean_wall_delta_db_by_arm'].values()), weight, sha(path)))
    require(candidates, 'Neither wall weight passed the separate development screen')
    _, weight, digest = max(candidates)
    return weight, digest


def run(combined):
    diagnostic = OUTPUT/'text'
    swaps = diagnostic/'swaps.csv'
    require(read(diagnostic/'verification.json')['swaps_sha256'] == sha(swaps), 'Changed swap results')
    scores = read_csv(swaps)
    endpoint_exact = sum(r['arm'] == 'photos' and r['swap'] == 'endpoint' and r['ocr_exact'] == '1' for r in scores)
    surround_exact = sum(r['arm'] == 'photos' and r['swap'] == 'surround' and r['ocr_exact'] == '1' for r in scores)
    require(surround_exact > endpoint_exact, 'Surrounding restoration did not improve photo exact recognition')
    out = OUTPUT/('combined' if combined else 'late_lock')
    gates, weight = {}, 0.
    if combined:
        gate = OUTPUT/'late_lock'/'development_gate.json'
        require(read(gate)['passes'], 'Text lock must pass separately before combining')
        weight, gates['wall'] = choose_wall()
        gates['text'] = sha(gate)
    booth, photos, protocol, recipe, dev, wall, holdout = trials.setup(out, 'text')
    wall_recipe = read(previous.OUTPUT/'wall'/'protected_protocol.json')
    selections, archives = {}, {}
    for seed in protocol['seeds']:
        start, schedule, right, region, _ = trials.inputs(seed, recipe, holdout)
        # Use the same development-derived row IDs in both arms for each seed.
        local = set()
        for arm in replay.ARMS:
            evidence = diagnostic/f'seed{seed}'/arm
            row_file = read(evidence/'swap_rows.json')
            require(row_file['midpoint_sha256'] == sha(evidence/'model.pt'), 'Changed midpoint')
            local.update(row_file['surround_groups']['all_local'])
        require(local.isdisjoint(right[:protected.BODY_ROWS].tolist()), 'Surround includes reserved body rows')
        selections[str(seed)] = sorted(local)
        frames = wall_recipe['inputs'][str(seed)]['weighted_shared_frames'] if combined else []
        archives[seed] = start, schedule, right, region, frames
    freeze(out/'protected_protocol.json', {'runner_sha256': sha(Path(__file__)), 'prior_recipe': recipe,
           'activation_update': MIDPOINT, 'surrounding_rows': selections, 'wall_weight': weight,
           'room_guard': protocol['room_guard'], 'development_gates': gates, 'swaps_sha256': sha(swaps)})
    results, deltas, hashes = [], [], {}
    for seed, (start, schedule, right, region, frames) in archives.items():
        masks = previous.masks(booth, frames)
        rows = torch.tensor(selections[str(seed)], dtype=torch.long, device='cuda')
        core, weighted = [], []
        for arm in replay.ARMS:
            folder = out/f'seed{seed}'/arm
            with patch.object(previous, 'WALL_WEIGHT', weight):
                train(folder, seed, arm, 'combined' if combined else 'text', start, schedule, booth, photos,
                      protocol, right, region, rows, dev, wall, masks, recipe['bounds_8bit'])
            core.append(protected.verify_training(seed, arm, folder, start, schedule, protocol,
                                                  right[:protected.BODY_ROWS].cpu()))
            events = read_csv(trials.verified(folder, 'updates.csv'))
            weighted.append(trials.timeline([r for r in events if r['wall_emphasized'] == '1']))
            summaries = list(previous.summarize(folder, seed, arm))
            results.extend(summaries)
            hashes[f'{seed}/{arm}'] = sha(folder/'model.pt')
            if combined:
                reference = trials.BASE/f'seed{seed}'/arm
                old = [float(r['wall_psnr_db']) for r in read_csv(trials.verified(reference, 'wall_trace.csv'))
                       if r['count'] == '1100']
                deltas.append((arm, summaries[-1]['wall_psnr_db'] - float(np.mean(old))))
        require(core[0] == core[1] and len(core[0]) == 1000 and weighted[0] == weighted[1],
                'Matched update order differs')
    csv_rows(out/'development.csv', results)
    final = {(r['seed'], r['arm']): r['exact'] for r in results if r['count'] == 1100}
    wins = [seed for seed in archives if final[seed, 'photos'] > final[seed, 'original']]
    photos_exact = sum(value for (_, arm), value in final.items() if arm == 'photos')
    room_deltas = {arm: float(np.mean([d for a, d in deltas if a == arm])) for arm in replay.ARMS} if deltas else {}
    passes = len(wins) >= 2 and photos_exact > endpoint_exact and all(d > 0 for d in room_deltas.values())
    decision = {'passes': passes, 'development_exact_gain_seeds': wins, 'photos_exact': photos_exact,
                'prior_photos_exact': endpoint_exact, 'wall_delta_by_arm': room_deltas,
                'development_sha256': sha(out/'development.csv'), 'endpoint_sha256': hashes}
    freeze(out/'development_gate.json', decision)
    if combined:
        wall_swaps = [dict(seed=seed, **r) for seed, (_, _, right, _, _) in archives.items()
                      for r in protected.transplant(wall, out/f'seed{seed}', right)]
        ledger = out/'wall_transplants.csv'
        csv_rows(ledger, wall_swaps)
        frozen = {'endpoint_sha256': hashes, 'wall_transplants_sha256': sha(ledger)}
        freeze(out/'development_receipt.json', frozen)
        protected.heldout(booth, protocol, frozen)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('text', 'combined'))
    cv2.setNumThreads(2)
    run(parser.parse_args().mode == 'combined')
