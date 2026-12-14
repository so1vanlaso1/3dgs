"""Replay matched original and targeted-photo arms from frozen fitted booth models."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch

import compare_split_or_rescan_booth_right as previous
import run_split_or_rescan_booth_body_fit as body_fit
import run_split_or_rescan_booth_composited_fit as fitted
import run_split_or_rescan_booth_plane_init as uniform
import run_split_or_rescan_booth_text_freeze as tight
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import checkpoint, freeze, score
from run_split_or_rescan_stage3 import csv_rows, restore, update
from score_split_or_rescan_booth_joint import compare_detail, compare_room, require
from score_split_or_rescan_booth_text_freeze import read_csv, verify_model_scores, verify_update_schedule


OUTPUT = fitted.OUTPUT.with_name('stage4_booth_right_frozen_replay_20261201')
ARMS = ('original', 'photos')


def source(seed, selection):
    path = fitted.OUTPUT / f'seed{seed}/frozen/model.pt'
    require(sha(path) == selection['model_sha256'], f'Changed frozen model for seed {seed}')
    return path


def prepare_start(seed, root, protocol, model_path, foreground):
    paths = tight.source_paths(seed)
    start, manifest = root/'start.pt', root/'start.json'
    inputs = {'fitted_model': sha(model_path), **{k: sha(paths[k]) for k in ('start', 'allocation', 'schedule')}}
    if manifest.exists():
        record = read(manifest)
        require(record['inputs'] == inputs and sha(start) == record['start_sha256'], 'Changed fork checkpoint')
        return start

    rng = np.random.default_rng(seed)
    params, optimizers, state = restore(paths['start'], rng)
    fitted_model = torch.load(model_path, map_location='cpu', weights_only=True)
    plane_path = uniform.OUTPUT / f'seed{seed}/initialized/model.pt'
    plane = torch.load(plane_path, map_location='cpu', weights_only=True)
    with np.load(paths['allocation']) as allocation:
        reserved = allocation['right']
        require(len(reserved) == len(np.unique(reserved)) == 2430 and
                not np.intersect1d(reserved, allocation['left']).size and
                np.all((reserved >= 0) & (reserved < protocol['gaussians'])), 'Invalid right reservation')
    body_fit.verify_changes(plane, fitted_model, reserved[:1282], foreground, protocol['gaussians'])
    with torch.no_grad():
        for name, parameter in params.items():
            changed = (reserved.tolist() + foreground) if name == 'opacities' else reserved
            off_rows = np.ones(protocol['gaussians'], dtype=bool)
            off_rows[changed] = False
            require(tight.bit_equal(parameter.detach().cpu()[off_rows], fitted_model[name][off_rows]),
                    f'Unexpected change outside row set in {name}, seed {seed}')
            parameter.copy_(fitted_model[name])
            for moment in ('exp_avg', 'exp_avg_sq'):
                optimizers[name].state[parameter][moment][changed] = 0
    digest = checkpoint(start, params, optimizers, state, rng, protocol['warm_updates'])
    freeze(manifest, {'inputs': inputs, 'start_sha256': digest, 'plane_model_sha256': sha(plane_path),
                      'reset_right_rows': len(reserved), 'reset_foreground_opacity_rows': len(foreground)})
    return start


def train(seed, arm, folder, start, schedule, protocol, booth, photos):
    folder.mkdir(exist_ok=True)
    receipt_path = folder/'receipt.json'
    if receipt_path.exists():
        return
    tick = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    params, original, _ = restore(start, np.random.default_rng(seed))
    ids = protocol['right_package'] if arm == 'photos' else []
    if ids:
        with np.load(tight.source_paths(seed)['allocation']) as allocation:
            photo = tight.PhotoAdam(params, torch.from_numpy(allocation['right']).cuda())
        slabs = tuple(tight.TextSlab(booth.regions['right'][kind]) for kind in tight.KEYS)
    events = list(tight.schedule_events(schedule, ids, protocol))
    updates, checks = [], []
    prefix_count = protocol['core_updates'] // protocol['extra_updates']
    for count, (role, frame) in enumerate(events, 1):
        step = protocol['warm_updates'] + count - 1
        if role == 'extra_targeted':
            loss, check = tight.photo_update(step, params, original, photo, slabs, photos['right', frame], booth.size)
            checks.append({**check, 'frame': frame})
        else:
            loss = update(step, params, original, booth.fit_sample(frame), booth.size)
        updates.append({'step': step, 'role': role, 'frame': frame, 'loss': loss})
        if count == prefix_count:
            digest = sha256()
            for value in params.values():
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            prefix_digest = digest.hexdigest()
        if count % 275 == 0:
            print(f'Seed {seed} {arm}: {count}/{len(events)} updates', flush=True)
    elapsed = perf_counter() - tick
    require(all(len(p) == protocol['gaussians'] and torch.isfinite(p).all() for p in params.values()), 'Invalid model')
    csv_rows(folder/'updates.csv', updates)
    if ids:
        csv_rows(folder/'freeze_checks.csv', checks)
    score(folder, booth, params, len(events))
    torch.save({key: p.detach().cpu() for key, p in params.items()}, folder/'model.pt')
    write(receipt_path, {'seed': seed, 'arm': arm, 'start_sha256': sha(start), 'shared_prefix_model_sha256': prefix_digest,
                         'counts': dict(Counter(row['role'] for row in updates)), 'photo_ids': ids,
                         'gaussians': len(params['means']), 'training_seconds': elapsed,
                         'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                         'artifacts': {p.name:sha(p) for p in folder.iterdir() if p.is_file() and p != receipt_path}})


def verify(seed, root, start, schedule, protocol, booth, scratch):
    scores, original_frames, prefixes = {}, {}, {}
    horizon = protocol['core_updates'] + protocol['extra_updates']
    for arm in ARMS:
        folder = root/arm
        receipt = read(folder/'receipt.json')
        require(receipt['seed'] == seed and receipt['arm'] == arm and receipt['start_sha256'] == sha(start) and
                all(sha(folder/name) == digest for name,digest in receipt['artifacts'].items()), 'Changed endpoint')
        prefixes[arm] = receipt['shared_prefix_model_sha256']
        ids = protocol['right_package'] if arm == 'photos' else []
        expected_photos = verify_update_schedule(folder, schedule, ids, protocol)
        actual = read_csv(folder/'updates.csv')
        original_frames[arm] = [(int(row['step']), int(row['frame'])) for row in actual if row['role'] == 'core_original']
        if ids:
            checks = read_csv(folder/'freeze_checks.csv')
            require([(int(row['step']), int(row['frame'])) for row in checks] == expected_photos and
                    Counter(frame for _, frame in expected_photos) == {913:50, 939:50}, 'Missing photo checks')
            require(all(0 < int(row['eligible_rows']) <= 2430 and
                        int(row['eligible_rows']) + int(row['frozen_rows']) == protocol['gaussians'] and
                        all(row[k] == '1' for k in ('off_panel_params_bitwise', 'original_adam_bitwise',
                                                   'inactive_photo_adam_bitwise')) for row in checks), 'Invalid freeze check')
        scores[arm] = verify_model_scores(folder, scratch, booth, protocol['gaussians'], horizon)
        require(len(scores[arm][0]) == 8 and len(scores[arm][1]) == 76, 'Changed score populations')
    require(original_frames['original'] == original_frames['photos'], 'Changed shared replay schedule')
    print(f'Seed {seed}: schedules and endpoints verified, prefix bitwise equal = {prefixes["original"] == prefixes["photos"]}', flush=True)
    return scores


def main():
    OUTPUT.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    for archive in (fitted.OUTPUT, uniform.OUTPUT, body_fit.OUTPUT, previous.OUTPUT):
        previous.check_record(archive)
    previous.OUTPUT = tight.OUTPUT = OUTPUT
    _, _, _, booth, photos, protocol = previous.prepare()
    require((protocol['core_updates'], protocol['extra_updates'], protocol['gaussians'], protocol['right_package'],
             len(booth.room)) == (1000, 100, 120064, [913, 939], 76), 'Changed replay constraints')
    freeze(OUTPUT/'replay_protocol.json', {
        'source_verification_sha256': sha(fitted.OUTPUT/'verification.json'), 'code_sha256': sha(Path(__file__)),
        'start': 'Frozen fitted model with archived original Adam, all right reservation moments and foreground opacity moments cleared',
        'extra_slots': 'After every 10 shared originals in both arms', 'primary': 'Net exact right body-line OCR gain by seed',
        'room_reference': 'Matched extra original-view endpoint for each seed', 'stage5_review': 'Manual, requires repeated gain and all room passes',
    })
    selection = read(fitted.OUTPUT/'frozen_selection.json')
    foreground = read(body_fit.OUTPUT/'foreground_selection.json')['seeds']
    summary, text_rows, room_rows = [], [], []
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        for seed in protocol['seeds']:
            key = str(seed)
            root = OUTPUT/f'seed{seed}'
            root.mkdir(exist_ok=True)
            schedule = read(tight.source_paths(seed)['schedule'])
            require(set(schedule['core'] + schedule['extra']) <= set(booth.fit), 'Original replay includes held-out frames')
            start = prepare_start(seed, root, protocol, source(seed, selection[key]), foreground[key]['indices'])
            for arm in ARMS:
                train(seed, arm, root/arm, start, schedule, protocol, booth, photos)
            endpoints = verify(seed, root, start, schedule, protocol, booth, Path(tmp))
            original, targeted = (endpoints[key] for key in ARMS)
            detail = compare_detail(seed, 'photos', original[0], targeted[0])
            room, stats = compare_room(seed, 'photos', original[1], targeted[1], protocol['room_guard'])
            require(all(original[0][k]['reference_sha256'] == targeted[0][k]['reference_sha256'] for k in original[0]),
                    'Changed held-out reference')
            row = {'seed': seed}
            for side in tight.SIDES:
                for kind in tight.KEYS:
                    subset = [r for r in detail if r['side'] == side and r['text'] == kind]
                    for arm, field in zip(ARMS, ('reference_exact', 'exact')):
                        row[f'{arm}_{side}_{kind}_exact'] = sum(r[field] for r in subset)
            gain = row['photos_right_line_exact'] - row['original_right_line_exact']
            summary.append({**row, 'right_line_exact_gain': gain, **stats})
            text_rows.extend(detail)
            room_rows.extend(room)
    for name, rows in (('per_seed.csv', summary), ('text_pairs.csv', text_rows), ('room_pairs.csv', room_rows)):
        csv_rows(OUTPUT/name, rows)
    passing = [row['seed'] for row in summary if row['room_pass']]
    gain = [row['seed'] for row in summary if row['right_line_exact_gain'] > 0]
    gate = len(gain) >= protocol['repeated_exact_gain_seeds'] and len(passing) == len(summary)
    write(OUTPUT/'decision.json', {'positive_right_line_exact_gain_seeds': gain, 'room_pass_seeds': passing,
                                  'stage5_gate_met': gate, 'text_pairs': len(text_rows), 'room_pairs': len(room_rows)})
    write(OUTPUT/'verification.json', {'status': 'verified', 'sha256': {
        path.relative_to(OUTPUT).as_posix(): sha(path) for path in OUTPUT.rglob('*')
        if path.is_file() and path.name != 'verification.json'}})


if __name__ == '__main__':
    main()
