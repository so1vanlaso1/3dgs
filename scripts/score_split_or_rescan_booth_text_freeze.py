"""Replay scoring and verify the booth text-mask experiment against its frozen controls."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_text_freeze import BOOTH, KEYS, OUTPUT, SIDES, BoothText, schedule_events, source_paths
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_booth_joint import compare_detail, compare_room, read_csv, require, verify_arm, verify_scores


def verify_update_schedule(folder, schedule, ids, protocol):
    expected = list(schedule_events(schedule, ids, protocol))
    updates = read_csv(folder / 'updates.csv')
    steps = list(range(protocol['warm_updates'], protocol['warm_updates'] + len(expected)))
    require([(r['role'], int(r['frame'])) for r in updates] == expected and [int(r['step']) for r in updates] == steps,
            f'Unexpected original or extra update in {folder}')
    require(np.isfinite([float(r['loss']) for r in updates]).all(), f'Invalid losses in {folder}')
    return [(step, frame) for step, (role, frame) in zip(steps, expected) if role == 'extra_targeted']


def verify_new_receipt(folder, seed, side, schedule, frozen, protocol):
    receipt = read(folder / 'receipt.json')
    require(receipt['protocol_sha256'] == sha(OUTPUT / 'protocol.json') and receipt['seed'] == seed and receipt['side'] == side,
            f'Wrong endpoint receipt in {folder}')
    ids = frozen['panels'][side]['roles']['targeted']
    require(receipt['photo_ids'] == ids and len(ids) == protocol['max_photos'] and receipt['archive_seconds'] == protocol['archive_seconds'],
            f'Changed target photo package in {folder}')
    require(receipt['counts'] == {'core_original': protocol['core_updates'], 'extra_targeted': protocol['extra_updates']} and
            receipt['gaussians'] == protocol['gaussians'], f'Incorrect update or Gaussian count in {folder}')
    for name, digest in receipt['artifacts'].items():
        require(sha(folder / name) == digest, f'Changed {folder / name}')
    targeted = verify_update_schedule(folder, schedule, ids, protocol)
    checks = read_csv(folder / 'freeze_checks.csv')
    require([(int(r['step']), int(r['frame'])) for r in checks] == targeted, f'Missing photo checks in {folder}')
    with np.load(source_paths(seed)['allocation']) as allocation:
        require(len(allocation[side]) == receipt['reserved_rows'], f'Wrong reserved population in {folder}')
    for row in checks:
        eligible, frozen_count = int(row['eligible_rows']), int(row['frozen_rows'])
        require(0 < eligible <= receipt['reserved_rows'] and eligible + frozen_count == protocol['gaussians'],
                f'Incorrect frozen population in {folder}')
        require(all(row[k] == '1' for k in ('off_panel_params_bitwise', 'original_adam_bitwise', 'inactive_photo_adam_bitwise')),
                f'Frozen state changed in {folder}')
    return receipt, checks


def verify_model_scores(folder, temporary, booth, cap, horizon):
    params = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    require(set(params) == {'means', 'opacities', 'quats', 'scales', 'sh0', 'shN'} and
            all(len(p) == cap and torch.isfinite(p).all() for p in params.values()), f'Incorrect Gaussian tensors in {folder}')
    gpu = {key: p.cuda() for key, p in params.items()}
    details = {(row['side'], int(row['frame']), row['text']): row for row in read_csv(folder / 'detail.csv')}
    room = {int(row['frame']): row for row in read_csv(folder / 'room.csv')}
    replay_detail = booth.detail(temporary, gpu, horizon)
    replay_room = booth.room_score(gpu, temporary)
    require(len(details) == len(replay_detail) and len(room) == len(replay_room), f'Incomplete scores in {folder}')
    for replay in replay_detail:
        key = replay['side'], replay['frame'], replay['text']
        saved = details[key]
        require(sha(Path(saved['render'])) == saved['render_sha256'], f'Corrupt detail crop {folder}/{key}')
        for field in ('reference_sha256', 'render_sha256', 'ocr_raw', 'ocr_exact', 'cer', 'ssim', 'stroke_edge_error', 'answer'):
            require(str(replay[field]) == saved[field], f'Rendered {field} differs for {folder}/{key}')
    for replay in replay_room:
        saved = room[replay['frame']]
        require(int(saved['valid_pixels']) == replay['valid_pixels'] and
                all(abs(float(saved[key]) - replay[key]) <= 1e-5 for key in ('off_target_psnr_db', 'full_view_psnr_db')),
                f'Rendered room score differs for {folder}/{replay["frame"]}')
    return details, room


def contacts(frozen, seeds):
    for side, kind in ((side, kind) for side in SIDES for kind in KEYS):
        cameras = frozen['panels'][side]['cameras']['score']
        rows = [(seed, frame, camera['crops'][kind]) for seed in seeds for frame, camera in cameras.items()]
        cols = ('Source RGB', 'Extra original views', 'Earlier broad photos', 'Tight masks and freeze')
        w, h = 365, 105
        sheet = Image.new('RGB', (w * len(cols), 46 + h * len(rows)), '#f5f4ef')
        draw = ImageDraw.Draw(sheet)
        for j, name in enumerate(cols):
            draw.text((j*w+10, 16), name, fill='#171716')
        for i, (seed, frame, ref) in enumerate(rows):
            image_name = f'{side}_{int(frame):06}_{kind}.png'
            prev = BOOTH / f'seed{seed}/interleave'
            paths = (Path(ref['crop']), prev / 'original' / image_name, prev / side / image_name,
                     OUTPUT / f'seed{seed}' / side / image_name)
            y = i*h + 46
            draw.text((10, y), f'Seed {seed} / Newscan frame {frame}', fill='#171716')
            for j, path in enumerate(paths):
                with Image.open(path) as im:
                    im.thumbnail((w-20, h-24))
                    sheet.paste(im, (j*w+10, y+17))
        sheet.save(OUTPUT / f'{side}_{kind}_comparison.jpg', quality=94)


def main():
    cv2.setNumThreads(2)
    protocol = read(OUTPUT / 'protocol.json')
    old = read(BOOTH / 'protocol.json')
    frozen = read(BOOTH / 'input_freeze.json')
    require(sha(BOOTH / 'input_freeze.json') == protocol['input_sha256'] and sha(BOOTH / 'protocol.json') == protocol['previous_protocol_sha256'],
            'Changed setup or reference protocol')
    runner = Path(__file__).with_name('run_split_or_rescan_booth_text_freeze.py')
    require(sha(runner) == protocol['code_sha256'], 'Changed training code')
    for key in ('seeds', 'gaussians', 'core_updates', 'extra_updates', 'room_guard', 'archive_seconds'):
        require(protocol[key] == old[key], f'Changed control constraint {key}')
    for label, record in protocol['masks'].items():
        side, frame = label.split('/')
        path = Path(record['path'])
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        src = frozen['panels'][side]['cameras']['targeted'][frame]
        require(sha(path) == record['sha256'] and np.count_nonzero(mask) == record['l1_pixels'] and
                record['l1_pixels'] < old['photo_pixels'][label] and sha(Path(src['image'])) == record['source_sha256'],
                f'Invalid frozen mask or photo for {label}')
    booth = BoothText(BOOTH, frozen)
    summary, rooms, details, checks = [], [], [], []
    with TemporaryDirectory(dir=OUTPUT) as temp:
        temporary = Path(temp)
        for seed in protocol['seeds']:
            paths = source_paths(seed)
            require(all(sha(path) == protocol['sources'][str(seed)][key] for key, path in paths.items()), f'Changed source for {seed}')
            schedule = read(paths['schedule'])
            require(set(schedule['core'] + schedule['extra']) <= set(frozen['fit']) and
                    not set(schedule['core'] + schedule['extra']).intersection(frozen['room']), f'Leaked scoring view for {seed}')
            verify_arm(BOOTH, seed, 'original', old['arms']['original'], old, frozen, schedule)
            control = paths['original'].parent
            verify_update_schedule(control, schedule, [], protocol)
            control_detail, control_room = verify_model_scores(control, temporary, booth, protocol['gaussians'],
                                                              protocol['core_updates'] + protocol['extra_updates'])
            for side in SIDES:
                verify_arm(BOOTH, seed, side, old['arms'][side], old, frozen, schedule)
                broad = verify_scores(paths[side].parent, frozen)
                folder = OUTPUT / f'seed{seed}' / side
                receipt, proof = verify_new_receipt(folder, seed, side, schedule, frozen, protocol)
                checks += [{'seed': seed, 'side': side, **r} for r in proof]
                tight = verify_model_scores(folder, temporary, booth, protocol['gaussians'], protocol['core_updates'] + protocol['extra_updates'])
                for arm, (detail, room) in ((f'broad_{side}', broad), (f'tight_{side}', tight)):
                    paired, stats = compare_room(seed, arm, control_room, room, protocol['room_guard'])
                    text = compare_detail(seed, arm, control_detail, detail)
                    rooms.extend(paired)
                    details.extend(text)
                    cost = receipt if arm.startswith('tight') else read(paths[side])
                    seconds = cost['wall_seconds'] + cost['archive_seconds']
                    summary.append({'seed': seed, 'arm': arm, **stats, 'wall_with_archive_s': seconds,
                                    'wall_pass': seconds <= protocol['action_wall_cap_s'],
                                    **{f'{s}_{k}_{m}': sum(r[m] for r in text if r['side'] == s and r['text'] == k)
                                       for s in SIDES for k in KEYS for m in ('exact', 'exact_gain')}})
            details += compare_detail(seed, 'original', control_detail, control_detail)
            print(f'Verified seed {seed}: original replay, both tight endpoints and prior broad scores', flush=True)
    totals = []
    for arm in ('original', 'broad_left', 'tight_left', 'broad_right', 'tight_right'):
        values = [r for r in summary if r['arm'] == arm]
        rows = [r for r in details if r['arm'] == arm]
        target = arm.split('_')[-1]
        totals.append({'arm': arm, 'room_pass_seeds': sum(r['room_pass'] for r in values) if values else len(protocol['seeds']),
                       'wall_pass_seeds': sum(r['wall_pass'] for r in values) if values else len(protocol['seeds']),
                       'room_mean_delta_db': float(np.mean([r['room_mean_delta_db'] for r in values])) if values else 0.,
                       'room_worst_delta_db': min(r['room_worst_delta_db'] for r in values) if values else 0.,
                       'target_line_gain_seeds': sum(r[f'{target}_line_exact_gain'] > 0 for r in values),
                       **{f'{s}_{k}_{metric}': aggregate([r[metric] for r in rows if r['side'] == s and r['text'] == k])
                          for s in SIDES for k in KEYS for metric, aggregate in (('exact', sum), ('exact_gain', sum),
                                                                                ('cer', np.mean), ('ssim', np.mean))}})
    qualified = [r['arm'] for r in totals if r['arm'].startswith('tight') and
                 r['room_pass_seeds'] == r['wall_pass_seeds'] == len(protocol['seeds']) and
                 r['target_line_gain_seeds'] >= protocol['repeated_exact_gain_seeds'] and all(r[f'{s}_line_exact_gain'] >= 0 for s in SIDES)]
    refit = read(BOOTH / 'decision.json')['refit_qualified']
    csv_rows(OUTPUT / 'summary.csv', totals)
    csv_rows(OUTPUT / 'per_seed.csv', summary)
    csv_rows(OUTPUT / 'room_pairs.csv', rooms)
    csv_rows(OUTPUT / 'text_pairs.csv', details)
    csv_rows(OUTPUT / 'all_freeze_checks.csv', checks)
    write(OUTPUT / 'decision.json', {'qualified_photo_arms': qualified, 'prior_refit_qualified': refit,
                                     'advance_stage5': bool(qualified) and refit})
    contacts(frozen, protocol['seeds'])
    artifacts = ('summary.csv', 'per_seed.csv', 'room_pairs.csv', 'text_pairs.csv', 'all_freeze_checks.csv', 'decision.json', 'protocol.json',
                 *(f'{side}_{kind}_comparison.jpg' for side in SIDES for kind in KEYS))
    write(OUTPUT / 'verification.json', {'status': 'verified', 'rerendered_endpoints': 3 * len(protocol['seeds']),
                                         'verified_photo_updates': len(checks), 'paired_room_views': len(rooms),
                                         'paired_details': len(details), 'sha256': {name: sha(OUTPUT / name) for name in artifacts}})


if __name__ == '__main__':
    main()
