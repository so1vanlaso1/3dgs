"""Verify the update, capture and count budgets and score the matched gallery follow-up."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from iphone_rescan_alignment import NativeFrames, rgb_depth
from prepare_split_or_rescan_exposure import OUTPUT, SOURCE
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_stage3 import read_csv


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_rows(folder, receipt):
    path = folder / 'updates.csv'
    check(sha(path) == receipt['updates_sha256'], f'Changed update ledger in {folder}')
    rows = read_csv(path)
    check(all(math.isfinite(float(r['loss'])) for r in rows), f'Nonfinite training loss in {folder}')
    return [(int(r['step']), r['role'], int(r['frame'])) for r in rows]


def verify_scores(folder, root, setup, receipt, horizon):
    for label in ('detail', 'room'):
        check(sha(folder / f'{label}.csv') == receipt['scores'][label], f'Changed {label} scores in {folder}')
    detail = read_csv(folder / 'detail.csv')
    expected = {(name, frame) for name, panel in setup['panels'].items() for frame in panel['roles']['score']}
    check(len(detail) == len(expected) and {(row['artifact'], int(row['frame'])) for row in detail} == expected,
          f'Unmatched title views in {folder}')
    for row in detail:
        name, frame = row['artifact'], int(row['frame'])
        ref = root / 'references' / f'{name}_{frame:06}.png'
        check(int(row['horizon']) == horizon and sha(folder / f'{horizon:04}_{frame:06}.png') == row['render_sha256']
              and sha(ref) == row['reference_crop_sha256'] and sha(ref) == sha(SOURCE / 'references' / ref.name),
              f'Changed matched crop in {folder}/{frame}')
    room_rows = read_csv(folder / 'room.csv')
    room = {int(row['frame']): row for row in room_rows}
    check(sorted(room) == setup['room_holdout'] and len(room) == len(room_rows), f'Unmatched room views in {folder}')
    for frame, row in room.items():
        check(math.isfinite(float(row['off_target_psnr_db'])), f'Nonfinite room score for {folder}/{frame}')
        if row['preview_sha256']:
            check(sha(folder / f'room_{frame:06}.jpg') == row['preview_sha256'], f'Changed room preview for {folder}/{frame}')
    return detail, room


def compare_room(control, branch):
    for frame, base in control.items():
        row = branch[frame]
        check((base['mask_sha256'], base['valid_pixels']) == (row['mask_sha256'], row['valid_pixels']),
              f'Off-target room mask changed for frame {frame}')
    return {f: float(branch[f]['off_target_psnr_db']) - float(row['off_target_psnr_db']) for f, row in control.items()}


def average(values):
    return float(np.mean(list(values)))


def gallery_fit(out, setup, protocol, room, warm_room):
    old, new = (read(root / 'geometry/metrics.json')['heldout'] for root in (SOURCE, out))
    old_rows, new_rows = (read_csv(root / 'geometry/heldout.csv') for root in (SOURCE, out))
    check([row['frame'] for row in old_rows] == [row['frame'] for row in new_rows]
          and [row['reference_pixels'] for row in old_rows] == [row['reference_pixels'] for row in new_rows],
          'Mesh scores did not use the same held-out LiDAR reference pixels')
    result = {'original_fit_frames': len(setup['retained_original_fit']), 'enhanced_fit_frames': len(setup['fit'])}
    for key, values in (('stage4_joint', (old, old_rows)), ('dense_fit', (new, new_rows))):
        metrics, rows = values
        eligible = metrics['valid_reference_pixels']
        result[key] = {'mesh_hit_fraction': metrics['hit_pixels'] / eligible,
                       'mesh_within_50mm_fraction_of_all_eligible': sum(int(row['absolute_50mm_pixels']) for row in rows) / eligible,
                       'mesh_median_hit_error_mm': metrics['absolute_mm']['median'],
                       'mesh_p95_hit_error_mm': metrics['absolute_mm']['p95']}
    with np.load(SOURCE / 'geometry/heldout_mesh_depth.npz') as before, np.load(out / 'geometry/heldout_mesh_depth.npz') as after:
        check(np.array_equal(before['frames'], after['frames']), 'Changed mesh raycast cameras')
        errors = {'stage4_joint': [], 'dense_fit': []}
        for frame, a, b in zip(after['frames'], before['depth_m'], after['depth_m']):
            depth, confidence = rgb_depth(out / 'source', int(frame))
            valid = (confidence == 2) & (depth >= 250) & (depth <= 5000) & np.isfinite(a) & np.isfinite(b)
            reference = depth[valid].astype(np.float32) * .001
            errors['stage4_joint'].append(np.abs(a[valid] - reference) * 1000)
            errors['dense_fit'].append(np.abs(b[valid] - reference) * 1000)
    for key, groups in errors.items():
        mm = np.concatenate(groups)
        result[key].update({'shared_hit_pixels': len(mm), 'shared_hit_median_mm': float(np.median(mm)),
                            'shared_hit_p95_mm': float(np.percentile(mm, 95)),
                            'shared_hit_within_50mm_fraction': float(np.mean(mm <= 50))})
    deltas = []
    for seed in protocol['seeds']:
        stage4 = {int(row['frame']): row for row in read_csv(SOURCE / f'seed{seed}/AA/room.csv')}
        warm_delta = compare_room(stage4, warm_room[seed])
        core_delta = compare_room(stage4, room[seed])
        for frame in core_delta:
            deltas.append({'seed': seed, 'frame': frame, 'stage4_native_db': stage4[frame]['off_target_psnr_db'],
                           'dense_shared_warm_db': warm_room[seed][frame]['off_target_psnr_db'],
                           'dense_plus_core_db': room[seed][frame]['off_target_psnr_db'],
                           'core_gain_db': core_delta[frame], 'warm_gain_db': warm_delta[frame]})
    result['stage4_native_mean_db'] = average(float(r['stage4_native_db']) for r in deltas)
    result['dense_warm_mean_db'] = average(float(r['dense_shared_warm_db']) for r in deltas)
    result['dense_core_mean_db'] = average(float(r['dense_plus_core_db']) for r in deltas)
    result['dense_core_mean_gain_db'] = average(r['core_gain_db'] for r in deltas)
    result['dense_core_worst_delta_db'] = min(r['core_gain_db'] for r in deltas)
    result['dense_core_improved_views'] = sum(r['core_gain_db'] > 0 for r in deltas)
    result['stage4_room_seed_views'] = len(deltas)
    result['mesh_coverage_gain_fraction'] = result['dense_fit']['mesh_hit_fraction'] - result['stage4_joint']['mesh_hit_fraction']
    gate = protocol['fit_improvement']
    result['fit_improvement_passed'] = (result['mesh_coverage_gain_fraction'] >= gate['minimum_mesh_coverage_gain_fraction']
                                       and result['dense_core_mean_gain_db'] >= gate['minimum_room_mean_psnr_gain_db'])
    csv_rows(out / 'gallery_fit_deltas.csv', deltas)
    write(out / 'gallery_fit.json', result)
    return result


def verify_branch(folder, root, setup, protocol, seed, timing, arm, warm, common, core_rows, extra, camera_times):
    receipt = read(folder / 'receipt.json')
    source = common / 'state.pt' if timing == 'append' else warm / 'state.pt'
    check((receipt['seed'], receipt['timing'], receipt['arm']) == (seed, timing, arm)
          and receipt['start_sha256'] == read(source.parent / 'receipt.json')['state_sha256']
          and receipt['gaussians'] == protocol['gaussians_cap']
          and sha(folder / 'model.pt') == receipt['model_sha256'], f'Invalid branch receipt for {folder}')
    model = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    shapes = {'means': (3,), 'quats': (4,), 'scales': (3,), 'opacities': (), 'sh0': (1, 3), 'shN': (15, 3)}
    check(set(model) == set(shapes) and all(model[key].shape == (protocol['gaussians_cap'], *shape)
                                            and np.isfinite(model[key].numpy()).all() for key, shape in shapes.items()),
          f'Model readback did not match its population or has nonfinite parameters in {folder}')
    full = protocol['core_original'] + protocol['extra_updates']
    capture = receipt['capture']
    if arm == 'original':
        extras = [('extra_original', f) for f in extra]
        check(capture['passes'] == 0 and capture['accepted_frames'] == [] and capture['archive_seconds'] == 0,
              f'Original RGB control used a separate pass in {folder}')
    else:
        panel = setup['panels'][arm]
        accepted = panel['roles']['targeted']
        first, last = panel['windows']['targeted']
        check(capture['passes'] == 1 and capture['accepted_frames'] == accepted and len(accepted) == 2
              and capture['archive_first_last_frame'] == [first, last] and capture['window_frame_count'] == last - first + 1
              and 0 < capture['archive_seconds'] <= protocol['recorded_pass_seconds_limit']
              and math.isclose(capture['archive_seconds'], float(camera_times[last] - camera_times[first]), abs_tol=1e-9),
              f'Invalid charged target photo window in {folder}')
        extras = [('extra_targeted', accepted[i % 2]) for i in range(len(extra))]
    rows = verify_rows(folder, receipt)
    expected = [(r, f) for _, r, f in core_rows]
    if timing == 'append':
        expected += extras
        actual = core_rows + rows
    else:
        for index, event in enumerate(extras):
            expected.insert((index + 1) * 11 - 1, event)
        actual = rows
    start = protocol['shared_warm_updates']
    check(actual == [(i, r, f) for i, (r, f) in enumerate(expected, start)] and len(actual) == full,
          f'Original or extra update order changed in {folder}')
    seconds = receipt['branch_wall_seconds'] + receipt['shared_core_wall_seconds'] + capture['archive_seconds']
    check(receipt['core_updates'] == len(core_rows) and receipt['extra_updates'] == len(extras)
          and math.isclose(seconds, receipt['wall_including_core_and_capture_seconds'], abs_tol=1e-9)
          and receipt['wall_cap_pass'] and seconds <= protocol['action_wall_seconds_including_capture_limit'],
          f'Action exceeded its budget in {folder}')
    details, room = verify_scores(folder, root, setup, receipt, full)
    return receipt, details, room


def contact(out, setup, seed):
    native = NativeFrames(out / 'dataset_audit', (1920, 1440))
    paths = [SOURCE / f'seed{seed}/AA', out / f'seed{seed}/core', out / f'seed{seed}/append/original',
             out / f'seed{seed}/append/tombs', out / f'seed{seed}/interleave/tombs']
    frames = (1832, 8580, 11390, 13525, 19630)
    labels = ('Source RGB', 'Stage 4 native', 'Denser fit + core', 'Appended original RGB', 'Appended Tombs photos', 'Interleaved Tombs photos')
    sheet = np.full((len(frames) * 282 + 30, len(labels) * 210, 3), 30, np.uint8)
    for column, label in enumerate(labels):
        cv2.putText(sheet, label, (column * 210 + 6, 20), cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1, cv2.LINE_AA)
    for row, frame in enumerate(frames):
        rgb = [cv2.cvtColor(native[frame], cv2.COLOR_RGB2BGR)] + [cv2.imread(str(p / f'room_{frame:06}.jpg')) for p in paths]
        y = row * 282 + 30
        for column, blob in enumerate(rgb):
            x = column * 210 + 6
            tile = cv2.resize(cv2.rotate(blob, cv2.ROTATE_90_CLOCKWISE), (198, 264), interpolation=cv2.INTER_AREA)
            sheet[y:y + 264, x:x + 198] = tile
        cv2.putText(sheet, str(frame), (6, y + 276), cv2.FONT_HERSHEY_SIMPLEX, .40, (240, 240, 240), 1, cv2.LINE_AA)
    check(cv2.imwrite(str(out / f'gallery_seed{seed}_comparison.jpg'), sheet), 'Failed to write gallery image')
    for panel, record in setup['panels'].items():
        labels = ('Source RGB', 'Stage 4 native', 'Refit + core', 'Append original', 'Append targeted', 'Interleave original', 'Interleave targeted')
        sheet = np.full((len(labels) * 102, 1410, 3), 30, np.uint8)
        for column, frame in enumerate(record['roles']['score']):
            samples = [out / 'references' / f'{panel}_{frame:06}.png', paths[0] / f'1000_{frame:06}.png',
                       paths[1] / f'1000_{frame:06}.png']
            samples += [out / f'seed{seed}/{timing}/{arm}/1100_{frame:06}.png'
                        for timing in ('append', 'interleave') for arm in ('original', panel)]
            for row, source in enumerate(samples):
                tile = cv2.imread(str(source))
                x, y = 125 + 641 * column, 102 * row + 4
                sheet[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
                cv2.putText(sheet, str(frame), (x, y + 93), cv2.FONT_HERSHEY_SIMPLEX, .4, (230, 230, 230), 1, cv2.LINE_AA)
                if column == 0:
                    cv2.putText(sheet, labels[row], (4, y + 38), cv2.FONT_HERSHEY_SIMPLEX, .39, (230, 230, 230), 1, cv2.LINE_AA)
        check(cv2.imwrite(str(out / f'{panel}_seed{seed}_comparison.jpg'), sheet), 'Failed to write title image')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    out = parser.parse_args().output
    setup, protocol, done = (read(out / f'{name}.json') for name in ('preparation', 'protocol', 'complete'))
    check(done['status'] == 'complete' and done['seeds'] == protocol['seeds']
          and done['arms_per_seed'] == len(protocol['timings']) * len(protocol['arms'])
          and done['protocol_sha256'] == sha(out / 'protocol.json') and protocol['preparation_sha256'] == sha(out / 'preparation.json')
          and protocol['source_protocol_sha256'] == sha(SOURCE / 'protocol.json'), 'Input manifests changed')
    cap = protocol['gaussians_cap']
    with np.load(out / 'geometry/camera_split.npz') as cameras:
        camera_times = cameras['timestamps_s']
        withheld = set(cameras['withheld'].tolist())
    fit = set(setup['fit'])
    roles = [f for panel in setup['panels'].values() for frames in panel['roles'].values() for f in frames]
    check(not fit & withheld and set(roles) <= withheld and not set(roles) & set(setup['room_holdout'])
          and len(set(roles)) == len(roles), 'Original, supplemental or score groups overlap')
    prior_rgb = NativeFrames(SOURCE / 'dataset_audit', (1920, 1440))
    new_rgb = NativeFrames(out / 'dataset_audit', (1920, 1440))
    check(prior_rgb.ids == sorted(setup['retained_original_fit'] + setup['room_holdout'])
          and new_rgb.ids == sorted(setup['fit'] + setup['room_holdout']), 'Cached RGB frame IDs changed')
    for frame in prior_rgb.ids:
        check(np.array_equal(prior_rgb[frame], new_rgb[frame]), f'Original or room RGB was changed at frame {frame}')
    arm_rows, room_pairs, detail_pairs, warm_room, core_room = [], [], [], {}, {}
    guard = protocol['room_guard']
    for seed in protocol['seeds']:
        folder = out / f'seed{seed}'
        warm, common = folder / 'warm', folder / 'core'
        warm_receipt, core_receipt = [read(p / 'receipt.json') for p in (warm, common)]
        for path, rec in ((warm, warm_receipt), (common, core_receipt)):
            check(rec['state_sha256'] == sha(path / 'state.pt') and rec['seed'] == seed, f'Invalid checkpoint for {path}')
        check(warm_receipt['growth']['after'] == cap and warm_receipt['growth']['split'] == 64 and warm_receipt['growth']['pruned'] == 0
              and core_receipt['gaussians'] == cap and core_receipt['start_sha256'] == warm_receipt['state_sha256'],
              f'Changed population or warm start for {seed}')
        warm_rows = verify_rows(warm, warm_receipt)
        check(len(warm_rows) == protocol['shared_warm_updates'] and {f for _, _, f in warm_rows} == fit
              and all(i == s and r == 'warm_fit' for i, (s, r, _) in enumerate(warm_rows)), f'Invalid fit coverage for {seed}')
        schedule = SOURCE / f'seed{seed}/sequence.npy'
        start = protocol['native_event_step'] + 1
        ids = np.load(schedule)[start:start + protocol['core_original'] + protocol['extra_updates']].tolist()
        core, extra = ids[:protocol['core_original']], ids[protocol['core_original']:]
        check(set(ids) <= set(setup['retained_original_fit']) and read(folder / 'original_schedule.json') ==
              {'sequence_source_sha256': sha(schedule), 'core': core, 'extra': extra}, f'Changed original schedule for {seed}')
        rows = verify_rows(common, core_receipt)
        check(rows == [(i, 'core_original', f) for i, f in enumerate(core, protocol['shared_warm_updates'])],
              f'Wrong shared core update order for {seed}')
        _, warm_room[seed] = verify_scores(warm, out, setup, warm_receipt, 0)
        _, core_room[seed] = verify_scores(common, out, setup, core_receipt, len(core))
        for timing in protocol['timings']:
            results = {arm: verify_branch(folder / timing / arm, out, setup, protocol, seed, timing, arm, warm, common,
                                          rows, extra, camera_times) for arm in protocol['arms']}
            _, control_details, control_room = results['original']
            for arm, (receipt, detail, room) in results.items():
                deltas = compare_room(control_room, room)
                worst = min(deltas, key=deltas.get)
                mean = average(deltas.values())
                passed = mean >= -guard['mean_loss_db'] and deltas[worst] >= -guard['worst_view_loss_db']
                summary = {'seed': seed, 'timing': timing, 'arm': arm, 'room_mean_db': average(float(row['off_target_psnr_db']) for row in room.values()),
                           'room_mean_delta_db': mean, 'room_worst_delta_db': deltas[worst], 'room_worst_frame': worst, 'room_guard_passed': passed,
                           'views_over_mean_loss': sum(d < -guard['mean_loss_db'] for d in deltas.values()),
                           'views_over_worst_loss': sum(d < -guard['worst_view_loss_db'] for d in deltas.values()),
                           'action_seconds': receipt['wall_including_core_and_capture_seconds'], 'capture_seconds': receipt['capture']['archive_seconds'],
                           'peak_allocated_mib': max(receipt['peak_allocated_bytes'], core_receipt['peak_allocated_bytes'] if timing == 'append' else 0) / 2**20,
                           'peak_reserved_mib': max(receipt['peak_reserved_bytes'], core_receipt['peak_reserved_bytes'] if timing == 'append' else 0) / 2**20}
                for name in setup['panels']:
                    local = [r for r in detail if r['artifact'] == name]
                    summary[f'{name}_exact'] = sum(int(r['ocr_exact']) for r in local)
                    summary[f'{name}_cer'] = average(float(r['cer']) for r in local)
                    summary[f'{name}_ssim'] = average(float(r['ssim']) for r in local)
                arm_rows.append(summary)
                room_pairs.extend({'seed': seed, 'timing': timing, 'arm': arm, 'frame': f, 'control_db': control_room[f]['off_target_psnr_db'],
                                   'branch_db': room[f]['off_target_psnr_db'], 'delta_db': d, 'mask_sha256': room[f]['mask_sha256']}
                                  for f, d in deltas.items())
                control = {(r['artifact'], r['frame']): r for r in control_details}
                for row in detail:
                    baseline = control[row['artifact'], row['frame']]
                    metrics = {f'delta_{key}': float(row[key]) - float(baseline[key]) for key in ('ocr_exact', 'ssim', 'cer', 'psnr_db', 'stroke_edge_error')}
                    detail_pairs.append({'seed': seed, 'timing': timing, 'arm': arm, **row, 'control_ocr': baseline['ocr_raw'], **metrics})
        contact(out, setup, seed)
    fit_result = gallery_fit(out, setup, protocol, core_room, warm_room)
    summaries = []
    for timing in protocol['timings']:
        for arm in protocol['arms']:
            group = [r for r in arm_rows if r['timing'] == timing and r['arm'] == arm]
            worst = min(group, key=lambda r: r['room_worst_delta_db'])
            summary = {'timing': timing, 'arm': arm, 'room_pass_seeds': sum(r['room_guard_passed'] for r in group),
                       'room_mean_delta_db': average(r['room_mean_delta_db'] for r in group),
                       'room_worst_delta_db': worst['room_worst_delta_db'], 'room_worst_frame': worst['room_worst_frame'],
                       'room_worst_seed': worst['seed'], 'views_over_worst_loss': sum(r['views_over_worst_loss'] for r in group)}
            for name in setup['panels']:
                for key in ('exact', 'cer', 'ssim'):
                    field = f'{name}_{key}'
                    summary[field] = sum(r[field] for r in group) if key == 'exact' else average(r[field] for r in group)
            summaries.append(summary)
    csv_rows(out / 'per_seed.csv', arm_rows)
    csv_rows(out / 'room_pairs.csv', room_pairs)
    csv_rows(out / 'detail_pairs.csv', detail_pairs)
    csv_rows(out / 'summary.csv', summaries)
    write(out / 'verification.json', {'complete': True, 'branches': len(arm_rows), 'room_seed_view_comparisons': len(room_pairs),
                                     'detail_seed_view_comparisons': len(detail_pairs), 'gaussians': cap,
                                     'byte_identical_original_and_room_rgb_frames': len(prior_rgb.ids),
                                     'fit_improvement_passed': fit_result['fit_improvement_passed'], 'protocol_sha256': sha(out / 'protocol.json'),
                                     'summary_sha256': sha(out / 'summary.csv'), 'gallery_fit_sha256': sha(out / 'gallery_fit.json'),
                                     'primary': next(r for r in summaries if [r['timing'], r['arm']] == protocol['primary'])})
    print(f'Verified {len(arm_rows)} branches and {len(room_pairs)} room seed-view pairs.', flush=True)


if __name__ == '__main__':
    main()
