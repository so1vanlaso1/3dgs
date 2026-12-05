"""Verify and summarize the paired booth refit and interleaved continuations."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from prepare_split_or_rescan_booth_joint import OUTPUT
from register_split_or_rescan_stage2 import STAGE1, read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_stage3 import crop_score, read_csv


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_scores(folder, frozen):
    receipt = read(folder / 'receipt.json')
    paths = {key: folder / f'{key}.csv' for key in ('detail', 'room')}
    for key, path in paths.items():
        require(sha(path) == receipt['scores'][key], f'Changed {path}')
    detail, room = {}, {}
    for row in read_csv(paths['detail']):
        side, idx, kind = row['side'], int(row['frame']), row['text']
        key = side, idx, kind
        ref = frozen['panels'][side]['cameras']['score'][str(idx)]['crops'][kind]
        source_path, render_path = Path(ref['crop']), Path(row['render'])
        require(key not in detail and sha(source_path) == row['reference_sha256'] == ref['reference_crop_sha256'], f'Changed score source {key}')
        source = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        fresh = crop_score(render_path, source, np.ones_like(source, bool), ref['answer'])
        for field in ('render_sha256', 'ocr_raw', 'ocr_exact', 'cer', 'ssim', 'stroke_edge_error'):
            require(str(fresh[field]) == row[field], f'Changed recomputed {field} in {render_path}')
        detail[key] = row
    expected = {(side, int(idx), kind) for side, panel in frozen['panels'].items()
                for idx, camera in panel['cameras']['score'].items() for kind in camera['crops']}
    require(set(detail) == expected, f'Missing detail scores {folder}')
    for row in read_csv(paths['room']):
        frame = int(row['frame'])
        require(frame not in room and int(row['valid_pixels']) > 10000, f'Invalid room score {folder}/{frame}')
        room[frame] = row
    require(set(room) == set(frozen['shared_room']), f'Changed room scoring IDs at {folder}')
    return detail, room


def compare_room(seed, arm, before, after, guard):
    rows = []
    for idx, a in before.items():
        b = after[idx]
        require(int(a['valid_pixels']) == int(b['valid_pixels']), 'Room pixel populations differ')
        base, final = float(a['off_target_psnr_db']), float(b['off_target_psnr_db'])
        rows.append({'seed': seed, 'arm': arm, 'frame': idx, 'reference_db': base, 'psnr_db': final, 'delta_db': final-base})
    mean = float(np.mean([r['delta_db'] for r in rows]))
    worst = min(rows, key=lambda row: row['delta_db'])
    return rows, {'room_mean_psnr_db': float(np.mean([r['psnr_db'] for r in rows])), 'room_mean_delta_db': mean,
                  'room_worst_delta_db': worst['delta_db'], 'room_worst_frame': worst['frame'],
                  'room_pass': mean >= guard['mean_db'] and worst['delta_db'] >= guard['worst_db']}


def compare_detail(seed, arm, before, after):
    rows = []
    for (side, idx, kind), b in after.items():
        a = before[side, idx, kind]
        rows.append({'seed': seed, 'arm': arm, 'side': side, 'frame': idx, 'text': kind,
                     'answer': b['answer'], 'reference_ocr': a['ocr_raw'], 'ocr': b['ocr_raw'],
                     'reference_exact': int(a['ocr_exact']), 'exact': int(b['ocr_exact']),
                     'exact_gain': int(b['ocr_exact'])-int(a['ocr_exact']),
                     'cer': float(b['cer']), 'cer_delta': float(b['cer'])-float(a['cer']),
                     'ssim': float(b['ssim']), 'ssim_delta': float(b['ssim'])-float(a['ssim']),
                     'edge_error': float(b['stroke_edge_error']),
                     'edge_error_delta': float(b['stroke_edge_error'])-float(a['stroke_edge_error'])})
    return rows


def verify_arm(out, seed, arm, policy, protocol, frozen, schedule):
    folder = out / f'seed{seed}/interleave' / arm
    receipt = read(folder / 'receipt.json')
    side, split_side = policy
    expected_photos = frozen['panels'][side]['roles']['targeted'] if side else []
    require((receipt['photo_side'], receipt['photo_ids']) == (side, expected_photos), f'Incorrect photo package {seed}/{arm}')
    require(sha(folder / 'updates.csv') == receipt['updates_sha256'], f'Incorrect updates hash {seed}/{arm}')
    rows = read_csv(folder / 'updates.csv')
    expected = []
    for i, frame in enumerate(schedule['core'], 1):
        expected.append(('core_original', frame))
        if i % 10 == 0:
            j = i//10-1
            expected.append(('extra_targeted', expected_photos[j % 2]) if side else ('extra_original', schedule['extra'][j]))
    actual = [(row['role'], int(row['frame'])) for row in rows]
    require(actual == expected and len(actual) == protocol['core_updates']+protocol['extra_updates'], f'Incorrect interleave {seed}/{arm}')
    require(all(np.isfinite(float(row['loss'])) for row in rows), f'Nonfinite loss {seed}/{arm}')
    require(receipt['counts'] == dict(Counter(role for role, _ in actual)), f'Incorrect update counts {seed}/{arm}')
    base = out / f'seed{seed}/reserved/state.pt'
    require(receipt['start_sha256'] == sha(base), f'Unmatched fork source {seed}/{arm}')
    model = folder / 'model.pt'
    require(receipt['model_sha256'] == sha(model) and receipt['gaussians'] == protocol['gaussians'], f'Incorrect model payload {seed}/{arm}')
    params = torch.load(model, map_location='cpu', weights_only=True)
    require(all(len(p) == protocol['gaussians'] and torch.isfinite(p).all() for p in params.values()), f'Invalid model tensors {seed}/{arm}')
    moved = receipt['split']
    if split_side:
        require(moved['side'] == split_side and moved['split_count'] == protocol['split_dose']
                and len(set(moved['parents']) | set(moved['evicted'])) == 2 * protocol['split_dose'], f'Incorrect split lineage {seed}/{arm}')
    else:
        require(not moved, f'Unexpected split {seed}/{arm}')
    archive = receipt['archive_seconds']
    require(archive == (protocol['archive_seconds'] if side else 0.) and archive <= 4, f'Incorrect archived time charge {seed}/{arm}')
    return {'wall_with_archive_s': receipt['wall_seconds']+archive,
            'action_wall_pass': receipt['wall_seconds']+archive <= 180, 'peak_allocated_bytes': receipt['peak_allocated_bytes'],
            'peak_reserved_bytes': receipt['peak_reserved_bytes']}


def verify_reservation(folder, cap):
    receipt = read(folder / 'reserved/receipt.json')
    a, b = folder / 'dense/state.pt', folder / 'reserved/state.pt'
    alloc = folder / 'reserved/allocation.npz'
    require([sha(p) for p in (a, b, alloc)] == [receipt[k] for k in ('start_sha256', 'state_sha256', 'allocation_sha256')],
            f'Changed reservation at {folder}')
    with np.load(alloc) as data:
        slots = np.concatenate((data['left'], data['right']))
        untouched = np.setdiff1d(np.arange(cap), slots)
        require(len(np.unique(slots)) == len(slots) == sum(receipt['replaced_per_side']), f'Duplicate reserved slots {folder}')
    dense, reserved = (torch.load(p, map_location='cpu', weights_only=True) for p in (a, b))
    for key, p in dense['params'].items():
        q = reserved['params'][key]
        require(len(q) == cap and torch.equal(p[untouched], q[untouched]), f'Changed retained {key} rows')
        raw_state = dense['optimizers'][key]['state'][0]
        refit_state = reserved['optimizers'][key]['state'][0]
        require(torch.equal(raw_state['step'], refit_state['step']), f'Changed Adam step {key}')
        for moment in ('exp_avg', 'exp_avg_sq'):
            require(torch.equal(raw_state[moment][untouched], refit_state[moment][untouched])
                    and not torch.count_nonzero(refit_state[moment][slots]), f'Incorrect preserved Adam {key}/{moment}')


def verify_common_core(folder, source, schedule, cap):
    receipt = read(folder / 'receipt.json')
    require(receipt['start_sha256'] == sha(source), f'Incorrect core fork source {folder}')
    require(receipt['updates_sha256'] == sha(folder / 'updates.csv'), f'Incorrect core updates hash {folder}')
    rows = read_csv(folder / 'updates.csv')
    require([(r['role'], int(r['frame'])) for r in rows] == [('core_original', idx) for idx in schedule['core']],
            f'Changed original-view sequence at {folder}')
    require(all(np.isfinite(float(row['loss'])) for row in rows) and receipt['gaussians'] == cap,
            f'Invalid common core at {folder}')
    require(receipt['model_sha256'] == sha(folder / 'model.pt'), f'Incorrect core model hash {folder}')


def contacts(out, frozen, seeds, arms):
    for side, panel in frozen['panels'].items():
        for kind in ('line', 'heading'):
            columns = ['source', 'sparse_reference', 'dense_core', 'reserved_core', *arms]
            rows = [(seed, idx, p['crops'][kind]) for seed in seeds for idx, p in panel['cameras']['score'].items() if kind in p['crops']]
            if not rows:
                continue
            w, h = 340, 110
            sheet = Image.new('RGB', (w*len(columns), h*(len(rows)+1)), '#f5f4ef')
            draw = ImageDraw.Draw(sheet)
            for j, arm in enumerate(columns):
                draw.text((w*j+9, 22), arm.replace('_', ' '), fill='#171716')
            for i, (seed, idx, ref) in enumerate(rows, 1):
                for j, arm in enumerate(columns):
                    path = Path(ref['crop']) if arm == 'source' else (
                        out / f'seed{seed}' / (f'interleave/{arm}' if arm in arms else arm) / f'{side}_{int(idx):06}_{kind}.png')
                    with Image.open(path) as image:
                        image.thumbnail((w-16, h-30))
                        sheet.paste(image, (w*j+8, h*i+25))
                    if j == 0:
                        draw.text((8, h*i+4), f'Seed {seed} · Newscan frame {idx}', fill='#171716')
            sheet.save(out / f'{side}_{kind}_comparison.jpg', quality=93)


@torch.no_grad()
def render_checks(out, frozen, protocol):
    from register_split_or_rescan_stage2 import project
    from run_split_or_rescan_booth_joint import BoothText
    from run_split_or_rescan_joint import gpu_camera
    from run_split_or_rescan_stage3 import render

    booth = BoothText(out, frozen)
    warm_rows = []
    for seed in protocol['seeds']:
        folder = out / f'seed{seed}'
        destination = folder / 'dense_warm_scores'
        destination.mkdir(exist_ok=True)
        packet = torch.load(folder / 'dense/state.pt', map_location='cpu', weights_only=True)
        params = {k: x.cuda() for k, x in packet['params'].items()}
        rows = booth.room_score(params, destination)
        earlier = {int(row['frame']): row for row in read_csv(folder / 'sparse_reference/room.csv')}
        paired, _ = compare_room(seed, 'dense_warm_vs_sparse_1601', earlier, {r['frame']: r for r in rows}, protocol['refit_room_guard'])
        warm_rows.extend(paired)
        csv_rows(destination / 'detail.csv', booth.detail(destination, params, protocol['warm_updates']))
        csv_rows(destination / 'room.csv', rows)
    csv_rows(out / 'equal_warm_room_pairs.csv', warm_rows)

    # Use the middle seed and a prespecified near-front view on each side.
    seed = protocol['seeds'][len(protocol['seeds'])//2]
    branch_names = ('original', 'left', 'right')
    folder = out / f'seed{seed}/interleave'
    size = (350, 742)
    sheet = Image.new('RGB', (4*(size[0]+16), 2*(size[1]+62)), '#f5f4ef')
    draw = ImageDraw.Draw(sheet)
    for row, (side, frame) in enumerate((('left', 2277), ('right', 10022))):
        camera = frozen['panels'][side]['cameras']['score'][str(frame)]
        quad = booth.regions[side]['panel'].copy()
        quad[:2] += .18 * (quad[:2] - quad[[3, 2]])
        uv, _ = project(quad, np.asarray(camera['pose']), np.asarray(camera['k_opencv']))
        w, h = size
        perspective = cv2.getPerspectiveTransform(uv.astype(np.float32), np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]))
        view, k = gpu_camera(camera)
        rasters = [cv2.cvtColor(cv2.imread(camera['image'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)]
        for name in branch_names:
            params = {key: t.cuda() for key, t in torch.load(folder / name / 'model.pt', map_location='cpu', weights_only=True).items()}
            pred, _, _ = render(params, view, k, booth.size)
            rasters.append(pred[0].clamp(0, 1).mul(255).round().byte().cpu().numpy())
        for col, (name, rgb) in enumerate(zip(('Source RGB', 'Extra original views', 'Left photos', 'Right photos'), rasters)):
            x, y = col*(w+16)+8, row*(h+62)
            draw.text((x, y+8), f'{side.capitalize()} panel | {name}', fill='#171716')
            rectified = cv2.warpPerspective(rgb, perspective, size, flags=cv2.INTER_LINEAR)
            sheet.paste(Image.fromarray(rectified), (x, y+31))
    sheet.save(out / 'booth_both_panels.jpg', quality=95)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-checks', action='store_true')
    args = parser.parse_args()
    out = OUTPUT
    protocol, frozen, complete = [read(out / f'{name}.json') for name in ('protocol', 'input_freeze', 'complete')]
    require(sha(out / 'protocol.json') == complete['protocol_sha256'], 'Training protocol changed')
    if args.render_checks:
        render_checks(out, frozen, protocol)
        return
    require(set(frozen['fit']).isdisjoint(frozen['room']), 'Booth fit and score views overlap')
    require(set(frozen['original_fit']) <= set(frozen['fit']), 'Original fit images were dropped')
    for name, panel in frozen['panels'].items():
        require(len(panel['roles']['score']) == len(panel['roles']['targeted']) == 2, f'Incomplete source roles {name}')
        for idx, ref in panel['cameras']['targeted'].items():
            require(sha(Path(ref['image'])) == ref['rgb_sha256'] and ref['checks']['count'] >= 10, f'Invalid booth target input {name}/{idx}')
    pairs, text_pairs, refit, per_seed = [], [], [], []
    for seed in protocol['seeds']:
        folder = out / f'seed{seed}'
        verify_reservation(folder, protocol['gaussians'])
        schedule = read(folder / 'schedule.json')
        require(set(schedule['core']+schedule['extra']) <= set(frozen['fit']), 'Score images leaked into training')
        for start in ('dense', 'reserved'):
            verify_common_core(folder / f'{start}_core', folder / start / 'state.pt', schedule, protocol['gaussians'])
        references = {arm: verify_scores(folder / arm, frozen) for arm in ('sparse_reference', 'dense_core', 'reserved_core')}
        for arm, parent in [('dense_core', 'sparse_reference'), ('reserved_core', 'dense_core'), ('reserved_vs_sparse', 'sparse_reference')]:
            actual = 'reserved_core' if arm == 'reserved_vs_sparse' else arm
            detail_base, room_base = references[parent]
            detail, room = references[actual]
            room_pairs, stats = compare_room(seed, arm, room_base, room, protocol['refit_room_guard'])
            pairs.extend(room_pairs)
            text_pairs.extend(compare_detail(seed, arm, detail_base, detail))
            refit.append({'seed': seed, 'contrast': arm, 'reference': parent, **stats})
        control, control_room = verify_scores(folder / 'interleave/original', frozen)
        for arm, policy in protocol['arms'].items():
            cost = verify_arm(out, seed, arm, policy, protocol, frozen, schedule)
            detail, room = (control, control_room) if arm == 'original' else verify_scores(folder / 'interleave' / arm, frozen)
            room_pairs, stats = compare_room(seed, arm, control_room, room, protocol['room_guard'])
            detail_pairs = compare_detail(seed, arm, control, detail)
            pairs.extend(room_pairs)
            text_pairs.extend(detail_pairs)
            per_seed.append({'seed': seed, 'arm': arm, **stats, **cost,
                             **{f'{side}_{key}_{metric}': sum(row[metric] for row in detail_pairs if row['side'] == side and row['text'] == key)
                                for side in frozen['panels'] for key in ('line', 'heading') for metric in ('exact', 'exact_gain')}})
        print(f'Booth {seed} branch and refit artifacts verified', flush=True)
    csv_rows(out / 'room_pairs.csv', pairs)
    csv_rows(out / 'text_pairs.csv', text_pairs)
    csv_rows(out / 'refit_per_seed.csv', refit)
    csv_rows(out / 'per_seed.csv', per_seed)
    sides = list(frozen['panels'])
    summary = []
    for arm, (side, split_side) in protocol['arms'].items():
        values = [r for r in per_seed if r['arm'] == arm]
        rows = [r for r in text_pairs if r['arm'] == arm]
        summary.append({'arm': arm, 'photo_side': side, 'split_side': split_side,
                        'room_pass_seeds': sum(r['room_pass'] and r['action_wall_pass'] for r in values),
                        'room_mean_delta_db': float(np.mean([r['room_mean_delta_db'] for r in values])),
                        'room_worst_delta_db': min(r['room_worst_delta_db'] for r in values),
                        'max_wall_with_archive_s': max(r['wall_with_archive_s'] for r in values),
                        'max_allocated_mib': max(r['peak_allocated_bytes'] for r in values)/2**20,
                        'max_reserved_mib': max(r['peak_reserved_bytes'] for r in values)/2**20,
                        **{f'{s}_line_{k}': (sum(r[k] for r in rows if r['side'] == s and r['text'] == 'line'))
                           for s in sides for k in ('exact', 'exact_gain')},
                        **{f'{s}_heading_exact': sum(r[f'{s}_heading_exact'] for r in values) for s in sides},
                        **{f'{s}_line_{k}': float(np.mean([r[k] for r in rows if r['side'] == s and r['text'] == 'line']))
                           for s in sides for k in ('ssim', 'cer', 'edge_error')},
                        'target_seeds_with_gain': sum(r[f'{side}_line_exact_gain'] > 0 for r in values) if side else 0})
    csv_rows(out / 'summary.csv', summary)
    count = len(protocol['seeds'])
    qualification = []
    for side in sides:
        for kind in ('line', 'heading'):
            rows = [r for r in text_pairs if r['arm'] == 'reserved_vs_sparse' and r['side'] == side and r['text'] == kind]
            if not rows:
                continue
            ss, edge = [float(np.mean([r[key] for r in rows])) for key in ('ssim_delta', 'edge_error_delta')]
            qualification.append({'side': side, 'text': kind, 'ssim_delta': ss, 'edge_error_delta': edge,
                                  'exact_gain': sum(r['exact_gain'] for r in rows), 'comparisons': len(rows),
                                  'passes': ss >= -protocol['sharpness_ssim_loss'] and edge <= protocol['sharpness_edge_error_increase']})
    dense_room = [r for r in refit if r['contrast'] == 'dense_core']
    reserved_room = [r for r in refit if r['contrast'] == 'reserved_core']
    dense_gain = float(np.mean([r['room_mean_delta_db'] for r in dense_room]))
    reservation_gain_vs_sparse = float(np.mean([r['room_mean_delta_db'] for r in refit if r['contrast'] == 'reserved_vs_sparse']))
    refit_pass = bool(all(r['passes'] for r in qualification) and dense_gain > 0 and reservation_gain_vs_sparse > 0
                      and len(reserved_room) == count and all(r['room_pass'] for r in reserved_room))
    eligible = [r for r in summary if r['photo_side'] and r['room_pass_seeds'] == count and r[f'{r["photo_side"]}_line_exact_gain'] > 0
                and all(r[f'{s}_line_exact_gain'] >= 0 for s in sides) and r['target_seeds_with_gain'] >= protocol['repeated_exact_gain_seeds']]
    fixed_side = min(sides, key=lambda s: max(cam['target_width_px'] for cam in frozen['panels'][s]['cameras']['fit'].values()))
    arms_passed = [r for r in summary if r['room_pass_seeds'] == count]

    def reach(rows):
        return max(sum(r[f'{s}_line_exact'] for s in sides) for r in rows)

    control = [r for r in summary if r['arm'] == 'original']
    fixed = [r for r in arms_passed if r['arm'] == fixed_side]
    best_fixed = [r for r in arms_passed if not r['split_side']]
    mixed = [r for r in arms_passed if r['split_side']]
    base_geom = read(STAGE1 / 'geometry/metrics.json')
    dense_geom = read(out / 'geometry/metrics.json')
    decision = {'refit_sharpness': qualification, 'refit_qualified': refit_pass,
                'dense_room_gain_db': dense_gain, 'reserved_room_gain_vs_sparse_db': reservation_gain_vs_sparse,
                'reserve_room_delta_db': float(np.mean([r['room_mean_delta_db'] for r in reserved_room])),
                'reserve_room_pass_seeds': sum(r['room_pass'] for r in reserved_room),
                'repeatable_exact_photo_arms': [r['arm'] for r in eligible], 'advance_stage5': refit_pass and bool(eligible),
                'fixed_photo_assignment': fixed_side, 'fixed_photo_rule_exact': reach(fixed or control),
                'best_fixed_with_original_fallback_exact': reach(best_fixed or control),
                'best_mixed_with_fixed_fallback_exact': reach(mixed + (fixed or control)),
                'geometry_source_metrics_sha256': sha(STAGE1 / 'geometry/metrics.json'),
                'geometry_dense_metrics_sha256': sha(out / 'geometry/metrics.json'),
                'geometry_triangles': [base_geom['triangles'], dense_geom['triangles']],
                'geometry_hit_fraction': [g['heldout']['hit_fraction_of_reference'] for g in (base_geom, dense_geom)],
                'geometry_within_50mm_fraction': [g['heldout']['absolute_50mm_fraction_of_reference'] for g in (base_geom, dense_geom)],
                'geometry_hit_p95_mm': [g['heldout']['absolute_mm']['p95'] for g in (base_geom, dense_geom)]}
    write(out / 'decision.json', decision)
    contacts(out, frozen, protocol['seeds'], protocol['arms'])
    write(out / 'verification.json', {'status': 'verified', 'booth_stage4_run_complete': True, 'seed_count': count,
                                      'trained_branch_count': count * len(protocol['arms']),
                                      'paired_room_rows': len(pairs), 'paired_text_rows': len(text_pairs),
                                      'sha256': {name: sha(out / name) for name in ('summary.csv', 'per_seed.csv', 'room_pairs.csv',
                                                                                   'text_pairs.csv', 'decision.json', 'protocol.json')}})


if __name__ == '__main__':
    main()
