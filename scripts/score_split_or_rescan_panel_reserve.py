"""Qualify the panel refit and audit the matched continuation outcomes."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from prepare_split_or_rescan_exposure import OUTPUT as DENSE, SOURCE
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_exposure import average, check, compare_room, verify_branch, verify_rows, verify_scores
from score_split_or_rescan_stage3 import read_csv


OUTPUT = DENSE.with_name('stage4_panel_reserve_20261130')
TITLE_METRICS = ('ssim', 'cer', 'stroke_edge_error')


def room_scores(path):
    return {int(row['frame']): row for row in read_csv(path)}


def detail_scores(path, horizon):
    return {(row['artifact'], int(row['frame'])): row for row in read_csv(path) if int(row['horizon']) == horizon}


def summarize_room(seed, arm, baseline, experiment, guard):
    deltas = compare_room(baseline, experiment)
    mean = average(deltas.values())
    worst = min(deltas, key=deltas.get)
    record = {'seed': seed, 'arm': arm, 'baseline_db': average(float(r['off_target_psnr_db']) for r in baseline.values()),
              'candidate_db': average(float(r['off_target_psnr_db']) for r in experiment.values()),
              'mean_delta_db': mean, 'worst_delta_db': deltas[worst], 'worst_frame': worst,
              'views_over_worst_loss': sum(d < -guard['worst_view_loss_db'] for d in deltas.values()),
              'passed': mean >= -guard['mean_loss_db'] and deltas[worst] >= -guard['worst_view_loss_db']}
    rows = [{'seed': seed, 'arm': arm, 'frame': f, 'baseline_db': float(baseline[f]['off_target_psnr_db']),
             'candidate_db': float(experiment[f]['off_target_psnr_db']), 'delta_db': delta,
             'mask_sha256': experiment[f]['mask_sha256']} for f, delta in deltas.items()]
    return record, rows


def qualify(out, setup, protocol):
    rows, room, room_pairs = [], [], []
    horizon = protocol['core_original']
    for seed in protocol['seeds']:
        old = SOURCE / f'seed{seed}/AA'
        dense = DENSE / f'seed{seed}/core'
        new = out / f'seed{seed}/core'
        old_rec, dense_rec, new_rec = (read(folder / 'receipt.json') for folder in (old, dense, new))
        for path, digest in ((old / 'detail.csv', old_rec['detail_sha256']), (old / 'room.csv', old_rec['room_sha256']),
                             (dense / 'room.csv', dense_rec['scores']['room']), (dense / 'detail.csv', dense_rec['scores']['detail'])):
            check(sha(path) == digest, f'Changed comparator scores at {path}')
        baseline = detail_scores(old / 'detail.csv', horizon)
        defaults = detail_scores(dense / 'detail.csv', horizon)
        detail, candidate = verify_scores(new, out, setup, new_rec, horizon)
        record, pairs = summarize_room(seed, 'reserved_core', room_scores(dense / 'room.csv'), candidate, protocol['room_guard'])
        record['stage4_original_db'] = average(float(r['off_target_psnr_db']) for r in room_scores(old / 'room.csv').values())
        room.append(record)
        room_pairs.extend(pairs)
        for row in detail:
            key = row['artifact'], int(row['frame'])
            record = {'seed': seed, 'artifact': key[0], 'frame': key[1]}
            for label, sample in (('old', baseline[key]), ('dense', defaults[key]), ('reserved', row)):
                check(sample['reference_crop_sha256'] == row['reference_crop_sha256'], f'Changed ref crop for {key}')
                record.update({f'{label}_{k}': float(sample[k]) for k in TITLE_METRICS})
                record[f'{label}_exact'] = int(sample['ocr_exact'])
            record.update({f'delta_{k}': record[f'reserved_{k}'] - record[f'old_{k}'] for k in TITLE_METRICS})
            rows.append(record)
    limits = protocol['qualification']
    panels = {}
    for name in setup['panels']:
        local = [row for row in rows if row['artifact'] == name]
        panel = {f'{label}_{k}': average(row[f'{label}_{k}'] for row in local)
                 for label in ('old', 'dense', 'reserved', 'delta') for k in TITLE_METRICS}
        panel['seed_mean_ssim_delta'] = {str(seed): average(row['delta_ssim'] for row in local if row['seed'] == seed)
                                        for seed in protocol['seeds']}
        panel['passed'] = (panel['delta_ssim'] >= -limits['panel_mean_ssim_loss']
                           and min(panel['seed_mean_ssim_delta'].values()) >= -limits['panel_seed_ssim_loss']
                           and panel['delta_cer'] <= limits['panel_mean_cer_increase']
                           and panel['delta_stroke_edge_error'] <= limits['panel_mean_stroke_edge_error_increase'])
        panels[name] = panel
    result = {'passed': all(r['passed'] for r in room) and all(p['passed'] for p in panels.values()),
              'room_pass_seeds': sum(r['passed'] for r in room),
              'room_baseline_db': average(r['baseline_db'] for r in room),
              'room_candidate_db': average(r['candidate_db'] for r in room),
              'room_mean_delta_db': average(r['mean_delta_db'] for r in room),
              'room_worst_delta_db': min(r['worst_delta_db'] for r in room), 'titles': panels}
    csv_rows(out / 'qualification_titles.csv', rows)
    csv_rows(out / 'qualification_room.csv', room)
    csv_rows(out / 'qualification_room_pairs.csv', room_pairs)
    write(out / 'qualification.json', result)
    return result


def verify_allocation(out, seed, protocol):
    root = out / f'seed{seed}'
    source = SOURCE / f'seed{seed}'
    roles = list(protocol['qualification_panels'])
    cap = protocol['gaussians_cap']
    donor_receipt = read(root / 'donor/receipt.json')
    warm_receipt = read(root / 'reserved/receipt.json')
    core_receipt = read(root / 'core/receipt.json')
    old = read(source / 'AA/receipt.json')
    dense = DENSE / f'seed{seed}/warm/state.pt'
    donor = root / 'donor/model.pt'
    warm = root / 'reserved/state.pt'
    core = root / 'core/state.pt'
    check(warm_receipt['source_hashes'] == {'donor': sha(donor), 'dense': sha(dense)}
          and donor_receipt['model_sha256'] == sha(donor)
          and warm_receipt['state_sha256'] == sha(warm)
          and warm_receipt['protocol_sha256'] == sha(out / 'protocol.json')
          and core_receipt['state_sha256'] == sha(core) and core_receipt['start_sha256'] == sha(warm)
          and donor_receipt['checkpoint_sha256'] == old['checkpoint_sha256'] == sha(source / 'before_event.pt')
          and read(dense.parent / 'receipt.json')['state_sha256'] == sha(dense), f'Invalid source or checkpoint for {seed}')
    file = root / 'reserved/allocation.npz'
    check(sha(file) == warm_receipt['allocation_sha256'], f'Changed slot ledger for {seed}')
    with np.load(file) as saved:
        ledger = dict(saved)
    inserts = np.concatenate([ledger[f'{name}_donor'] for name in roles])
    local = np.concatenate([ledger[f'{name}_dense_local'] for name in roles])
    outside = np.setdiff1d(np.arange(cap), local)
    rank = np.lexsort((outside, ledger['proxy'][outside], ledger['mass'][outside], ledger['peak'][outside]))
    evicted = ledger['low_rank_room_ids']
    slots = ledger['assigned_slots']
    check(np.array_equal(slots, np.r_[local, evicted]) and len(slots) == len(inserts) == len(np.unique(slots))
          and len(inserts) == len(np.unique(inserts)) and len(evicted) == len(inserts) - len(local)
          and np.array_equal(evicted, outside[rank[:len(evicted)]]) and len(slots) < cap
          and slots.min() >= 0 and slots.max() < cap and inserts.min() >= 0 and inserts.max() < cap,
          f'Invalid displacement or row assignment for {seed}')
    donor_values = torch.load(donor, map_location='cpu', weights_only=True)
    before, after, end = (torch.load(path, map_location='cpu', weights_only=False) for path in (dense, warm, core))
    kept = np.setdiff1d(np.arange(cap), slots)
    for name, value in before['params'].items():
        updated = after['params'][name]
        final = end['params'][name]
        check(value.shape[0] == cap and updated.shape == value.shape == final.shape and torch.isfinite(final).all().item()
              and torch.equal(updated[kept], value[kept]) and torch.equal(updated[slots], donor_values[name][inserts]),
              f'Changed retained weights or invalid transfer for {seed}/{name}')
        before_opt, after_opt = (state['optimizers'][name]['state'][0] for state in (before, after))
        check(torch.equal(before_opt['step'], after_opt['step']), f'Changed optimizer clock for {seed}/{name}')
        for moment in ('exp_avg', 'exp_avg_sq'):
            check(torch.equal(before_opt[moment][kept], after_opt[moment][kept])
                  and torch.count_nonzero(after_opt[moment][slots]).item() == 0, f'Invalid moments for {seed}/{name}/{moment}')
    original = source / 'sequence.npy'
    start = protocol['native_event_step'] + 1
    n_core, n_extra = protocol['core_original'], protocol['extra_updates']
    seq = np.load(original)[start:start + n_core + n_extra].tolist()
    check(len(seq) == n_core + n_extra and donor_receipt['sequence_sha256'] == sha(original)
          and read(root / 'original_schedule.json') == {'sequence_source_sha256': sha(original), 'core': seq[:n_core], 'extra': seq[n_core:]},
          f'Unmatched original schedule for {seed}')
    rows = verify_rows(root / 'core', core_receipt)
    donor_rows = verify_rows(root / 'donor', donor_receipt)
    for ledger_rows, step in ((rows, protocol['shared_warm_updates']), (donor_rows, start)):
        check(ledger_rows == [(i, 'core_original', f) for i, f in enumerate(seq[:n_core], step)], f'Incorrect core history for {seed}')
    donor_detail = root / 'donor/detail.csv'
    check(sha(donor_detail) == donor_receipt['detail_sha256'], f'Invalid donor scores for {seed}')
    replay = detail_scores(donor_detail, n_core)
    original_detail = detail_scores(source / 'AA/detail.csv', n_core)
    check(replay.keys() == original_detail.keys(), f'Original and donor crops do not match for {seed}')
    exact_crops = 0
    for key, observed in replay.items():
        target = original_detail[key]
        crop = f'{n_core:04}_{key[1]:06}.png'
        check(sha(root / 'donor' / crop) == observed['render_sha256'], f'Invalid replay crop for {seed}/{key}')
        old_gray = cv2.imread(str(source / 'AA' / crop), cv2.IMREAD_GRAYSCALE)
        new_gray = cv2.imread(str(root / 'donor' / crop), cv2.IMREAD_GRAYSCALE)
        check(old_gray is not None and new_gray is not None and old_gray.shape == new_gray.shape
              and np.abs(new_gray.astype(float) - old_gray).mean() <= 1.
              and math.isclose(float(observed['ssim']), float(target['ssim']), abs_tol=.02),
              f'Donor replay departed materially from original title crop {seed}/{key}')
        exact_crops += int(observed['render_sha256'] == target['render_sha256'])
    return rows, seq[n_core:], exact_crops


def score_comparisons(out, setup, protocol, schedules):
    detail_pairs, room_pairs, records, dense_pairs = [], [], [], []
    with np.load(DENSE / 'geometry/camera_split.npz') as cameras:
        times = cameras['timestamps_s']
    for seed, (rows, extra, _) in schedules.items():
        root = out / f'seed{seed}'
        outcomes = {arm: verify_branch(root / 'interleave' / arm, out, setup, protocol, seed, 'interleave', arm,
                                       root / 'reserved', root / 'core', rows, extra, times)
                    for arm in protocol['arms']}
        _, original_detail, original_room = outcomes['original']
        dense = DENSE / f'seed{seed}/interleave/original'
        dense_receipt = read(dense / 'receipt.json')
        check(sha(dense / 'room.csv') == dense_receipt['scores']['room'], f'Invalid prior room control for {seed}')
        dense_room = room_scores(dense / 'room.csv')
        matched = {(r['artifact'], r['frame']): r for r in original_detail}
        for arm, (receipt, detail, room) in outcomes.items():
            record, pairs = summarize_room(seed, arm, original_room, room, protocol['room_guard'])
            against_dense, deltas = summarize_room(seed, arm, dense_room, room, protocol['room_guard'])
            record.update({f'dense_{key}': against_dense[key] for key in ('baseline_db', 'mean_delta_db', 'worst_delta_db', 'worst_frame', 'passed')})
            record.update({'elapsed_seconds': receipt['wall_including_core_and_capture_seconds'],
                           'capture_seconds': receipt['capture']['archive_seconds'],
                           'peak_allocated_mib': receipt['peak_allocated_bytes'] / 2**20,
                           'peak_reserved_mib': receipt['peak_reserved_bytes'] / 2**20})
            for name in setup['panels']:
                panel = [r for r in detail if r['artifact'] == name]
                record[f'{name}_exact'] = sum(int(r['ocr_exact']) for r in panel)
                record[f'{name}_exact_delta'] = record[f'{name}_exact'] - sum(int(r['ocr_exact']) for r in original_detail if r['artifact'] == name)
                for key in TITLE_METRICS:
                    record[f'{name}_{key}'] = average(float(r[key]) for r in panel)
            records.append(record)
            room_pairs.extend(pairs)
            dense_pairs.extend(deltas)
            for row in detail:
                compare = matched[row['artifact'], row['frame']]
                detail_pairs.append({'seed': seed, 'arm': arm, **row, 'control_ocr': compare['ocr_raw'],
                                     **{f'delta_{k}': float(row[k]) - float(compare[k]) for k in ('ocr_exact', *TITLE_METRICS)}})
    summaries = []
    advances = protocol['advancement']
    for arm in protocol['arms']:
        group = [r for r in records if r['arm'] == arm]
        worst = min(group, key=lambda r: r['worst_delta_db'])
        summary = {'arm': arm, 'room_db': average(r['candidate_db'] for r in group),
                   'room_mean_delta_db': average(r['mean_delta_db'] for r in group),
                   'room_worst_delta_db': worst['worst_delta_db'], 'room_worst_seed': worst['seed'],
                   'room_worst_frame': worst['worst_frame'], 'room_pass_seeds': sum(r['passed'] for r in group),
                   'room_dense_mean_delta_db': average(r['dense_mean_delta_db'] for r in group),
                   'room_dense_worst_delta_db': min(r['dense_worst_delta_db'] for r in group),
                   'room_dense_pass_seeds': sum(r['dense_passed'] for r in group)}
        for name in setup['panels']:
            for key in TITLE_METRICS:
                summary[f'{name}_{key}'] = average(r[f'{name}_{key}'] for r in group)
            for key in ('exact', 'exact_delta'):
                summary[f'{name}_{key}'] = sum(r[f'{name}_{key}'] for r in group)
            summary[f'{name}_positive_exact_seeds'] = sum(r[f'{name}_exact_delta'] > 0 for r in group)
        summary['advancement_evidence'] = (arm in setup['panels'] and summary['room_pass_seeds'] == len(group)
                                           and summary[f'{arm}_exact_delta'] > 0
                                           and summary[f'{arm}_positive_exact_seeds'] >= advances['min_seeds_with_positive_target_exact_delta']
                                           and all(summary[f'{name}_exact_delta'] >= advances['min_other_title_total_exact_delta']
                                                   for name in setup['panels'] if name != arm))
        summaries.append(summary)
    csv_rows(out / 'summary.csv', summaries)
    csv_rows(out / 'per_seed.csv', records)
    csv_rows(out / 'title_pairs.csv', detail_pairs)
    csv_rows(out / 'room_pairs.csv', room_pairs)
    csv_rows(out / 'dense_endpoint_room_pairs.csv', dense_pairs)
    return summaries, len(records), len(detail_pairs), len(room_pairs)


def contacts(out, setup, seed, qualified):
    cv2.setNumThreads(2)
    root = out / f'seed{seed}'
    for name, panel in setup['panels'].items():
        sources = [('Captured reference', out / 'references', name),
                   ('Original Stage 4', SOURCE / f'seed{seed}/AA', '1000'),
                   ('Dense gallery fit', DENSE / f'seed{seed}/core', '1000'),
                   ('Reserved panel fit', root / 'core', '1000')]
        if qualified:
            sources.extend((label, root / f'interleave/{arm}', '1100')
                           for label, arm in (('Extra original RGB', 'original'), ('Extra target photos', name)))
        sheet = np.full((len(sources) * 104 + 25, 1420, 3), 26, np.uint8)
        for column, frame in enumerate(panel['roles']['score']):
            x = 150 + 635 * column
            cv2.putText(sheet, f'Frame {frame}', (x, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (235, 235, 235), 1, cv2.LINE_AA)
            for row, (label, folder, prefix) in enumerate(sources):
                tile = cv2.imread(str(folder / f'{prefix}_{frame:06}.png'))
                check(tile is not None, f'Missing contact image {label}/{frame}/{seed}')
                y = 26 + 104 * row
                sheet[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
                if column == 0:
                    cv2.putText(sheet, label, (8, y + 35), cv2.FONT_HERSHEY_SIMPLEX, .42, (235, 235, 235), 1, cv2.LINE_AA)
        check(cv2.imwrite(str(out / f'{name}_seed{seed}_comparison.jpg'), sheet), f'Failed to save {name} contact sheet')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    out = parser.parse_args().output
    protocol, done = (read(out / f'{name}.json') for name in ('protocol', 'complete'))
    setup = read(DENSE / 'preparation.json')
    check(done['protocol_sha256'] == sha(out / 'protocol.json') and done['qualification_sha256'] == sha(out / 'qualification.json')
          and protocol['source_protocol_sha256'] == sha(SOURCE / 'protocol.json')
          and protocol['dense_protocol_sha256'] == sha(DENSE / 'protocol.json')
          and protocol['preparation_sha256'] == sha(DENSE / 'preparation.json')
          and protocol['fit_freeze_sha256'] == sha(DENSE / 'fit_freeze.json')
          and protocol['scorer_sha256'] == sha(Path(__file__)), 'Changed protocol, source, or scoring code')
    schedules = {seed: verify_allocation(out, seed, protocol) for seed in protocol['seeds']}
    for seed in schedules:
        root = out / f'seed{seed}/reserved'
        verify_scores(root, out, setup, read(root / 'receipt.json'), 0)
    result = qualify(out, setup, protocol)
    check(done['qualification_sha256'] == sha(out / 'qualification.json') and result['passed'] == (done['status'] == 'complete'),
          'Refit qualification changed on independent audit')
    summaries, branches, titles, room = score_comparisons(out, setup, protocol, schedules) if result['passed'] else ([], 0, 0, 0)
    check(branches == done['branches'], 'Missing endpoints')
    for seed in protocol['seeds']:
        contacts(out, setup, seed, result['passed'])
    eligible = [row['arm'] for row in summaries if row['advancement_evidence']]
    write(out / 'verification.json', {'protocol_sha256': sha(out / 'protocol.json'), 'qualification_sha256': sha(out / 'qualification.json'),
                                     'qualification_passed': result['passed'], 'gaussians': protocol['gaussians_cap'],
                                     'verified_transfers': len(schedules), 'original_donor_exact_crop_hash_matches': sum(s[2] for s in schedules.values()),
                                     'branches': branches, 'title_pairs': titles, 'room_pairs': room,
                                     'repeatable_room_preserving_exact_read_arms': eligible,
                                     'stage5_hold': not eligible, 'status': done['status'],
                                     'summary_sha256': sha(out / 'summary.csv') if summaries else None})
    print(f'Verified {branches} continuations, {titles} title comparisons, and {room} room comparisons. Eligible arms: {eligible}')


if __name__ == '__main__':
    main()
