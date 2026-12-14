"""Independently audit camera schedules, budgets, matching and scores for DL3DV Bookstores replay."""

from argparse import ArgumentParser
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

from run_split_or_rescan_stage5 import read, rows, sha, write


ROOT = Path('results/split_or_rescan')
SEEDS = (43, 71, 101)
CASES = ('AA', 'BA', 'CA', 'DA', 'EA', 'AB', 'AC', 'AD', 'AE')
DATA_DIR = Path('data/stage5_public_20261202/dl3dv_closeup/387eeb925ba47af5db9ce6102aaf6b07e6d3573b7e7568dda4cef22d5ab1342f')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(out, screen_dir=None):
    screen_dir = screen_dir or ROOT / 'stage5_dl3dv_bookstore_screen_20261202'
    protocol = read(out / 'protocol.json')
    fit = set(protocol['fit'])
    roles = protocol['roles']
    package = {frame for panel in roles.values() for frames in panel.values() for frame in frames}
    require(not fit & (package | set(protocol['room'])), 'Fit frames overlap photo or score roles')

    vts_path = DATA_DIR / 'video_timestamps.json'
    require(sha(vts_path) == protocol['video_timestamps_sha256'], 'Changed video timestamps')
    require(sha(DATA_DIR / 'nerfstudio/transforms.json') == protocol['transforms_sha256'], 'Changed transforms')
    vts = read(vts_path)
    require(vts['strictly_increasing_match'] and
            sha(DATA_DIR / f"raw_video/3K/{vts['scene']}/video.mp4") == vts['video_sha256'],
            'Changed DL3DV video')
    frame_times = {int(r['frame']): float(r['timestamp_pos_s']) for r in vts['frames']}
    image_for = lambda frame: DATA_DIR / 'nerfstudio/images_4' / f'frame_{int(frame):05}.png'

    runner = Path('scripts/run_split_or_rescan_stage5_dl3dv.py')
    screen = screen_dir / 'screen.json'
    require(sha(runner) == protocol['runner_sha256'] and sha(screen) == protocol['screen_sha256'],
            'Changed Bookstores runner or qualified screen')

    verification = read(out / 'verification.json')
    per_seed = {(int(r['seed']), r['case']): r for r in rows(out / 'per_seed.csv')}
    require(len(per_seed) == verification['branches'] == 27, 'Incorrect branch count')
    for name, digest in verification['sha256'].items():
        require(sha(out / name) == digest, f'{name} changed')

    warm = protocol['warm']
    room_count = len(protocol['room'])
    crops = 4
    branch_checks = []
    for seed in SEEDS:
        root = out / f'seed{seed}'
        schedule = read(root / 'schedule.json')
        baseline = {r['frame']: r for r in rows(root / 'AA/room.csv')}
        held = set(map(int, baseline))
        detail_ids = lambda data: {(r['side'], r.get('text', 'line'), r['frame']): r['reference_sha256'] for r in data}
        ref_details = detail_ids(rows(root / 'AA/detail.csv'))
        withheld = held | {int(key[-1]) for key in ref_details}
        require(len(held) == room_count and len(ref_details) == crops, f'{root}: incorrect holdout size')
        baseline_start = read(root / 'AA/receipt.json')['start_sha256']
        require(sha(root / 'state.pt') == read(root / 'warm.json')['checkpoint_sha256'] == baseline_start,
                f'{root}: warm checkpoint mismatch')
        require(set(schedule['core'] + schedule['extra']) <= fit and held == set(protocol['room']),
                f'{root}: changed fit or score frame set')
        require(all(int(row['frame']) in fit for row in rows(root / 'warm.csv')),
                f'{root}: warm checkpoint uses a non-fit frame')
        for feature in read(root / 'features.json'):
            require(feature['checkpoint_sha256'] == baseline_start and
                    set(map(int, feature['initial_rgb_sha256'])) <= fit, f'{root}: feature input mismatch')
            for frame, digest in feature['initial_rgb_sha256'].items():
                require(sha(image_for(frame)) == digest, f'{root}: changed feature RGB {frame}')

        for case in CASES:
            folder = root / case
            receipt = read(folder / 'receipt.json')
            summary = per_seed[seed, case]
            require(receipt['start_sha256'] == baseline_start, f'{folder}: unmatched starting state')
            capture = receipt.get('capture', receipt)
            frames = receipt.get('frames', [])
            has_photo = any(c in 'CDE' for c in case)
            require(has_photo == bool(frames) and len(frames) == len(set(frames)) == (2 if has_photo else 0),
                    f'{folder}: incorrect capture dose')
            if has_photo:
                require(0 < capture['archive_seconds'] <= 4.0, f'{folder}: capture window exceeds budget')
                position = 0 if case[1] == 'A' else 1
                action = case[position]
                panel = protocol['panels'][position]
                selected = roles[panel]['wide' if action == 'E' else 'targeted']
                times = [frame_times[index] for index in selected]
                require(frames == selected and isclose(capture['archive_seconds'], max(times) - min(times)),
                        f'{folder}: archived photo dose or time mismatch')
            require(receipt['gaussians'] == 120064, f'{folder}: changed Gaussian count')
            splits = receipt.get('split', {})
            ids = splits.get('parents', splits.get('parent_ids', []))
            donors = splits.get('donors', splits.get('donor_ids', []))
            if any(c in 'BD' for c in case):
                require(len(ids) == len(donors) == 16 and len(set(ids) | set(donors)) == 32,
                        f'{folder}: incorrect split dose or eviction')
            else:
                require(not ids, f'{folder}: unexpected split')
            pool = receipt['photo_slab_rows']
            split_rows = set(ids) | set(donors)
            suppressed = set(receipt['suppressed_rows'])
            require(len(pool) == len(set(pool)) and bool(pool) == has_photo and
                    not set(pool) & (split_rows | suppressed) and not split_rows & suppressed,
                    f'{folder}: overlapping slab and split or suppression allocation')
            updates = rows(folder / 'updates.csv')
            require(len(updates) == 1100 and [int(r['step']) for r in updates] == list(range(warm, warm + 1100)),
                    f'{folder}: changed replay length or step numbers')
            original = [int(r['frame']) for r in updates if r['role'] == 'core_original']
            require(original == schedule['core'] and len(original) == 1000, f'{folder}: changed original schedule')
            require(not set(schedule['core'] + schedule['extra']) & withheld, f'{folder}: original fit uses holdout')
            extras = updates[10::11]
            require(len(extras) == 100 and all(r['role'] == ('extra_targeted' if has_photo else 'extra_original')
                                             for r in extras), f'{folder}: extra-slot mismatch')
            extra_camera = [int(r['frame']) for r in extras]
            require(extra_camera == (frames * 50 if has_photo else schedule['extra']), f'{folder}: extra camera mismatch')
            if has_photo:
                require(Counter(extra_camera) == dict.fromkeys(frames, 50), f'{folder}: altered exposure allocation')
            observed = {r['frame']: r for r in rows(folder / 'room.csv')}
            require(set(observed) == set(baseline) and detail_ids(rows(folder / 'detail.csv')) == ref_details,
                    f'{folder}: score reference mismatch')
            require(all(r['valid_pixels'] == baseline[f]['valid_pixels'] for f, r in observed.items()),
                    f'{folder}: score masks have different pixel counts')
            for panel in protocol['panels']:
                matches = [r for r in rows(folder / 'detail.csv') if r['side'] == panel]
                require({int(r['frame']) for r in matches} == set(roles[panel]['score']) and
                        sum(int(r['ocr_exact']) for r in matches) == int(summary[f'{panel}_exact']),
                        f'{folder}: exact read count or score frame mismatch')
            charge = receipt['replay_seconds'] + capture['archive_seconds']
            require(isclose(charge, float(summary['seconds'])) and
                    (charge <= 180) == (summary['time_pass'] == 'True'), f'{folder}: changed runtime gate')
            deltas = [float(r['off_target_psnr_db']) - float(baseline[f]['off_target_psnr_db']) for f, r in observed.items()]
            avg, worst = mean(deltas), min(deltas)
            require(isclose(avg, float(summary['room_mean_delta_db']), abs_tol=1e-10)
                    and isclose(worst, float(summary['room_worst_delta_db']), abs_tol=1e-10)
                    and (avg >= -0.1 and worst >= -0.5) == (summary['room_pass'] == 'True'),
                    f'{folder}: room gate differs from per-camera scores')
            for name, digest in receipt['sha256'].items():
                require(sha(folder / name) == digest, f'{folder}: changed output {name}')
            branch_checks.append({
                'seed': seed, 'case': case, 'room_pass': avg >= -0.1 and worst >= -0.5,
                'action_time_pass': receipt['charged_seconds'] <= 180,
                'photo_frames': frames, 'split_count': len(ids),
            })
    return {
        'receipt_sha256': sha(out / 'verification.json'),
        'hashed_files': len(verification['sha256']),
        'branches': len(branch_checks),
        'text_crops': crops,
        'room_views': room_count,
        'checks': branch_checks,
    }


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dl3dv', type=Path, default=ROOT / 'stage5_dl3dv_bookstore_replay_20261202')
    args = parser.parse_args()
    result = {'bookstore': audit(args.dl3dv)}
    write(args.dl3dv / 'matrix_audit.json', result)
    print(f'Verified {sum(r["branches"] for r in result.values())} branches')
