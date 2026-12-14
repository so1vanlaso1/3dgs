"""Independently reconcile the two-image Stage 5 endpoint receipts and paired scores."""

from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(scene):
    protocol = read(scene / 'protocol.json')
    release = read(scene / 'score_release.json')
    decision = read(scene / 'decision.json')
    check(digest(scene / 'protocol.json') == release['protocol_sha256'], 'Protocol changed after scoring')
    for filename, sha in decision['scores_sha256'].items():
        check(digest(scene / filename) == sha, f'Changed score artifact {filename}')
    check(len(release['model_sha256']) == decision['endpoints'] == 27, 'Expected 27 endpoints')
    words = tuple(protocol['roles'])
    by_arm = {(word, arm): [] for word in words for arm in 'ABCDE'}
    times, allocated, reserved = [], [], []
    warm_times, warm_allocated, warm_reserved = [], [], []
    passes, split_total, split_failures = 0, 0, 0
    for seed in protocol['seeds']:
        root = scene / f'seed{seed}'
        warm = read(root / 'warm.json')
        warm_times.append(warm['seconds'])
        warm_allocated.append(warm['peak_allocated_bytes'])
        warm_reserved.append(warm['peak_reserved_bytes'])
        check(digest(root / 'warm.pt') == warm['checkpoint_sha256'], 'Changed warm state')
        schedule = read(root / 'schedule.json')
        check(set(schedule['warm'] + schedule['core'] + schedule['extra']) <= set(protocol['fit']),
              'Schedule uses a withheld frame')
        check(len(schedule['warm']) == 1601 and len(schedule['core']) == 1000 and len(schedule['extra']) == 100,
              'Changed update budget')
        native = {r['frame']: float(r['off_target_psnr_db']) for r in table(root / 'AA/context.csv')}
        for case in protocol['cases']:
            branch = root / case
            receipt = read(branch / 'receipt.json')
            for filename, sha in receipt['sha256'].items():
                check(digest(branch / filename) == sha, f'Changed file {branch / filename}')
            check(receipt['sha256']['model.pt'] == release['model_sha256'][f'{seed}/{case}'], 'Changed sealed endpoint')
            check(receipt['start_sha256'] == warm['checkpoint_sha256'] and receipt['gaussians'] == 120064,
                  'Initial checkpoint or cap mismatch')
            events = table(branch / 'updates.csv')
            core = [int(row['frame']) for row in events if row['role'] == 'core_original']
            check(core == schedule['core'], 'Original training sequence changed')
            check([int(r['step']) for r in events] == list(range(1601, 2701)), 'Update slots changed')
            extra = [r for r in events if r['role'] != 'core_original']
            check(len(extra) == 100 and all(int(r['step']) == 1611 + 11 * i for i, r in enumerate(extra)),
                  'Extras interleaved at different slots')
            check(receipt['recipe_sha256'] == digest(Path('scripts/run_split_or_rescan_stage5_recovery_step2_half.py')), 'Recipe mismatch')
            check(receipt['optimizer_steps'] == 1100 and receipt['forward_renders'] == 1100 + (100 if receipt['action'] in 'CDE' else 0) and receipt['backward_passes'] == receipt['forward_renders'], 'Compute counts mismatch')
            action = receipt['action']
            word = receipt['target']
            if action in 'CDE':
                role = 'wide' if action == 'E' else 'targeted'
                frames = protocol['roles'][word][role]
                check([int(r['original_frame']) for r in extra] == schedule['extra'], 'Joint original sequence changed')
                check(all(r['original_loss'] and r['photo_loss'] for r in extra), 'Missing joint losses')
                check(receipt['photo_frames'] == frames and Counter(int(r['frame']) for r in extra) ==
                      Counter({f: 50 for f in frames}), 'Wrong two-image budget or exposure')
            else:
                check(not receipt['photo_frames'] and [int(r['frame']) for r in extra] == schedule['extra'],
                      'Wrong native extra slots')
            split = receipt['split']
            if split:
                check(split['realized_splits'] in (0, 16) and split['failed'] == (split['realized_splits'] == 0),
                      'Invalid split receipt')
                split_total += split['realized_splits']
                split_failures += int(split['failed'])
            context = {r['frame']: float(r['off_target_psnr_db']) for r in table(branch / 'context.csv')}
            check(context.keys() == native.keys() == {str(f) for f in protocol['context']}, 'Unpaired context frames')
            delta = [context[f] - native[f] for f in native]
            guard = mean(delta) >= -.1 and min(delta) >= -.5
            passes += int(guard)
            times.append(receipt['replay_seconds'])
            allocated.append(receipt['peak_allocated_bytes'])
            reserved.append(receipt['peak_reserved_bytes'])
            text = table(branch / 'text.csv')
            for index, target in enumerate(words):
                rows = [r for r in text if r['target'] == target]
                check({int(r['frame']) for r in rows} == set(protocol['roles'][target]['score']) and len(rows) == 2,
                      'Unpaired OCR score frames')
                is_own_arm = case[1 - index] == 'A'
                if is_own_arm:
                    by_arm[target, case[index]].append({'exact': sum(int(r['exact']) for r in rows),
                                                       'cer': mean(float(r['cer']) for r in rows),
                                                       'guard': guard, 'mean_delta': mean(delta),
                                                       'worst_delta': min(delta)})
    check(passes == decision['branches_passing_context_guard'], 'Context guard count mismatch')
    check(split_failures == decision['branches_with_failed_split'], 'Split failure count mismatch')
    results = {}
    for (target, arm), rows in by_arm.items():
        check(len(rows) == 3, 'Missing target/arm/seed')
        results.setdefault(target, {})[arm] = {
            'exact': sum(r['exact'] for r in rows), 'reads': 6, 'mean_cer': mean(r['cer'] for r in rows),
            'context_guards_passed': sum(r['guard'] for r in rows),
            'min_mean_context_delta_db': min(r['mean_delta'] for r in rows),
            'worst_context_delta_db': min(r['worst_delta'] for r in rows),
        }
    return {'audited_endpoints': 27, 'context_guards_passed': passes, 'realized_splits': split_total,
            'failed_split_branches': split_failures, 'per_target': results,
            'warm_median_seconds': median(warm_times), 'warm_max_peak_allocated_bytes': max(warm_allocated),
            'warm_max_peak_reserved_bytes': max(warm_reserved), 'replay_median_seconds': median(times),
            'replay_max_seconds': max(times), 'replay_max_peak_allocated_bytes': max(allocated),
            'replay_max_peak_reserved_bytes': max(reserved), 'decision_sha256': digest(scene / 'decision.json')}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    decisions = {name: audit(args.root / name) for name in ('beverage_aisle', 'dinosaur_display')}
    output = args.root / 'matrix_audit.json'
    output.write_text(json.dumps(decisions, indent=2) + '\n', encoding='utf-8')
    print(output)
