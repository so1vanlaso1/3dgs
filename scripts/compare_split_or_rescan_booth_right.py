"""Train and verify the booth comparison with a new right-side photo package."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import run_split_or_rescan_booth_text_freeze as tight
import score_split_or_rescan_booth_text_freeze as replay
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_booth_joint import compare_detail, compare_room, require, verify_arm
from screen_split_or_rescan_booth_right import OUTPUT as SCREEN

BOOTH, PRIOR = tight.BOOTH, tight.OUTPUT
OUTPUT = SCREEN.with_name('stage4_booth_right_photo_comparison_20261201')


def check_record(directory):
    result = read(directory / 'verification.json')
    require(result['status'] == 'verified' and
            all(sha(directory / name) == digest for name, digest in result['sha256'].items()),
            f'Changed verification inputs at {directory}')
    return result


def prepare():
    selection_path = SCREEN / 'selection.json'
    selected = read(selection_path)
    frozen_path, prior_path = BOOTH / 'input_freeze.json', PRIOR / 'protocol.json'
    base, prior = read(frozen_path), read(prior_path)
    old = read(BOOTH / 'protocol.json')
    check_record(PRIOR)
    check_record(BOOTH)
    require(sha(frozen_path) == prior['input_sha256'] and sha(Path(tight.__file__)) == prior['code_sha256'],
            'Changed Gaussian fit or photo training code')
    require(all(sha(Path(path)) == digest for path, digest in selected['input_sha256'].items()) and
            all(sha(SCREEN / name) == digest for name, digest in selected['csv_sha256'].items()),
            'Changed right-side screen provenance')
    require(selected['left_pair'] == base['panels']['left']['roles']['targeted'] and
            selected['window_inclusive'] == base['targeted_window'] and selected['archive_seconds'] == prior['archive_seconds'],
            'Changed capture window, budget or left package')
    ids = selected['selected_right_pair']
    require(len(ids) == len(set(ids)) == prior['max_photos'] and
            set(ids) <= set(selected['qualified_ranked_right_frames']) and set(map(str, ids)) == set(selected['right_cameras']),
            'Screen did not qualify a full replacement package')
    require(all(sha(path) == prior['sources'][str(seed)][key] for seed in prior['seeds']
                for key, path in tight.source_paths(seed).items()), 'Changed matched checkpoint, control or replay')
    protocol = dict(prior)
    mask_reference = dict(old)
    base['panels']['right']['roles']['targeted'] = ids
    base['panels']['right']['cameras']['targeted'] = selected['right_cameras']
    booth = tight.BoothText(BOOTH, base)
    mask_reference['photo_pixels'] = {f'{side}/{frame}': size for (side, frame), size in booth.photo_pixels.items()}
    photos, masks = tight.text_photos(booth, mask_reference)
    for name, record in masks.items():
        if name.startswith('left/'):
            require({k: v for k, v in record.items() if k != 'path'} ==
                    {k: v for k, v in prior['masks'][name].items() if k != 'path'}, 'Changed left loss mask')
        else:
            require(set(record['visible_text_regions']) == set(tight.KEYS), 'Missing screened right text mask')
    protocol.update(masks=masks, right_screen_sha256=sha(selection_path), prior_tight_protocol_sha256=sha(prior_path),
                    right_package=ids, left_package=selected['left_pair'], comparison_code_sha256=sha(Path(__file__)))
    freeze(OUTPUT / 'protocol.json', protocol)
    return base, prior, old, booth, photos, protocol


def verify(base, prior, old, booth, protocol):
    baseline = read(BOOTH / 'input_freeze.json')
    tracked = ('original', 'left_existing', 'right_previous', 'right_screened')
    per_seed, rooms, texts, updates, receipts = [], [], [], [], {}
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        for seed in protocol['seeds']:
            paths = tight.source_paths(seed)
            schedule = read(paths['schedule'])
            require(set(schedule['core'] + schedule['extra']) <= set(base['fit']) and
                    set(schedule['core'] + schedule['extra']).isdisjoint(base['room']), f'Leaked scoring frame at {seed}')
            control_dir = paths['original'].parent
            verify_arm(BOOTH, seed, 'original', old['arms']['original'], old, baseline, schedule)
            replay.verify_update_schedule(control_dir, schedule, [], protocol)
            horizon = protocol['core_updates'] + protocol['extra_updates']

            def scores(folder):
                return replay.verify_model_scores(folder, Path(scratch), booth, protocol['gaussians'], horizon)

            control_detail, control_room = scores(control_dir)
            texts.extend(compare_detail(seed, tracked[0], control_detail, control_detail))
            for arm, side, root in ((tracked[1], 'left', PRIOR), (tracked[2], 'right', PRIOR),
                                    (tracked[3], 'right', OUTPUT)):
                folder = root / f'seed{seed}' / side
                configuration, inputs = (protocol, base) if root == OUTPUT else (prior, baseline)
                replay.OUTPUT = root
                receipt, proof = replay.verify_new_receipt(folder, seed, side, schedule, inputs, configuration)
                require(Counter(int(r['frame']) for r in proof) ==
                        Counter({frame: protocol['extra_updates'] // protocol['max_photos']
                                 for frame in receipt['photo_ids']}), f'Unbalanced photo replay at {folder}')
                receipts[str(folder / 'receipt.json')] = sha(folder / 'receipt.json')
                detail, room = scores(folder)
                rows, stats = compare_room(seed, arm, control_room, room, protocol['room_guard'])
                text = compare_detail(seed, arm, control_detail, detail)
                texts.extend(text)
                rooms.extend(rows)
                updates.extend({'seed': seed, 'arm': arm, **row} for row in proof)
                wall = receipt['wall_seconds'] + protocol['archive_seconds']
                per_seed.append({'seed': seed, 'arm': arm, **stats, 'wall_with_archive_s': wall,
                                 'wall_pass': wall <= protocol['action_wall_cap_s'],
                                 **{f'{s}_{k}_{m}': sum(r[m] for r in text if r['side'] == s and r['text'] == k)
                                    for s in tight.SIDES for k in tight.KEYS for m in ('exact', 'exact_gain')}})
            print(f'Verified seed {seed}: original, unchanged left, previous right and screened right', flush=True)
    gates = {}
    for arm, side in ((tracked[1], 'left'), (tracked[3], 'right')):
        rows = [r for r in per_seed if r['arm'] == arm]
        repeated = [r['seed'] for r in rows if r[f'{side}_line_exact_gain'] > 0 and r['room_pass'] and r['wall_pass']]
        passes = [r['seed'] for r in rows if r['room_pass']]
        gates[arm] = {'room_pass_seeds': passes, 'exact_body_gain_within_limits_seeds': repeated,
                      'qualifies': len(passes) == len(rows) and all(r['wall_pass'] for r in rows) and
                      len(repeated) >= protocol['repeated_exact_gain_seeds'] and
                      all(sum(r[f'{s}_line_exact_gain'] for r in rows) >= 0 for s in tight.SIDES)}
    refit = read(BOOTH / 'decision.json')['refit_qualified']
    write(OUTPUT / 'decision.json', {'gates': gates, 'refit_qualified': refit,
                                    'advance_stage5': refit and any(g['qualifies'] for g in gates.values())})
    for name, rows in (('per_seed.csv', per_seed), ('room_pairs.csv', rooms), ('text_pairs.csv', texts),
                       ('all_freeze_checks.csv', updates)):
        csv_rows(OUTPUT / name, rows)
    write(OUTPUT / 'verification.json', {'status': 'verified', 'right_package': protocol['right_package'],
                                         'rerendered_endpoints': len(tracked) * len(protocol['seeds']),
                                         'new_photo_updates': sum(r['arm'] == tracked[3] for r in updates),
                                         'paired_room_views': len(rooms), 'paired_detail_crops': len(texts),
                                         'photo_receipts_sha256': receipts,
                                         'sha256': {p.name: sha(p) for p in [*OUTPUT.glob('*.csv'),
                                                    OUTPUT / 'protocol.json', OUTPUT / 'decision.json']}})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    OUTPUT.mkdir(exist_ok=True)
    # Reuse the frozen tight-mask trainer with an isolated destination.
    tight.OUTPUT = OUTPUT
    base, prior, old, booth, photos, protocol = prepare()
    if not args.verify_only:
        for seed in protocol['seeds']:
            tight.run(seed, 'right', booth, photos, protocol)
    verify(base, prior, old, booth, protocol)


if __name__ == '__main__':
    main()
