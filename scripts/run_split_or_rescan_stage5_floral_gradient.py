"""Test gradient supervision on the two registered targeted floral photos."""

from dataclasses import replace
from math import fsum, isfinite
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import torch

import run_split_or_rescan_stage5_floral as floral


OUT = floral.OUT / 'followup' / 'gradient_photo_v1'
OLD = floral.OUT / 'matrix'
CASES = {'CA': 'residual_targeted', 'AC': 'targeted'}
replay, runner = floral.replay, floral.joint
read, sha, freeze, require = floral.read, floral.sha, floral.freeze, floral.require


def photo_gradient_update(step, params, optimizers, original, photo, scene):
    optimizers['means'].param_groups[0]['lr'] = runner.RATES['means'] * .01 ** (step / (runner.SCHEDULE_END - 1))
    pose, k, rgb, _ = scene.sample(original)
    original_loss = runner.fit_loss(replay.render(params, pose, k, scene.size)[0], rgb)
    original_loss.backward()
    (pose, k, rgb, (bounds, outer, inner)), size = photo
    residual = replay.render(params, pose, k, size)[0][:, bounds[0], bounds[1], :] - rgb
    gray = residual.mean(dim=-1)[0]
    dx = (gray[:, 1:] - gray[:, :-1])[inner[:, 1:] & inner[:, :-1]].abs().mean()
    dy = (gray[1:, :] - gray[:-1, :])[inner[1:, :] & inner[:-1, :]].abs().mean()
    detail = .5 * residual[:, outer].abs().mean() + .25 * (dx + dy)
    detail.backward()
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return float(original_loss.detach()), float(detail.detach())


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    old_protocol = read(OLD / 'protocol.json')
    for filename, digest in old_protocol['source_sha256'].items():
        replay.matrix.check_file(Path(filename), digest)
    candidate = replace(floral.source(), out=floral.OUT / 'source_map_v2',
                        spec=floral.OUT / 'source_spec_crop_v2.json')
    scene = floral.shared.confirmation.ConfirmationScene(candidate, OUT)
    require(read(OUT / 'protocol.json') == old_protocol, 'Registration differs from floral matrix')
    archive_files = ['protocol.json', 'development_decision.json', 'score_release.json']
    for seed in replay.matrix.SEEDS:
        warm_root = OLD / f'seed{seed}'
        root = OUT / f'seed{seed}'
        for name in ('warm.pt', 'schedule.json', 'allocation.json'):
            runner.copy_verified(warm_root / name, root / name)
        warm_digest = read(warm_root / 'warm.json')['checkpoint_sha256']
        require(sha(root / 'warm.pt') == warm_digest, 'Warm checkpoint changed')
        for case in ('AA', *CASES):
            name = f'seed{seed}/{case}'
            receipt = read(OLD / name / 'receipt.json')
            require(receipt['start_sha256'] == warm_digest and receipt['schedule_sha256'] == sha(root / 'schedule.json'),
                    f'Unmatched archive comparator {name}')
            archive_files.extend(f'{name}/{f}' for f in ('receipt.json', 'context.csv', 'text.csv'))
    freeze(OUT / 'design.json', {
        'development_only': True, 'source_crop_audit_sha256': sha(floral.OUT / 'followup/crop_audit/ocr_and_alignment.json'),
        'runner_sha256': sha(Path(__file__)), 'branch_implementation_sha256': sha(runner.RECIPE),
        'archived_sha256': {f: sha(OLD / f) for f in archive_files},
        'change': 'Replace only the targeted photo loss with 0.5 masked RGB L1 plus 0.5 masked intensity finite-difference L1.',
        'gradient': 'Channel-mean RGB, signed forward differences, valid pairs within the original inner mask, equal x/y weighting.',
        'cases': CASES, 'selection': 'Test both single-fixture targeted placements separately, with no split.',
        'controls': 'Reused Native, all eight fixed-rule totals, and the original matched targeted replay on each fixture.',
        'budget': 'Same fitted cameras, checkpoints, schedules, two unique photos, 1100 steps, 1200 renders and backwards, 120064 Gaussians.',
        'guards': 'Original mean context >= -0.1 dB, worst paired view >= -0.5 dB, zero splits required, charged replay <= 180 s.',
        'confirmation_reserved': True,
    })
    return scene


def train(scene):
    scene.load_cuda()
    for seed in replay.matrix.SEEDS:
        for case in CASES:
            root = OUT / f'seed{seed}'
            with patch.object(runner, 'joint', photo_gradient_update), patch.object(runner, 'RECIPE', Path(__file__)):
                runner.branch(scene, seed, case)
            branch = root / case
            receipt = read(branch / 'receipt.json')
            old_receipt = read(OLD / f'seed{seed}' / case / 'receipt.json')
            matched = ('photo_frames', 'start_sha256', 'schedule_sha256', 'split', 'gaussians', 'optimizer_steps',
                       'forward_renders', 'backward_passes', 'supplemental_unique_images')
            require(all(receipt[key] == old_receipt[key] for key in matched), f'Budget mismatch {seed}/{case}')
            require(receipt['recipe_sha256'] == sha(Path(__file__)), f'Recipe mismatch {seed}/{case}')
            schedule = read(root / 'schedule.json')
            events = replay.read_csv(branch / 'updates.csv')
            replay.matrix.verify_timeline(events, schedule, receipt['photo_frames'], replay.WARM_UPDATES)
            require([int(r['original_frame']) for r in events if r['role'] == 'extra_targeted'] == schedule['extra'],
                    f'Original extras mismatch {seed}/{case}')
    freeze(OUT / 'score_release.json', {f'{seed}/{case}': sha(OUT / f'seed{seed}' / case / 'model.pt')
                                      for seed in replay.matrix.SEEDS for case in CASES})


def score(scene):
    archived = read(OLD / 'development_decision.json')
    output = {}
    for case, comparator in CASES.items():
        rows = []
        for seed in replay.matrix.SEEDS:
            branch = OUT / f'seed{seed}' / case
            replay.score_endpoint(scene, branch)
            receipt = read(branch / 'receipt.json')
            fixed = archived['fixed_rules'][comparator]
            control = next(row for row in fixed['seeds'] if row['seed'] == seed)
            native_views = {r['frame']: float(r['off_target_psnr_db'])
                            for r in replay.read_csv(OLD / f'seed{seed}' / 'AA/context.csv')}
            contexts = replay.read_csv(branch / 'context.csv')
            require(len(contexts) == len(native_views) == 25 and {r['frame'] for r in contexts} == native_views.keys(),
                    f'Unpaired context rows {seed}/{case}')
            deltas = [float(r['off_target_psnr_db']) - native_views[r['frame']] for r in contexts]
            mean, worst = fsum(deltas) / 25, min(deltas)
            elapsed = receipt['replay_seconds'] + (control['compute_seconds'] - control['replay_seconds'])
            text = replay.read_csv(branch / 'text.csv')
            baseline = replay.read_csv(OLD / f'seed{seed}' / case / 'text.csv')
            expected = {(word, str(frame)) for word in scene.words for frame in scene.roles[word]['score']}
            for group in (text, baseline):
                require(len(group) == 4 and {(r['target'], r['frame']) for r in group} == expected and
                        all(int(r['exact']) == (r['target'] == r['ocr']) for r in group), f'Invalid text rows {seed}/{case}')
            rows.append({'seed': seed, 'mean_db': mean, 'worst_db': worst, 'charged_seconds': elapsed,
                         'context_ok': isfinite(mean) and isfinite(worst) and mean >= -.1 and worst >= -.5,
                         'split_ok': receipt['split'] is None, 'time_ok': isfinite(elapsed) and 0 <= elapsed <= 180,
                         'exact': sum(int(r['exact']) for r in text), 'reads': text, 'matched_control_reads': baseline})
        exact = sum(row['exact'] for row in rows)
        passed = all(row['context_ok'] and row['split_ok'] and row['time_ok'] for row in rows)
        output[case] = {'target': receipt['target'], 'exact': exact,
                        'all_selected_guards': passed, 'lead_vs_native': exact - archived['native'],
                        'lead_vs_strongest_fixed': exact - archived['strongest_fixed'],
                        'matched_fixed_rule': comparator, 'matched_raw_exact': fixed['raw_exact'], 'seeds': rows}
        print(case, exact, '/12 exact, guards:', passed, flush=True)
    freeze(OUT / 'decision.json', {'development_only': True, 'step3_open': True, 'formal_stage5_complete': False,
                                  'design_sha256': sha(OUT / 'design.json'), 'native': archived['native'],
                                  'strongest_fixed': archived['strongest_fixed'], 'placements': output})


if __name__ == '__main__':
    cv2.setNumThreads(2)
    scene = prepare()
    train(scene)
    score(scene)
