"""Test a two-scale supplemental photo loss on released clothing and bedding."""

from math import fsum
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

import probe_split_or_rescan_stage5_clothing_edge_placement as checks
from run_split_or_rescan_stage5_photo_pair import train


panel, trial, replay, joint = checks.panel, checks.trial, checks.replay, checks.joint
read, sha, require, freeze = checks.read, checks.sha, checks.require, checks.freeze
OUT = panel.ROOT / 'two_scale_development'
CASE = 'DA'
RANKS = (19, 30)


def area_weights(length, reduced, reference):
    """Return exact pixel overlap weights for area resampling."""
    bounds = torch.linspace(0, length, reduced + 1, device=reference.device, dtype=reference.dtype)
    pixels = torch.arange(length, device=reference.device, dtype=reference.dtype)
    left = torch.maximum(bounds[:-1, None], pixels)
    right = torch.minimum(bounds[1:, None], pixels + 1)
    return (right - left).clamp_min(0) / (length / reduced)


class ReducedPhoto:
    def __init__(self, rgb, outer, size):
        width, height = size
        self.x = area_weights(rgb.shape[2], width, rgb).T
        self.y = area_weights(rgb.shape[1], height, rgb)
        self.mask = outer.to(rgb.dtype)
        self.weight = self.y @ self.mask @ self.x
        self.normalizer = self.weight.sum() * rgb.shape[-1]
        self.target = self.masked_area(rgb)

    def masked_area(self, rgb):
        return self.y @ (rgb[0].permute(2, 0, 1) * self.mask) @ self.x

    def loss(self, pred):
        # Unnormalized masked means include the coverage weight in the L1 difference.
        return (self.masked_area(pred) - self.target).abs().sum() / self.normalizer


def two_scale_joint(step, params, optimizers, original, photo, scene):
    optimizers['means'].param_groups[0]['lr'] = joint.RATES['means'] * .01 ** (
        step / (joint.SCHEDULE_END - 1))
    pose, camera, rgb, _ = scene.sample(original)
    original_loss = joint.fit_loss(replay.render(params, pose, camera, scene.size)[0], rgb)
    original_loss.backward()
    (pose, camera, rgb, window), size, reduced = photo
    bounds, outer, inner = window
    pred = replay.render(params, pose, camera, size)[0][:, bounds[0], bounds[1], :]
    native = .8 * (pred - rgb).abs()[:, outer].mean() + .2 * (
        1 - replay.ssim_map(pred, rgb, True)[:, :, inner].mean())
    detail = .5 * native + .5 * reduced.loss(pred)
    detail.backward()
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return float(original_loss.detach()), float(detail.detach())


def setup(rank, source_registration):
    source, matrix, _ = panel.room(rank, source_registration)
    control = matrix.parent / 'plane_DA'
    directory = OUT / matrix.parent.name
    directory.mkdir(parents=True, exist_ok=True)
    scene = trial.shared.confirmation.ConfirmationScene(source, directory)
    protocol_path = matrix / 'protocol.json'
    require(read(scene.out / 'protocol.json') == read(protocol_path), 'Source protocol changed')
    word = scene.words[0]
    started = perf_counter()
    fit = scene.fit_views(word)
    fit_widths = {str(f): scene.records[word][f]['width_px'] for f in fit}
    width = float(np.quantile(list(fit_widths.values()), .75))
    sizes = {}
    for frame in scene.roles[word]['targeted']:
        record = scene.records[word][frame]
        x, y, w, h = cv2.boundingRect(np.float32(record['quad']))
        viewport = (min(scene.size[0], x + w + 18) - max(0, x - 18),
                    min(scene.size[1], y + h + 18) - max(0, y - 18))
        factor = min(width / record['width_px'], 1.)
        size = [max(1, round(n * factor)) for n in viewport]
        require(all(a < b for a, b in zip(size, viewport, strict=True)), 'Expected two distinct scales')
        sizes[str(frame)] = {'source_width_px': record['width_px'], 'native_size': list(viewport),
                             'reduced_size': size, 'realized_width_px': record['width_px'] * size[0] / viewport[0]}
    selection_time = perf_counter() - started
    selection_path = scene.out / 'width_selection.json'
    freeze(selection_path, {'word': word, 'fit_widths_px': fit_widths, 'fit_percentile': 75,
                            'chosen_width_px': width, 'photos': sizes, 'protocol_sha256': sha(protocol_path)})
    timing_path = scene.out / 'width_timing.json'
    if not timing_path.exists():
        freeze(timing_path, {'seconds': selection_time, 'selection_sha256': sha(selection_path)})
    replay.matrix.check_file(selection_path, read(timing_path)['selection_sha256'])
    return scene, matrix, control


def fit_endpoints(scene, matrix, control):
    scene.load_cuda()
    sizes = read(scene.out / 'width_selection.json')['photos']
    original_photo = scene.photo
    original_branch = joint.branch

    def photo_with_scale(word, frame):
        sample, size = original_photo(word, frame)
        bounds, outer, _ = sample[3]
        entry = sizes[str(frame)]
        require(list(size) == entry['native_size'], 'Unexpected replay viewport')
        reduced = ReducedPhoto(sample[2], outer, entry['reduced_size'])
        require(sample[2][:, bounds[0], bounds[1], :].shape == sample[2].shape, 'Unexpected photo bounds')
        return sample, size, reduced

    def branch_with_recipe(*args):
        with patch.object(joint, 'RECIPE', Path(__file__)):
            return original_branch(*args)

    released = read(control / 'score_release.json')
    with (patch.object(joint, 'joint', two_scale_joint), patch.object(scene, 'photo', photo_with_scale),
          patch.object(joint, 'branch', branch_with_recipe)):
        branches = {seed: train(scene, seed, CASE, matrix, control, released) for seed in replay.matrix.SEEDS}
    for seed, branch in branches.items():
        archived = control / f'seed{seed}' / CASE
        require(sha(branch / 'installation.json') == sha(archived / 'installation.json'),
                'Plane installation changed')
        require(read(branch / 'receipt.json')['photo_frames'] == read(archived / 'receipt.json')['photo_frames'],
                'Original photo pair changed')
        require(read(branch / 'receipt.json')['recipe_sha256'] == sha(Path(__file__)), 'Wrong loss recipe')
    del scene.images, scene.context_masks
    torch.cuda.empty_cache()
    return branches


@torch.inference_mode()
def training_reads(scene, branch, seed, baseline):
    word = scene.words[0]
    params = torch.load(branch / 'model.pt', map_location='cuda', weights_only=True)
    rows = []
    for frame in scene.roles[word]['targeted']:
        (pose, camera, _, _), size = scene.photo(word, frame)
        render = replay.render(params, pose, camera, size)[0][0]
        gray = cv2.cvtColor(render.clamp(0, 1).mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
        quad = np.float32(scene.records[word][frame]['quad'])
        x, y, _, _ = cv2.boundingRect(quad)
        quad -= [max(0, x - 18), max(0, y - 18)]
        w, h = scene.targets[word]['crop_size']
        transform = cv2.getPerspectiveTransform(quad, checks.strokes.rect((0, 0, w - 1, h - 1)))
        crop = cv2.warpPerspective(gray, transform, (w, h))
        checks.strokes.save(branch / f'{word}_{frame:05d}_training.png', crop)
        ocr = replay.transcript(crop, False)
        archived = baseline[str(seed), str(frame)]['render_ocr']
        rows.append({'seed': seed, 'word': word, 'frame': frame, 'original_ocr': archived, 'revised_ocr': ocr,
                     'original_exact': int(archived == word), 'revised_exact': int(ocr == word)})
    return rows


def compare(scene, matrix, control, branches):
    scene.load_cuda()
    decision = read(matrix.parent / 'decision.json')
    choices = read(matrix / 'residual_plane_choices.json')
    require(choices['cases']['candidate'] == CASE, 'Control was not the selected plane placement')
    original = decision['policies']['candidate']
    native = decision['native']
    comparator = decision['strongest_fixed']
    fixed = decision['policies'][comparator]['guarded_exact']
    online = {int(seed): fsum(work[key] for key in ('restore_seconds', 'feature_seconds', 'allocation_seconds'))
              for seed, work in choices['per_seed_feature_work'].items()}
    seconds = read(scene.out / 'width_timing.json')['seconds']
    metrics = {(seed, CASE): checks.score(scene, matrix, branch) for seed, branch in branches.items()}
    result = trial.shared.step3.evaluate_case(metrics, CASE, scene.words, online,
                                              choices['seconds']['candidate'] + seconds, native)
    paired = []
    training = []
    baseline = {(r['seed'], r['frame']): r for r in replay.read_csv(checks.strokes.OUT / 'comparisons.csv')
                if r['room'] == scene.name and r['role'] == 'targeted' and r['arm'] == 'Plane Combined'}
    for seed, branch in branches.items():
        archived = control / f'seed{seed}' / CASE / 'text.csv'
        old = {(r['target'], r['frame']): r for r in replay.read_csv(archived)}
        for new in replay.read_csv(branch / 'text.csv'):
            word, frame = new['target'], new['frame']
            previous = old[word, frame]
            paired.append({'seed': seed, 'word': word, 'frame': frame, 'original_ocr': previous['ocr'],
                           'revised_ocr': new['ocr'], 'original_exact': int(previous['exact']),
                           'revised_exact': int(new['exact'])})
        training.extend(training_reads(scene, branch, seed, baseline))
    require(len(paired) == 12 and sum(r['original_exact'] for r in paired) == original['raw_exact']
            and sum(r['revised_exact'] for r in paired) == result['raw_exact'], 'Paired count mismatch')
    replay.csv_rows(scene.out / 'paired_reads.csv', paired)
    replay.csv_rows(scene.out / 'training_reads.csv', training)
    raw = result['raw_exact']
    report = {'room': scene.name, 'original_plane': original, 'revised': result, 'native': native,
              'strongest_fixed': comparator, 'fixed_exact': fixed, 'paired_lead': raw - original['raw_exact'],
              'fixed_lead': raw - fixed,
              'development_gain': raw > original['raw_exact'] and raw > fixed and raw >= native
              and result['all_selected_guards'],
              'training_exact': {k: sum(r[f'{k}_exact'] for r in training) for k in ('original', 'revised')},
              'paired_reads_sha256': sha(scene.out / 'paired_reads.csv'),
              'training_reads_sha256': sha(scene.out / 'training_reads.csv')}
    freeze(scene.out / 'decision.json', report)
    print(f'{scene.name}: {original["raw_exact"]}/12 -> {raw}/12; fixed {fixed}/12; '
          f'guards {result["all_selected_guards"]}; training {report["training_exact"]}', flush=True)
    del scene.images, scene.context_masks
    torch.cuda.empty_cache()
    return report


def main():
    cv2.setNumThreads(2)
    source_registration = read(panel.REGISTRATION)
    rooms = [setup(rank, source_registration) for rank in RANKS]
    evidence = [Path(__file__), Path(joint.__file__), Path(checks.__file__),
                Path('scripts/run_split_or_rescan_stage5_photo_pair.py'), panel.LOCK,
                checks.strokes.OUT / 'comparisons.csv']
    for scene, matrix, control in rooms:
        decision = matrix.parent / 'decision.json'
        evidence.extend([scene.out / 'width_selection.json', decision, control / 'score_release.json'])
        evidence.extend(Path(p) for p in read(decision)['plane_scores_sha256']
                        if Path(p).parent.parent.parent == control)
        for name, digest in read(decision)['plane_scores_sha256'].items():
            if Path(name).parent.parent.parent == control:
                replay.matrix.check_file(Path(name), digest)
    freeze(OUT / 'registration.json', {
        'development_only': True, 'case': CASE, 'seeds': list(replay.matrix.SEEDS),
        'photo_loss': 'Half the archived native photo loss (0.8 masked L1 and 0.2 masked SSIM), plus '
                      'half masked L1 after area downsampling to a fit-derived width.',
        'unchanged': 'Original-view loss, two photo frames, split installation, Gaussian cap, replay assignments, '
                     'renders, backward passes, optimizer steps, scoring cameras and guards.',
        'criterion': 'An extra whole-room held-out exact read over the original plane and strongest fixed rule, '
                     'at least Native, and all guards passing.',
        'sha256': {p.as_posix(): sha(p) for p in evidence},
    })
    endpoints = [fit_endpoints(*room) for room in rooms]
    freeze(OUT / 'pre_score_release.json', {'sha256': {
        (branch / name).as_posix(): sha(branch / name) for branches in endpoints for branch in branches.values()
        for name in ('model.pt', 'receipt.json', 'updates.csv', 'installation.json', 'measured_replay_work.json')}})
    results = [compare(*room, branches) for room, branches in zip(rooms, endpoints, strict=True)]
    freeze(OUT / 'decision.json', {
        'results': {r['room']: r for r in results}, 'development_gain': any(r['development_gain'] for r in results),
        'formal_stage5_complete': False, 'stage6_ready': False, 'fresh_room_confirmation': False,
    })


if __name__ == '__main__':
    main()
