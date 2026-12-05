"""Test a two-scale supplemental photo loss on the frozen development rooms.

Amendment stage5-amendment-01-development-first-20261205 generalizes the released runner,
which hardcoded the released panel ranks (19/30), the case 'DA' and the first fixture of
those rooms. Rooms, fixture directions and matched controls now resolve from the sealed
endpoint manifest, and both fixture directions are executable per room. The intervention
mathematics below (area_weights, ReducedPhoto, two_scale_joint) is byte-identical to the
released snapshot frozen in two_scale_math_snapshot.json; verify_math_unchanged() enforces
this at runtime and the CPU preflight enforces it statically.

Phases (GPU, future batch only):
  fit     - seal the fit-only width selection per direction and replay the two-scale plane
            endpoints for every manifest room against the matched single-scale plane controls
            trained by the batch plane phase.
  report  - after the batch scoring phase, compute guard metrics, paired reads against the
            matched control and per-direction results consumed by
            evaluate_split_or_rescan_stage5_endpoint_matrix.py.

The development-readiness gate, comparator scoring and oracle rules are not decided here;
they live in the endpoint-matrix evaluator under the frozen amendment.
"""

from argparse import ArgumentParser
import ast
import hashlib
from math import fsum
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

import probe_split_or_rescan_stage5_clothing_edge_placement as checks
from run_split_or_rescan_stage5_photo_pair import train


trial, replay, joint = checks.trial, checks.replay, checks.joint
read, sha, require, freeze = checks.read, checks.sha, checks.require, checks.freeze
intake, confirmation = trial.shared.intake, trial.shared.confirmation

AMENDMENT = Path('results/split_or_rescan/stage5_development_first_amendment_20261205')
CORRECTION_ROOT = Path('results/split_or_rescan/stage5_development_first_correction_20261206')
MANIFEST = AMENDMENT / 'endpoint_manifest.json'
MATH_SNAPSHOT = AMENDMENT / 'two_scale_math_snapshot.json'
DIRECTIONS = ('DA', 'AD')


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


def verify_math_unchanged():
    """Runtime guard: the frozen definitions must match the sealed snapshot exactly."""
    snapshot = read(MATH_SNAPSHOT)
    source = Path(__file__).read_text(encoding='utf-8')
    lines = source.splitlines(keepends=True)
    captured = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in snapshot['functions']:
            captured[node.name] = ''.join(lines[node.lineno - 1:node.end_lineno])
    require(set(captured) == set(snapshot['functions']), 'Frozen two-scale math is incomplete')
    joined = ''.join(captured[name] for name in snapshot['functions'])
    require(hashlib.sha256(joined.encode('utf-8')).hexdigest() == snapshot['source_sha256'],
            'Two-scale intervention math changed; the amendment forbids it')


def case_fixture(case, words):
    """The joint.branch fixture convention: words[0] unless the action sits in position 1."""
    require('D' in case, 'The two-scale runner only replays plane (D) placements')
    index = 0 if case[1] == 'A' else 1
    require(index == case.index('D'), f'Case {case} does not map to a unique fixture')
    return words[index], index


def photo_scales(word, fit_frames, records, roles, size=(960, 540)):
    """The released fit-only 75th-percentile width selection as a pure CPU function.

    `records` maps int frame -> tracked row for one word; `roles` carries the targeted pair.
    Used identically by setup() (GPU batch) and the CPU preflight.
    """
    fit_widths = {str(f): records[f]['width_px'] for f in sorted(fit_frames)}
    require(fit_widths, f'No fit-view tracks for {word}')
    width = float(np.quantile(list(fit_widths.values()), .75))
    photos = {}
    for frame in roles['targeted']:
        record = records[frame]
        x, y, w, h = cv2.boundingRect(np.float32(record['quad']))
        viewport = (min(size[0], x + w + 18) - max(0, x - 18),
                    min(size[1], y + h + 18) - max(0, y - 18))
        factor = min(width / record['width_px'], 1.)
        reduced = [max(1, round(n * factor)) for n in viewport]
        require(all(a < b for a, b in zip(reduced, viewport, strict=True)), 'Expected two distinct scales')
        photos[str(frame)] = {'source_width_px': record['width_px'], 'native_size': list(viewport),
                              'reduced_size': reduced,
                              'realized_width_px': record['width_px'] * reduced[0] / viewport[0]}
    return {'word': word, 'fit_widths_px': fit_widths, 'fit_percentile': 75,
            'chosen_width_px': width, 'photos': photos}


def room_paths(entry):
    directory = AMENDMENT / 'rooms' / entry['room']
    return directory, directory / 'matrix', directory / 'two_scale'


def verify_choice_seals(manifest=None):
    """Require and verify both registered room-choice packets before endpoint access."""
    manifest = manifest or read(MANIFEST)
    registration = read(AMENDMENT / 'amendment_registration.json')
    expected = tuple(registration['development_rooms_locked'])
    room_ids = [entry['room'] for entry in manifest['rooms']]
    require(len(room_ids) == len(expected) and len(set(room_ids)) == len(room_ids)
            and set(room_ids) == set(expected),
            f'Manifest must contain exactly the registered rooms {expected}')
    verified = {}
    for entry in manifest['rooms']:
        _, matrix, _ = room_paths(entry)
        path = matrix / 'residual_plane_choices.json'
        require(path.is_file(), f'{entry["room"]}: sealed choices are missing')
        packet = read(path)
        require(set(packet.get('per_seed_feature_work', {})) == {str(seed) for seed in replay.matrix.SEEDS},
                f'{entry["room"]}: choice packet does not cover all registered seeds')
        require(packet.get('fixture_order') == entry['words_sealed_order'],
                f'{entry["room"]}: choice packet fixture order differs from the registration')
        for name, digest in packet.get('sha256', {}).items():
            replay.matrix.check_file(Path(name), digest)
        verified[entry['room']] = {'sha256': sha(path), 'cases': packet['cases']}
    return verified


def verify_choice_dose_preflight(manifest=None):
    """Require the CPU allocation audit before any replay or score phase."""
    manifest = manifest or read(MANIFEST)
    path = CORRECTION_ROOT / 'choice_and_dose_preflight.json'
    require(path.is_file(), 'The two-room 16-split choice preflight has not passed')
    report = read(path)
    expected = {f"{entry['room']}|{seed}" for entry in manifest['rooms']
                for seed in replay.matrix.SEEDS}
    digests = report.get('allocation_sha256', {})
    require(report.get('all_allocations_realize_16') is True and set(digests) == expected,
            'The two-room allocation preflight is incomplete')
    for key, digest in digests.items():
        room, seed = key.split('|')
        allocation = AMENDMENT / 'rooms' / room / 'matrix' / f'seed{seed}' / 'allocation.json'
        require(allocation.is_file() and sha(allocation) == digest,
                f'{key}: allocation changed after the dose preflight')
    return report


def setup(entry, case):
    directory, matrix, scene_directory = room_paths(entry)
    roles = read(directory / 'roles.json')
    source = intake.Source(roles['slug'], directory / 'fit_source', directory / 'source_spec.json',
                           directory / 'source_tracks.json', roles['roles'], set(roles['close_frames']),
                           roles['wide_reference'])
    scene_directory.mkdir(parents=True, exist_ok=True)
    scene = confirmation.ConfirmationScene(source, scene_directory)
    protocol_path = matrix / 'protocol.json'
    require(read(scene_directory / 'protocol.json') == read(protocol_path), 'Source protocol changed')
    word, index = case_fixture(case, scene.words)
    started = perf_counter()
    selection = photo_scales(word, scene.fit_views(word), scene.records[word], scene.roles[word], scene.size)
    selection_time = perf_counter() - started
    selection.update({'case': case, 'fixture_index': index, 'protocol_sha256': sha(protocol_path)})
    selection_path = scene_directory / f'width_selection_{case}.json'
    freeze(selection_path, selection)
    timing_path = scene_directory / f'width_timing_{case}.json'
    if not timing_path.exists():
        freeze(timing_path, {'seconds': selection_time, 'selection_sha256': sha(selection_path)})
    replay.matrix.check_file(selection_path, read(timing_path)['selection_sha256'])
    control = directory / f'plane_{case}'
    require((control / 'score_release.json').is_file(),
            f'Matched single-scale plane control {control} is missing; run the batch plane phase first')
    return scene, matrix, control, selection


def fit_endpoints(entry, case):
    scene, matrix, control, selection = setup(entry, case)
    scene.load_cuda()
    sizes = read(scene.out / f'width_selection_{case}.json')['photos']
    original_photo = scene.photo
    original_branch = joint.branch

    def photo_with_scale(word, frame):
        sample, size = original_photo(word, frame)
        bounds, outer, _ = sample[3]
        require(str(frame) in sizes, f'No sealed reduced scale for {word}/{frame}')
        entry_sizes = sizes[str(frame)]
        require(list(size) == entry_sizes['native_size'], 'Unexpected replay viewport')
        reduced = ReducedPhoto(sample[2], outer, entry_sizes['reduced_size'])
        require(sample[2][:, bounds[0], bounds[1], :].shape == sample[2].shape, 'Unexpected photo bounds')
        return sample, size, reduced

    def branch_with_recipe(*args):
        with patch.object(joint, 'RECIPE', Path(__file__)):
            return original_branch(*args)

    released = read(control / 'score_release.json')
    with (patch.object(joint, 'joint', two_scale_joint), patch.object(scene, 'photo', photo_with_scale),
          patch.object(joint, 'branch', branch_with_recipe)):
        branches = {seed: train(scene, seed, case, matrix, control, released)
                    for seed in replay.matrix.SEEDS}
    for seed, branch in branches.items():
        archived = control / f'seed{seed}' / case
        require(sha(branch / 'installation.json') == sha(archived / 'installation.json'),
                'Plane installation changed')
        require(read(branch / 'receipt.json')['photo_frames'] == read(archived / 'receipt.json')['photo_frames'],
                'Original photo pair changed')
        require(read(branch / 'receipt.json')['recipe_sha256'] == sha(Path(__file__)), 'Wrong loss recipe')
    del scene.images, scene.context_masks
    torch.cuda.empty_cache()
    return branches


@torch.inference_mode()
def training_reads(scene, branch, seed, word, baseline=None):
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
        archived = baseline[str(seed), str(frame)]['render_ocr'] if baseline else None
        rows.append({'seed': seed, 'word': word, 'frame': frame, 'original_ocr': archived,
                     'revised_ocr': ocr, 'original_exact': int(archived == word) if archived is not None else None,
                     'revised_exact': int(ocr == word)})
    return rows


def native_exact(matrix, words):
    """The AA floor from the batch scoring phase; refuses to guess."""
    rows = replay.read_csv(matrix / 'per_seed.csv')
    native = {int(row['seed']): sum(int(row[f'{word}_exact']) for word in words)
              for row in rows if row['case'] == 'AA'}
    require(set(native) == set(replay.matrix.SEEDS), 'Scoring phase incomplete: AA rows missing')
    return native


def report(entry, case):
    directory, matrix, scene_directory = room_paths(entry)
    scene, _, control, selection = setup(entry, case)
    scene.load_cuda()
    word, index = case_fixture(case, scene.words)
    choices = read(matrix / 'residual_plane_choices.json')
    residual_case = choices['cases']['candidate']
    online = {int(seed): fsum(work[key] for key in ('restore_seconds', 'feature_seconds', 'allocation_seconds'))
              for seed, work in choices['per_seed_feature_work'].items()}
    seconds = read(scene_directory / f'width_timing_{case}.json')['seconds']
    branches = {seed: scene.out / f'seed{seed}' / case for seed in replay.matrix.SEEDS}
    for seed, branch in branches.items():
        require((branch / 'receipt.json').is_file(), f'Two-scale endpoint {branch} was never fitted')
    metrics = {(seed, case): checks.score(scene, matrix, branch) for seed, branch in branches.items()}
    native_rows = native_exact(matrix, scene.words)
    native = fsum(native_rows.values())
    result = trial.shared.step3.evaluate_case(metrics, case, scene.words, online,
                                              choices['seconds']['candidate'] + seconds, native)
    paired, training = [], []
    control_exact = {}
    baseline = entry.get('training_reads_baseline')
    baseline_rows = ({(r['seed'], r['frame']): r for r in replay.read_csv(Path(baseline))}
                     if baseline else None)
    for seed, branch in branches.items():
        archived = control / f'seed{seed}' / case / 'text.csv'
        require(archived.is_file(), f'Matched control {archived} is not scored; run the scoring phase first')
        old = {(r['target'], r['frame']): r for r in replay.read_csv(archived)}
        control_exact[seed] = sum(int(r['exact']) for r in old.values())
        for new in replay.read_csv(branch / 'text.csv'):
            previous = old[new['target'], new['frame']]
            paired.append({'seed': seed, 'word': new['target'], 'frame': new['frame'],
                           'original_ocr': previous['ocr'], 'revised_ocr': new['ocr'],
                           'original_exact': int(previous['exact']), 'revised_exact': int(new['exact'])})
        training.extend(training_reads(scene, branch, seed, word, baseline_rows))
    require(len(paired) == 4 * len(replay.matrix.SEEDS) == 12, 'Paired count mismatch')
    require(sum(r['original_exact'] for r in paired) == fsum(control_exact.values())
            and sum(r['revised_exact'] for r in paired) == result['raw_exact'], 'Paired count mismatch')
    replay.csv_rows(scene_directory / f'paired_reads_{case}.csv', paired)
    replay.csv_rows(scene_directory / f'training_reads_{case}.csv', training)
    doc = {'room': entry['room'], 'case': case, 'fixture': word, 'fixture_index': index,
           'residual_case': residual_case, 'is_residual_direction': case == residual_case,
           'matched_control': (directory / f'plane_{case}').as_posix(),
           'revised': result, 'native_per_seed': native_rows, 'native': native,
           'online_seconds_per_seed': {str(k): v for k, v in online.items()},
           'width_selection_seconds': seconds,
           'charged_decision_seconds': choices['seconds']['candidate'] + seconds,
           'paired_reads_sha256': sha(scene_directory / f'paired_reads_{case}.csv'),
           'training_reads_sha256': sha(scene_directory / f'training_reads_{case}.csv'),
           'width_selection_sha256': sha(scene_directory / f'width_selection_{case}.json'),
           'width_timing_sha256': sha(scene_directory / f'width_timing_{case}.json')}
    freeze(scene_directory / f'report_{case}.json', doc)
    print(f"{entry['room']} {case}: {result['raw_exact']}/12 vs control, native {native}/12, "
          f"guards {result['all_selected_guards']}", flush=True)
    del scene.images, scene.context_masks
    torch.cuda.empty_cache()
    return doc


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('fit', 'report'))
    parser.add_argument('--room', help='Restrict to one manifest room id')
    parser.add_argument('--case', choices=DIRECTIONS, help='Restrict to one fixture direction')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    verify_math_unchanged()
    manifest = read(MANIFEST)
    verify_choice_seals(manifest)
    verify_choice_dose_preflight(manifest)
    rooms = [entry for entry in manifest['rooms'] if not args.room or entry['room'] == args.room]
    require(rooms, 'No manifest rooms selected')
    cases = [args.case] if args.case else list(DIRECTIONS)
    for entry in rooms:
        directory, matrix, scene_directory = room_paths(entry)
        if args.phase == 'fit':
            scene_directory.mkdir(parents=True, exist_ok=True)
            evidence = [Path(__file__), Path(joint.__file__), Path(checks.__file__),
                        Path('scripts/run_split_or_rescan_stage5_photo_pair.py'), MANIFEST, MATH_SNAPSHOT,
                        directory / 'manifest_seal.json', matrix / 'protocol.json',
                        matrix / 'residual_plane_choices.json']
            for case in cases:
                control = directory / f'plane_{case}'
                evidence.append(control / 'score_release.json')
            freeze(scene_directory / 'registration.json', {
                'amendment': manifest['amendment'], 'phase': 'fit', 'rooms': [entry['room'] for entry in rooms],
                'cases': cases, 'seeds': list(replay.matrix.SEEDS),
                'photo_loss': 'Half the archived native photo loss (0.8 masked L1 and 0.2 masked SSIM), plus '
                              'half masked L1 after area downsampling to a fit-derived width.',
                'unchanged': 'Original-view loss, two photo frames, split installation, Gaussian cap, replay '
                             'assignments, renders, backward passes, optimizer steps, scoring cameras and guards.',
                'matched_control': 'rooms/<room>/plane_<case>: the single-scale plane endpoint of the same '
                                   'fixture, photographs, parent/donor installation and schedule.',
                'criterion': 'Decided by evaluate_split_or_rescan_stage5_endpoint_matrix.py under the frozen '
                             'amendment; this runner records endpoints only.',
                'sha256': {p.as_posix(): sha(p) for p in evidence},
            })
            endpoints = {}
            for case in cases:
                endpoints[case] = fit_endpoints(entry, case)
            freeze(scene_directory / 'pre_score_release.json', {'sha256': {
                (branch / name).as_posix(): sha(branch / name)
                for branches in endpoints.values() for branch in branches.values()
                for name in ('model.pt', 'receipt.json', 'updates.csv', 'installation.json',
                             'measured_replay_work.json')}})
        else:
            for case in cases:
                report(entry, case)


if __name__ == '__main__':
    main()
