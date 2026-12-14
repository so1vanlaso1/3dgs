"""Test one source-edge placement change on the released clothing-store room."""

from math import fsum, isfinite
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

import audit_split_or_rescan_stage5_clothing_strokes as strokes
from screen_split_or_rescan_stage5_panel import rect


panel, trial, replay = strokes.panel, strokes.trial, strokes.replay
read, sha, require = strokes.read, strokes.sha, strokes.require
joint, freeze = trial.joint, trial.freeze
OUT = panel.ROOT / 'edge_placement_development'
CASE = 'DA'
RECIPE = Path(__file__)


def source_edge_grid(scene, word):
    """Find one strong shared edge per cell in the existing two-by-16 layout."""
    scores = []
    size = (320, 80)
    for frame in scene.roles[word]['targeted']:
        rgb = scene.rgb(frame)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        quad = np.float32(scene.records[word][frame]['quad'])
        transform = cv2.getPerspectiveTransform(quad, rect((0, 0, size[0] - 1, size[1] - 1)))
        strength = cv2.warpPerspective(cv2.magnitude(dx, dy), transform, size)
        normalization = np.quantile(strength, .9)
        require(normalization > 0, f'Missing source contrast in frame {frame}')
        scores.append(strength / normalization)
    consensus = np.minimum(*scores)
    coords = np.empty((2, 16, 2))
    for row in range(2):
        for column in range(16):
            x = 20 * column + 4
            y = 40 * row + 8
            cell = consensus[y:y + 24, x:x + 12]
            dy, dx = np.unravel_index(cell.argmax(), cell.shape)
            coords[row, column] = ((x + dx) / (size[0] - 1), (y + dy) / (size[1] - 1))

    quad = scene.quads[word]
    center = quad.mean(axis=0)
    normal = np.linalg.svd(quad - center)[2][-1]
    quad = quad - ((quad - center) @ normal)[:, None] * normal
    u, v = coords[..., :1], coords[..., 1:]
    top = (1 - u) * quad[0] + u * quad[1]
    bottom = (1 - u) * quad[3] + u * quad[2]
    return (1 - v) * top + v * bottom, coords


def run_seed(scene, matrix, control, seed, positions):
    old = control / f'seed{seed}' / CASE
    seed_dir = f'seed{seed}'
    dst = OUT / seed_dir / CASE
    dst.mkdir(parents=True, exist_ok=True)
    old_receipt = read(old / 'receipt.json')
    for name, digest in (('warm.pt', old_receipt['start_sha256']),
                         ('schedule.json', old_receipt['schedule_sha256']),
                         ('allocation.json', sha(control / seed_dir / 'allocation.json'))):
        joint.copy_verified(matrix / seed_dir / name, OUT / seed_dir / name, digest)
    install = replay.matrix.install_split
    archived = read(old / 'installation.json')
    installed = np.asarray(archived['positions']).reshape(2, 16, 3)
    quad = scene.quads[scene.words[0]]
    along_top = installed[0] @ (quad[1] - quad[0])
    require(len(set(along_top)) == 16, 'Could not recover original column assignments')
    column_for_pair = np.argsort(np.argsort(along_top))
    revised_centers = positions[:, column_for_pair].reshape(-1, 3)
    cap = archived['initial_sigma_cap']

    @torch.no_grad()
    def install_on_edges(params, optimizers, parents, donors):
        ids = np.concatenate((parents, donors))
        require(ids.tolist() == archived['row_ids'], 'Split row IDs differ from original plane')
        install(params, optimizers, parents, donors)
        rows = torch.as_tensor(ids, device='cuda')
        params['means'][rows] = replay.f32(revised_centers)
        params['scales'][rows] = params['scales'][rows].clamp(max=np.log(cap))
        scales = params['scales'][rows].exp().amax(1).cpu().tolist()
        require(scales == archived['installed_max_sigmas'], 'Initial scales differ from original plane')
        freeze(dst / 'installation.json', {'row_ids': ids.tolist(), 'positions': revised_centers.tolist(),
                                           'initial_sigma_cap': cap, 'installed_max_sigmas': scales})

    timing = dst / 'measured_replay_work.json'
    if timing.exists():
        replay.matrix.check_file(dst / 'receipt.json', read(timing)['receipt_sha256'])
    else:
        require(not (dst / 'receipt.json').exists(), 'Completed replay lacks direct timing')
        torch.cuda.synchronize()
        start = perf_counter()
        with patch.object(replay.matrix, 'install_split', install_on_edges), patch.object(joint, 'RECIPE', RECIPE):
            joint.branch(scene, seed, CASE)
        torch.cuda.synchronize()
        freeze(timing, {'end_to_end_seconds': perf_counter() - start, 'receipt_sha256': sha(dst / 'receipt.json')})
    receipt = read(dst / 'receipt.json')
    matched = ('photo_frames', 'start_sha256', 'schedule_sha256', 'split', 'gaussians', 'optimizer_steps',
               'forward_renders', 'backward_passes', 'supplemental_unique_images')
    require(all(receipt[key] == old_receipt[key] for key in matched), 'Replay budget differs from original plane')
    for name, digest in receipt['sha256'].items():
        replay.matrix.check_file(dst / name, digest)
    return dst


def score(scene, matrix, branch):
    replay.score_endpoint(scene, branch)
    seed = branch.parent.name
    before = {row['frame']: float(row['off_target_psnr_db'])
              for row in replay.read_csv(matrix / seed / 'AA/context.csv')}
    after = {row['frame']: float(row['off_target_psnr_db']) for row in replay.read_csv(branch / 'context.csv')}
    require(len(before) == 25 and before.keys() == after.keys(), 'Unpaired context views')
    delta = [after[frame] - before[frame] for frame in before]
    mean, worst = fsum(delta) / len(delta), min(delta)
    receipt = read(branch / 'receipt.json')
    realized = read(branch / 'installation.json')['row_ids']
    require(len(realized) == len(set(realized)) == 32, 'Incomplete split installation')
    texts = replay.read_csv(branch / 'text.csv')
    expected = {(word, str(frame)) for word in scene.words for frame in scene.roles[word]['score']}
    require(len(texts) == 4 and {(row['target'], row['frame']) for row in texts} == expected
            and all(int(row['exact']) == (row['ocr'] == row['target']) for row in texts), 'Wrong score rows')
    return {
        **{f'{word}_exact': sum(int(row['exact']) for row in texts if row['target'] == word) for word in scene.words},
        'guard_pass': str(isfinite(mean) and isfinite(worst) and mean >= -.1 and worst >= -.5),
        'split_failed': str(receipt['split']['failed']), 'realized_splits': receipt['split']['realized_splits'],
        'mean_context_delta_db': mean, 'worst_context_delta_db': worst,
        'replay_seconds': read(branch / 'measured_replay_work.json')['end_to_end_seconds'],
    }


def main():
    cv2.setNumThreads(2)
    source, matrix, confirmation = panel.room(19, read(panel.REGISTRATION))
    require(confirmation, 'Expected the released clothing-store room')
    old = matrix.parent
    control = old / 'plane_DA'
    choices = read(matrix / 'residual_plane_choices.json')
    locked = read(old / 'decision.json')
    require(choices['cases']['candidate'] == CASE, 'Wrong archived placement')
    strongest = max(locked['policies'][key]['guarded_exact'] for key in trial.fixed)
    native = locked['native']
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / 'registration.json', {
        'development_only': True,
        'change': 'Move each of the same 32 children within its existing cell to the strongest shared source edge.',
        'threshold': 'At least one more whole-room exact read than the eight archived fixed rules, '
                     'at least Native, and all existing per-seed guards.',
        'sha256': {path.as_posix(): sha(path) for path in (
            RECIPE, Path(joint.__file__), old / 'decision.json', matrix / 'protocol.json',
            matrix / 'residual_plane_choices.json', control / 'score_release.json')},
    })
    scene = trial.shared.confirmation.ConfirmationScene(source, OUT)
    require(read(OUT / 'protocol.json') == read(matrix / 'protocol.json'), 'Changed source protocol')
    word = scene.words[0]
    start = perf_counter()
    positions, uv = source_edge_grid(scene, word)
    extra_seconds = perf_counter() - start
    freeze(OUT / 'placement.json', {'photo_frames': scene.roles[word]['targeted'], 'uv': uv.tolist()})
    scene.load_cuda()
    branches = {}
    release = read(control / 'score_release.json')
    for seed in replay.matrix.SEEDS:
        for name, digest in release[str(seed)].items():
            replay.matrix.check_file(control / f'seed{seed}' / CASE / name, digest)
        branches[seed] = run_seed(scene, matrix, control, seed, positions)
    freeze(OUT / 'pre_score_release.json', {str(seed): sha(branch / 'receipt.json') for seed, branch in branches.items()})
    metrics = {(seed, CASE): score(scene, matrix, branch) for seed, branch in branches.items()}
    online = {}
    for seed in branches:
        work = choices['per_seed_feature_work'][str(seed)]
        online[seed] = fsum(work[key] for key in ('restore_seconds', 'feature_seconds', 'allocation_seconds'))
    result = trial.shared.step3.evaluate_case(metrics, CASE, scene.words, online,
                                              choices['seconds']['candidate'] + extra_seconds, native)
    lead = result['raw_exact'] - strongest
    replay.write(OUT / 'decision.json', {
        'result': result, 'fixed_best': strongest, 'native': native, 'exact_lead': lead,
        'archived_plane_candidate': locked['policies']['candidate']['raw_exact'],
        'additional_placement_seconds': extra_seconds,
        'development_probe_pass': lead >= 1 and result['raw_exact'] >= native and result['all_selected_guards'],
        'development_only': True, 'formal_stage5_complete': False, 'stage6_ready': False,
    })
    print(f'Clothing edge placement {result["raw_exact"]}/12, fixed {strongest}/12, '
          f'guards {result["all_selected_guards"]}', flush=True)


if __name__ == '__main__':
    main()
