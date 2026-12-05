"""Seal and replay the two-image Stage 5 Shelf and Books benchmark."""

import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pycolmap
from scipy.spatial import cKDTree
import torch

import run_split_or_rescan_stage5_matrix as matrix
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_text_freeze import schedule_events
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, f32, optimizers_for, render, restore, save_state, ssim_map, update
from run_split_or_rescan_stage4 import contribution
from score_split_or_rescan_stage2 import centered_crop, cer
from score_split_or_rescan_stage3 import CONTRASTS, image, psnr, read_csv, room_mask
from screen_split_or_rescan_stage5_third_room import transcript


INTAKE = matrix.ROOT / 'stage5_observation_intake_20261203'
BOOKS_INTAKE = matrix.ROOT / 'stage5_books_source_triage_20261203'
OUTPUT = matrix.ROOT / 'stage5_observation_replay_20261203'
PROTOCOL = Path('docs/STAGE5_OBSERVATION_BUDGET_20261203.md')
SOURCES = {
    'shelf': (Path('data/stage5_public_20261202/strings360/shelf'), 'shelf_role_diagnostic.json',
              'shelf_fit_only_sfm_fast', INTAKE / 'shelf_source_screen.json', (960, 638)),
    'books': (Path('data/books-20261202T175902Z-1-001/books'), 'books_wide_fit_diagnostic.json',
              'books_fit_only_sfm', BOOKS_INTAKE / 'source_screen.json', (960, 637)),
}
WARM_UPDATES = 1601
OPS = {'core_updates': 1000, 'extra_updates': 100}
PATCH_SIZE = (256, 64)
STEPS = sum(OPS.values())


def order(rng, frames, count):
    repeats = (count + len(frames) - 1) // len(frames)
    return np.concatenate([rng.permutation(frames) for _ in range(repeats)])[:count].tolist()


def mask(quad, size, pad):
    result = np.zeros(size[::-1], np.uint8)
    cv2.fillConvexPoly(result, np.rint(quad).astype(np.int32), 1)
    return cv2.dilate(result, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))


def pixel_hash(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    thumbnail = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    coeff = cv2.dct(thumbnail.astype(np.float32))[:8, :8].ravel()[1:]
    return coeff > np.median(coeff)


class Scene:
    def __init__(self, name, out, sealed_runner=None):
        source, diagnostic_name, model_name, screen_path, self.size = SOURCES[name]
        self.name, self.out = name, out
        diagnostic = INTAKE / diagnostic_name
        model = INTAKE / model_name
        localization = model / 'withheld_localization.json'
        checked = read(INTAKE / 'requalification_audit.json')['sources'][name]
        matrix.check_file(diagnostic, checked['source_diagnostic_sha256'])
        matrix.check_file(localization, checked['withheld_localization_sha256'])
        matrix.check_file(model / 'receipt.json', checked['sfm_sha256'])
        split, localized, screen = read(diagnostic), read(localization), read(screen_path)
        self.frames = split['fit_ids']
        self.context = split['context_ids']
        self.records = {word: {r['frame']: r for r in rows} for word, rows in screen['tracks'].items()}
        self.targets = localized['targets']
        self.words = tuple(self.targets)
        self.roles = {word: {role: sorted(int(f) for f, row in target['roles'].items() if row['role'] == role)
                             for role in ('wide', 'targeted', 'score')}
                      for word, target in self.targets.items()}
        role_ids = [f for roles in self.roles.values() for group in roles.values() for f in group]
        observed = self.frames + self.context + role_ids
        matrix.require(len(self.words) == 2 and len(role_ids) == 12 and len(self.context) == 25,
                       f'{name}: invalid role counts')
        matrix.require(len(set(observed)) == len(observed), f'{name}: overlapping roles')
        available = {int(p.stem): p for p in (source / 'images').glob('*.jpg')}
        self.paths = {f: matrix.check_file(available[f], checked['frames_sha256'][str(f)]) for f in observed}
        matrix.require(len(set(checked['frames_sha256'].values())) == len(observed), 'Duplicate input content')
        banned = (set(range(70, 75)) | set(range(144, 151))) if name == 'shelf' else set(range(62, 135))
        matrix.require(not set(self.frames) & banned, f'{name}: close-pass leakage')

        reconstruction = pycolmap.Reconstruction(model / '0')
        frames_by_id = {im.image_id: int(Path(im.name).stem) for im in reconstruction.images.values() if im.has_pose}
        matrix.require(set(frames_by_id.values()) == set(self.frames), f'{name}: fit pose mismatch')
        poses = {frame: reconstruction.image(img_id).cam_from_world().matrix()
                 for img_id, frame in frames_by_id.items()}
        poses.update({int(f): np.asarray(row['cam_from_world']) for f, row in localized['queries'].items()})
        matrix.require(set(poses) == set(observed), f'{name}: camera mismatch')
        self.k = np.asarray(localized['intrinsics'])
        centers = {f: -p[:, :3].T @ p[:, 3] for f, p in poses.items()}
        points = [p for p in reconstruction.points3D.values()
                  if p.error <= 2 and all(el.image_id in frames_by_id for el in p.track.elements)]
        matrix.require(len(points) >= 10000, f'{name}: too few fit-only landmarks')
        xyz = np.asarray([p.xyz for p in points])
        center = np.median(xyz, axis=0)
        scale = 2 / np.median([np.linalg.norm(centers[f] - center) for f in self.frames])
        self.initial = (scale * (xyz - center), np.asarray([p.color for p in points]) / 255)
        self.poses = {f: np.column_stack((p[:, :3], scale * (p[:, :3] @ center + p[:, 3])))
                      for f, p in poses.items()}
        self.quads = {word: scale * (np.asarray(t['fit_quad_world']) - center) for word, t in self.targets.items()}
        matrix.require(np.isfinite(scale) and scale > 0, f'{name}: unusable normalization')
        thumbnails = {f: pixel_hash(path) for f, path in self.paths.items()}
        audits = {}
        for word, target in self.targets.items():
            audits[word] = self.audit_target(word, target, centers, thumbnails)
        files = [PROTOCOL, localization, diagnostic, screen_path, model / 'receipt.json',
                 *(model / '0').glob('*.bin'), Path(__file__), Path(matrix.__file__)]
        files.extend(Path('scripts') / name for name in (
            'run_split_or_rescan_stage3.py', 'run_split_or_rescan_stage4.py', 'run_split_or_rescan_booth_text_freeze.py',
            'probe_split_or_rescan_cap.py', 'score_split_or_rescan_stage2.py', 'score_split_or_rescan_stage3.py',
            'screen_split_or_rescan_stage5_third_room.py'))
        digests = {p.as_posix(): sha(p) for p in sorted(files)}
        if sealed_runner is not None:
            key = Path(__file__).as_posix()
            digest = read(out / 'protocol.json')['source_sha256'][key]
            matrix.check_file(sealed_runner, digest)
            digests[key] = digest
        freeze(out / 'protocol.json', {
            'scene': name, 'scope': 'object-context pilot', 'world_units': 'dimensionless',
            'center_in_fit_sfm': center.tolist(), 'scale_from_fit_sfm': float(scale),
            'intrinsics_colmap': self.k.tolist(), 'size': list(self.size), 'fit_tracks_le_2px': len(points),
            'fit': self.frames, 'context': self.context, 'roles': self.roles,
            'unused': sorted(set(available) - set(observed)), 'excluded_close_pass_frames': sorted(banned),
            'cameras_world_to_camera': {str(f): p.tolist() for f, p in self.poses.items()},
            'target_quads_fit_world': {word: q.tolist() for word, q in self.quads.items()},
            'frame_sha256': checked['frames_sha256'], 'target_audit': audits,
            'source_sha256': digests,
            'warm_updates': WARM_UPDATES, **OPS, 'cases': list(matrix.CASES), 'seeds': list(matrix.SEEDS),
            'gaussians': matrix.CAP, 'split_slots': matrix.SPLITS, 'near_far': [.05, 20.],
            'photo_method': 'same masked RGB loss for C, D, E; no slab or depth edits',
            'capture_time': None, 'source_target_selection': 'archival RGB inspection before reconstruction',
            'software': {'torch': torch.__version__, 'opencv': cv2.__version__, 'pycolmap': pycolmap.__version__},
        })

    def audit_target(self, word, target, centers, hashes):
        role_groups = self.roles[word]
        matrix.require(all(len(ids) == 2 for ids in role_groups.values()), f'{word}: wrong K')
        for row in target['roles'].values():
            matrix.require(row['local_p90_px'] <= 1.25 and row['quad_median_error_px'] <= 3,
                           f'{word}: pose or registration gate failed')
            matrix.require(row['role'] == 'wide' or row['ocr'] == word, f'{word}: source OCR gate failed')
        rows = self.records[word]
        minimum = min(rows[f]['width_px'] for f in role_groups['targeted'])
        max_wide = max(rows[f]['width_px'] for f in role_groups['wide'])
        fit_rows = [rows[f] for f in self.frames if f in rows]
        max_fit = max(row['width_px'] for row in fit_rows)
        matrix.require(minimum > 1.1 * max(max_wide, max_fit), f'{word}: fit or wide view too close')
        ref_crops = {}
        for f in role_groups['score']:
            crop = self.rectify(self.gray(f), word, f)
            matrix.require(transcript(crop, False) == word, f'{word}/{f}: regenerated reference OCR failed')
            path = self.out / f'{word}_{f:05d}_reference.png'
            image(path, crop)
            ref_crops[str(f)] = sha(path)
        focus = np.asarray(target['fit_quad_world']).mean(0)
        pairs = []
        close = role_groups['targeted'] + role_groups['score']
        for a, b in combinations(close, 2):
            u, v = centers[a] - focus, centers[b] - focus
            denom = np.linalg.norm(u) * np.linalg.norm(v)
            angle = float(np.degrees(np.arccos(np.clip((u @ v) / denom, -1, 1))))
            baseline = float(np.linalg.norm(u - v) / min(np.linalg.norm(u), np.linalg.norm(v)))
            distance = int(np.count_nonzero(hashes[a] != hashes[b]))
            matrix.require(angle > 2 or baseline > .04 or distance > 4, f'{word}: near-duplicate close views {a}/{b}')
            pairs.append(dict(frames=[a, b], angle_deg=angle, relative_baseline=baseline, phash_distance=distance))
        nearest = min(int(np.count_nonzero(hashes[f] != hashes[g])) for f in role_groups['score'] for g in self.frames)
        return {'targeted_width': minimum, 'max_fit_width': max_fit, 'max_wide_width': max_wide,
                'fit_source_exact': sum(r['ocr'] == word for r in fit_rows), 'fit_source_visible': len(fit_rows),
                'minimum_score_fit_phash_distance': nearest,
                'close_pair_checks': pairs, 'score_reference_sha256': ref_crops,
                'source_target_roles': target['roles'], 'fit_quad_source_ids': target['fit_support_ids']}

    def gray(self, frame):
        return cv2.resize(cv2.imread(str(self.paths[frame]), cv2.IMREAD_GRAYSCALE), self.size,
                          interpolation=cv2.INTER_AREA)

    def rgb(self, frame):
        bgr = cv2.resize(cv2.imread(str(self.paths[frame])), self.size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def rectify(self, gray, word, frame):
        w, h = PATCH_SIZE
        destination = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        quad = np.float32(self.records[word][frame]['quad'])
        return centered_crop(gray, cv2.getPerspectiveTransform(quad, destination), PATCH_SIZE)

    def load_cuda(self):
        self.views = {f: f32(np.vstack((p, [0., 0., 0., 1.]))) for f, p in self.poses.items()}
        # COLMAP calibration is already in pixel-corner coordinates, as required by gsplat.
        self.camera = f32(self.k)
        self.pixel_center_k = self.k.copy()
        self.pixel_center_k[:2, 2] -= .5
        self.images = {f: torch.from_numpy(self.rgb(f)).cuda() for f in self.frames + self.context}
        self.context_masks = {f: torch.from_numpy(np.logical_and.reduce(
            [room_mask(self.size, self.poses[f], self.pixel_center_k, q) for q in self.quads.values()])).cuda()
            for f in self.context}

    def sample(self, frame):
        return self.views[frame], self.camera, self.images[frame][None].float().div_(255), None

    def photo(self, word, frame):
        quad = np.float32(self.records[word][frame]['quad'])
        x, y, w, h = cv2.boundingRect(quad)
        x0, y0 = max(0, x - 18), max(0, y - 18)
        x1, y1 = min(self.size[0], x + w + 18), min(self.size[1], y + h + 18)
        size = (x1 - x0, y1 - y0)
        k = self.k.copy()
        k[:2, 2] -= [x0, y0]
        outer = mask(quad - [x0, y0], size, 7)
        inner = cv2.erode(outer, np.ones((11, 11), np.uint8))
        matrix.require(inner.any(), f'{word}/{frame}: empty photo mask')
        return (self.views[frame], f32(k), f32(self.rgb(frame)[y0:y1, x0:x1])[None] / 255,
                (np.s_[:, :], torch.from_numpy(outer > 0).cuda(), torch.from_numpy(inner > 0).cuda())), size

    def support(self, word):
        rows = self.records[word]
        fit = sorted(self.targets[word]['fit_support_ids'], key=lambda f: (-rows[f]['width_px'], f))[:5]
        samples = []
        for f in fit:
            camera_space = self.quads[word] @ self.poses[f][:, :3].T + self.poses[f][:, 3]
            uv = camera_space @ self.pixel_center_k.T
            quad = uv[:, :2] / uv[:, 2:]
            samples.append(((self.views[f], self.camera, None, None), self.size,
                            torch.from_numpy(mask(quad, self.size, 3) > 0).cuda()))
        return samples


def warm(scene, seed, out, sequence):
    state, receipt = out / 'warm.pt', out / 'warm.json'
    if receipt.exists():
        return matrix.check_file(state, read(receipt)['checkpoint_sha256'])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    xyz, rgb = scene.initial
    distances, _ = cKDTree(xyz).query(xyz, k=4)
    radii = np.sqrt(np.mean(distances[:, 1:] ** 2, axis=1)).clip(.0015, .06)
    extras = rng.choice(len(xyz), matrix.CAP - len(xyz), replace=True)
    positions = np.vstack((xyz, xyz[extras] + rng.normal(size=(len(extras), 3)) * .25 * radii[extras, None]))
    colors = np.vstack((rgb, rgb[extras]))
    distances, _ = cKDTree(positions).query(positions, k=4)
    scales = np.sqrt(np.mean(distances[:, 1:] ** 2, axis=1)).clip(.0015, .06) * .7
    params = torch.nn.ParameterDict({
        'means': f32(positions), 'scales': f32(np.repeat(np.log(scales[:, None]), 3, axis=1)),
        'quats': f32(np.tile([1., 0., 0., 0.], (matrix.CAP, 1))), 'opacities': f32(np.full(matrix.CAP, -1.1)),
        'sh0': f32(((colors - .5) / .28209479177387814)[:, None]), 'shN': f32(np.zeros((matrix.CAP, 0, 3))),
    })
    optimizers = optimizers_for(params)
    for step, f in enumerate(sequence):
        update(step, params, optimizers, scene.sample(f), scene.size)
        if (step + 1) % 400 == 0:
            print(f'{scene.name} seed {seed} initialization {step + 1}/{WARM_UPDATES}', flush=True)
    torch.cuda.synchronize()
    save_state(state, params, optimizers, {}, rng, WARM_UPDATES - 1)
    write(receipt, {'checkpoint_sha256': sha(state), 'seconds': perf_counter() - started, 'gaussians': matrix.CAP,
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    return state


def allocation(scene, params):
    strength = (params['opacities'].sigmoid() * params['scales'].exp().amax(1).square()).detach().cpu().numpy()
    result = {}
    for word in scene.words:
        total, local = contribution(params, scene.support(word))
        qualified = np.flatnonzero((local >= 1) & (local / np.maximum(total, 1) >= .1))
        metric = local * params['scales'].exp().amax(1).detach().cpu().numpy()
        parents = qualified[np.lexsort((qualified, -metric[qualified]))][:matrix.SPLITS]
        # Recycle low-weight off-text rows, keeping the global count fixed in every action.
        donors = np.flatnonzero((local < .01) & ~np.isin(np.arange(len(total)), parents))
        donors = donors[np.lexsort((donors, strength[donors]))][:matrix.SPLITS]
        complete = len(parents) == len(donors) == matrix.SPLITS
        result[word] = {'parents': parents.tolist() if complete else [], 'donors': donors.tolist() if complete else [],
                        'eligible_parents': len(qualified), 'realized_splits': matrix.SPLITS if complete else 0,
                        'displaced_native_splits': 0, 'failed': not complete}
    return result


def train(scene):
    scene.load_cuda()
    photos = {(word, f): scene.photo(word, f) for word, roles in scene.roles.items()
              for role in ('wide', 'targeted') for f in roles[role]}
    # Writing every schedule ahead of training makes the planned slots reproducible even on interruption.
    for seed in matrix.SEEDS:
        root = scene.out / f'seed{seed}'
        root.mkdir(exist_ok=True)
        ordered = order(np.random.default_rng(seed + 500), scene.frames, STEPS)
        freeze(root / 'schedule.json', {'warm': order(np.random.default_rng(seed), scene.frames, WARM_UPDATES),
                                        'core': ordered[:OPS['core_updates']], 'extra': ordered[OPS['core_updates']:]})
    for seed in matrix.SEEDS:
        root = scene.out / f'seed{seed}'
        schedule = read(root / 'schedule.json')
        state = warm(scene, seed, root, schedule['warm'])
        state_hash = sha(state)
        rng = np.random.default_rng(seed + 500)
        alloc_path = root / 'allocation.json'
        if not alloc_path.exists():
            params, optimizers, _ = restore(state, rng)
            freeze(alloc_path, allocation(scene, params))
            del params, optimizers
        choices = read(alloc_path)
        for case in matrix.CASES:
            branch = root / case
            branch.mkdir(exist_ok=True)
            done = branch / 'receipt.json'
            if done.exists():
                for filename, digest in read(done)['sha256'].items():
                    matrix.check_file(branch / filename, digest)
                continue
            index = 0 if case[1] == 'A' else 1
            word, action = scene.words[index], case[index]
            frames = scene.roles[word]['wide' if action == 'E' else 'targeted'] if action in 'CDE' else []
            torch.cuda.empty_cache()
            params, optimizers, _ = restore(state, rng)
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            split = choices[word] if action in 'BD' else None
            if split and split['realized_splits']:
                matrix.install_split(params, optimizers, np.array(split['parents']), np.array(split['donors']))
            events = []
            for i, (role, f) in enumerate(schedule_events(schedule, frames, OPS)):
                sample, size = photos[word, f] if role == 'extra_targeted' else (scene.sample(f), scene.size)
                step = WARM_UPDATES + i
                loss = update(step, params, optimizers, sample, size)
                events.append({'step': step, 'role': role, 'frame': f, 'loss': loss})
            matrix.verify_timeline(events, schedule, frames, WARM_UPDATES)
            matrix.require(all(np.isfinite(row['loss']) for row in events), f'{case}: nonfinite losses')
            matrix.require(len(params['means']) == matrix.CAP and all(torch.isfinite(p).all() for p in params.values()),
                           f'{case}: invalid endpoint')
            torch.cuda.synchronize()
            elapsed = perf_counter() - started
            peak_allocated = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()
            csv_rows(branch / 'updates.csv', events)
            torch.save({key: value.detach().cpu() for key, value in params.items()}, branch / 'model.pt')
            write(done, {'seed': seed, 'case': case, 'target': word, 'action': action, 'photo_frames': frames,
                         'replay_seconds': elapsed, 'capture_seconds': None, 'start_sha256': state_hash,
                         'peak_allocated_bytes': peak_allocated, 'peak_reserved_bytes': peak_reserved,
                         'gaussians': matrix.CAP, 'split': split,
                         'sha256': {p: sha(branch / p) for p in ('updates.csv', 'model.pt')}})
            del params, optimizers
            print(f'{scene.name} {seed}/{case} trained in {elapsed:.1f}s', flush=True)


@torch.no_grad()
def score_endpoint(scene, branch):
    params = torch.load(branch / 'model.pt', map_location='cuda', weights_only=True)
    text_scores, context_scores = [], []
    for word, roles in scene.roles.items():
        for frame in roles['score']:
            rendered, _, _ = render(params, scene.views[frame], scene.camera, scene.size)
            rgb = (rendered[0].clamp(0, 1) * 255).round().byte().cpu().numpy()
            patch = scene.rectify(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), word, frame)
            image(branch / f'{word}_{frame:05d}.png', patch)
            raw = transcript(patch, False)
            text_scores.append({'target': word, 'frame': frame, 'ocr': raw, 'exact': int(raw == word),
                                'cer': cer(raw, word)})
    for frame in scene.context:
        pose, k, rgb, _ = scene.sample(frame)
        prediction, _, _ = render(params, pose, k, scene.size)
        prediction = prediction.clamp(0, 1)
        keep = scene.context_masks[frame]
        mse = (prediction - rgb).square()[0].mean(dim=-1)
        ssim = ssim_map(prediction, rgb, False)[0].mean(dim=0)
        context_scores.append({'frame': frame, 'off_target_psnr_db': psnr(float(mse[keep].mean())),
                               'full_psnr_db': psnr(float(mse.mean())), 'off_target_ssim': float(ssim[keep].mean()),
                               'full_ssim': float(ssim.mean())})
    csv_rows(branch / 'text.csv', text_scores)
    csv_rows(branch / 'context.csv', context_scores)


def score(scene):
    endpoints = {}
    for seed in matrix.SEEDS:
        root = scene.out / f'seed{seed}'
        schedule = read(root / 'schedule.json')
        warm_sha = read(root / 'warm.json')['checkpoint_sha256']
        for case in matrix.CASES:
            branch = root / case
            record = read(branch / 'receipt.json')
            matrix.require(record['gaussians'] == matrix.CAP and record['start_sha256'] == warm_sha,
                           f'Unmatched branch {seed}/{case}')
            for name, digest in record['sha256'].items():
                matrix.check_file(branch / name, digest)
            matrix.verify_timeline(read_csv(branch / 'updates.csv'), schedule, record['photo_frames'], WARM_UPDATES)
            endpoints[f'{seed}/{case}'] = record['sha256']['model.pt']
    freeze(scene.out / 'score_release.json', {'protocol_sha256': sha(scene.out / 'protocol.json'),
                                            'model_sha256': endpoints})
    scene.load_cuda()
    detail, context, contrasts, totals = [], [], [], []
    for seed in matrix.SEEDS:
        root = scene.out / f'seed{seed}'
        by_arm = {}
        for case in matrix.CASES:
            branch = root / case
            score_endpoint(scene, branch)
            reads = read_csv(branch / 'text.csv')
            refs = {int(row['frame']): row for row in read_csv(branch / 'context.csv')}
            if case == 'AA':
                baseline = refs
            delta = [float(row['off_target_psnr_db']) - float(baseline[f]['off_target_psnr_db'])
                     for f, row in refs.items()]
            detail.extend({'seed': seed, 'case': case, **row} for row in reads)
            context.extend({'seed': seed, 'case': case, **row, 'off_target_delta_db': d}
                           for row, d in zip(refs.values(), delta))
            by_arm[case] = {word: {'exact': sum(int(r['exact']) for r in reads if r['target'] == word),
                                   'cer': float(np.mean([float(r['cer']) for r in reads if r['target'] == word]))}
                            for word in scene.words}
            receipt = read(branch / 'receipt.json')
            split = receipt['split']
            totals.append({'seed': seed, 'case': case,
                           **{f'{word}_exact': by_arm[case][word]['exact'] for word in scene.words},
                           'mean_context_delta_db': float(np.mean(delta)), 'worst_context_delta_db': min(delta),
                           'guard_pass': bool(np.mean(delta) >= -.10 and min(delta) >= -.50),
                           'realized_splits': split['realized_splits'] if split else 0,
                           'split_failed': split['failed'] if split else False,
                           **{key: receipt[key] for key in ('replay_seconds', 'peak_allocated_bytes',
                                                           'peak_reserved_bytes', 'gaussians')}})
            print(f'{scene.name} {seed}/{case} scored', flush=True)
        for idx, word in enumerate(scene.words):
            for name, weights in CONTRASTS.items():
                rows = [(by_arm[arm + 'A' if idx == 0 else 'A' + arm][word], weight)
                        for arm, weight in weights.items()]
                contrasts.append({'seed': seed, 'target': word, 'contrast': name,
                                  'exact_delta': sum(row['exact'] * w for row, w in rows),
                                  'cer_delta': sum(row['cer'] * w for row, w in rows)})
    for filename, rows in [('per_seed.csv', totals), ('text_scores.csv', detail),
                           ('context_scores.csv', context), ('contrasts.csv', contrasts)]:
        csv_rows(scene.out / filename, rows)
    write(scene.out / 'decision.json', {'scene': scene.name, 'scope': 'object-context pilot', 'endpoints': len(endpoints),
                                       'branches_passing_context_guard': sum(r['guard_pass'] for r in totals),
                                       'branches_with_failed_split': sum(r['split_failed'] for r in totals),
                                       'formal_timed_confirmation': False,
                                       'scores_sha256': {p: sha(scene.out / p) for p in
                                                         ('per_seed.csv', 'text_scores.csv', 'context_scores.csv',
                                                          'contrasts.csv', 'score_release.json')}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('seal', 'train', 'score', 'run'))
    parser.add_argument('scenes', nargs='+', choices=tuple(SOURCES))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--sealed-runner', type=Path, help='Original runner snapshot for score-only recovery')
    args = parser.parse_args()
    if args.sealed_runner is not None and args.mode != 'score':
        parser.error('--sealed-runner requires score-only mode')
    cv2.setNumThreads(2)
    scenes = []
    for name in args.scenes:
        out = args.output / name
        out.mkdir(parents=True, exist_ok=True)
        scene = Scene(name, out, args.sealed_runner)
        print(f'{name}: sealed {len(scene.frames)} fit cameras and 25 context cameras', flush=True)
        scenes.append(scene)
    if args.mode in ('train', 'run'):
        for scene in scenes:
            train(scene)
    if args.mode in ('score', 'run'):
        for scene in scenes:
            score(scene)
