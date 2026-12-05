"""Run and audit the Stage 5 replacement panel with complete policy timing."""

from argparse import ArgumentParser
from collections import Counter
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
import torch
from gsplat.rendering import rasterization
from scipy.spatial import cKDTree

import evaluate_split_or_rescan_stage5_room_folds as folds
import measure_split_or_rescan_stage5_features as features
import run_split_or_rescan_stage5 as policy
import run_split_or_rescan_stage5_courtyard as courtyard
import run_split_or_rescan_stage5_matrix as matrix
import screen_split_or_rescan_stage5_panel as screener
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_text_freeze import schedule_events
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, f32, optimizers_for, render, restore, save_state, update
from score_split_or_rescan_stage2 import centered_crop, cer
from score_split_or_rescan_stage3 import crop_score, psnr, room_mask
from screen_split_or_rescan_stage5_third_room import transcript


OUT_ROOT = Path('results/split_or_rescan')
MODEL_PATH = OUT_ROOT / 'stage5_frozen_20261202/frozen_model.json'
MODEL_SHA = '3119f1c31a8e7b73ecff50f60d266af25c8f476027c49bc018c2bfad40eb2e65'
REGISTRATION = Path('docs/STAGE5_TIMED_PANEL_V2_20261202_LOCK.json')
QUEUE_PATH = Path('docs/STAGE5_TIMED_PANEL_V2_20261202_QUEUE.json')
WARM = 1601
SIZE = screener.SIZE
WIDTH_POLICIES = {'split', 'targeted', 'combined', 'wide', 'coverage'}
FULL_FEATURE_POLICIES = {'frozen_predictor', 'frequency', 'residual_targeted'}


def verify_registration():
    lock = read(REGISTRATION)
    for path, digest in lock['sha256'].items():
        matrix.check_file(Path(path), digest)
    return sha(REGISTRATION)


def sort_fit(rng, frames, count):
    return np.concatenate([rng.permutation(frames) for _ in range((count + len(frames) - 1) // len(frames))])[:count]


def mask_from_quad(quad, size, pad):
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 1)
    return cv2.dilate(mask, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) if pad else mask


class QualifiedRoom:
    """Metric-scaled Archive wrapper matching the Stage 5 Courtyard/Bookstores recipe."""

    def __init__(self, qualification, *, load_fit_images=True):
        self.qualification = qualification
        q = read(qualification / 'decision.json')
        self.qualified = q
        matrix.require(q.get('qualified'), f'Unqualified archive: {q.get("issues")}')
        matrix.check_file(Path(screener.__file__), q['screen_script_sha256'])
        matrix.check_file(MODEL_PATH, MODEL_SHA)
        for name, digest in q['artifact_sha256'].items():
            matrix.check_file(qualification / name, digest)
        for name, digest in q['source_sha256'].items():
            matrix.check_file(Path(name), digest)

        self.archive = screener.Archive(q['scene'])
        for frame, digest in q['image_sha256'].items():
            matrix.check_file(self.archive.source_image(int(frame)), digest)

        self.scene = q['scene']
        self.slug = q['room_slug']
        self.size = SIZE
        self.roles = q['roles']
        self.names = tuple(q['panels'])
        self.fit = list(q['fit'])
        self.room = list(q['room'])
        self.capture = q['capture']
        self.scale = float(q['metric_scale']['meters_per_colmap_unit'])
        self.pose4 = {f: p.copy() for f, p in self.archive.w2c.items()}
        for p in self.pose4.values():
            p[:3, 3] *= self.scale
        self.poses = {f: p[:3] for f, p in self.pose4.items()}
        self.max_frame_id = max(self.archive.frame_ids)
        eye = np.eye(4)
        self.pose_array = np.stack([self.pose4.get(i, eye) for i in range(self.max_frame_id + 1)])
        self.k = np.array(q['new_k_opencv'], dtype=np.float64)
        self.k[:2, 2] += 0.5
        self.view_t = {f: f32(p) for f, p in self.pose4.items()}
        self.native_t = f32(self.k)
        self.records = {side: {r['frame']: r for r in rows} for side, rows in read(qualification / 'screen.json').items()}
        self.quads = {side: np.array(read(qualification / f'{side}_pose.json')['quad_world'], dtype=np.float64) * self.scale
                      for side in self.names}
        self.images = {f: torch.from_numpy(self.archive.rgb(f)).cuda() for f in self.fit} if load_fit_images else {}
        self.support = {s: [((self.view_t[f], self.native_t, None, None), self.size,
                             torch.from_numpy(mask_from_quad(self.quad(s, f), self.size, 3) > 0).cuda())
                            for f in self.fit_views(s)[:5]] for s in self.names}

    def fit_views(self, side):
        return sorted([f for f in self.fit if f in self.records[side]],
                      key=lambda f: -self.records[side][f]['width_px'])

    def quad(self, side, frame):
        return np.asarray(self.records[side][frame]['quad'], dtype=np.float64)

    def fit_sample(self, frame):
        return self.view_t[frame], self.native_t, self.images[frame][None].float() / 255.0, None

    def window(self, side, frame):
        q = self.quad(side, frame)
        x, y, w, h = cv2.boundingRect(q.astype(np.float32))
        x0, y0 = max(0, x - 18), max(0, y - 18)
        x1, y1 = min(self.size[0], x + w + 18), min(self.size[1], y + h + 18)
        k = self.k.copy()
        k[:2, 2] -= [x0, y0]
        return (x0, y0, x1, y1), f32(k), (x1 - x0, y1 - y0)

    def photo_sample(self, side, frame):
        (x0, y0, x1, y1), k, size = self.window(side, frame)
        mask = mask_from_quad(self.quad(side, frame) - [x0, y0], size, 7)
        inner = cv2.erode(mask, np.ones((11, 11), np.uint8))
        rgb = f32(self.archive.rgb(frame)[y0:y1, x0:x1])[None] / 255.0
        return (self.view_t[frame], k, rgb,
                (np.s_[:, :], torch.from_numpy(mask > 0).cuda(), torch.from_numpy(inner > 0).cuda())), size

    def initial(self):
        ids, xyz, rgb = self.archive.fit_colmap_points(self.fit)
        matrix.require(ids.tolist() == self.qualified['fit_only_point_ids'], 'Changed fit-only point IDs')
        xyz = xyz * self.scale
        distances, _ = cKDTree(xyz).query(xyz, k=4)
        scales = np.sqrt(np.mean(distances[:, 1:] ** 2, axis=1)).clip(0.0015, 0.15)
        return xyz, rgb / 255.0, scales

    def measure(self, state, seed, params):
        answer = []
        setup_started = perf_counter()
        pos = {f: np.linalg.inv(self.pose4[f])[:3, 3] for f in self.archive.frame_ids}
        k_arr = np.broadcast_to(self.k, (self.max_frame_id + 1, 3, 3))
        setup_seconds = perf_counter() - setup_started
        state_sha = sha(state)
        for side in self.names:
            start = perf_counter()
            shared = setup_seconds if side == self.names[0] else 0.0
            views = self.fit_views(side)
            candidates, distinct = features.select_views(self.quads[side], views, self.pose_array, k_arr, pos, self.size)
            matrix.require(candidates, f'No fit-only geometry on {side}')
            best_width_fraction = max(r[0] for r in candidates) / self.size[0]
            width_seconds = shared + perf_counter() - start
            chosen = [r[1] for r in distinct]
            chosen += [f for f in views if f not in chosen]
            chosen = chosen[:6]
            observed, digests = [], {}
            fit_quad = self.quads[side]
            for f in chosen:
                row = features.measure_view(params, self.pose4[f], self.k, self.images[f].cpu().numpy(),
                                            self.quad(side, f), None, fit_quad)
                digests[str(f)] = self.qualified['image_sha256'][str(f)]
                if row is not None:
                    observed.append({'frame': f, **row})
            matrix.require(observed and candidates, f'No fit-only feature measurements on {side}')
            torch.cuda.synchronize()
            answer.append({
                'recipe': 'matched', 'session': self.slug, 'seed': seed, 'artifact': side,
                'roi': 'fit_only_svd', 'checkpoint_sha256': state_sha,
                'best_width_fraction': best_width_fraction, 'width_seconds': width_seconds,
                'visible_directions': len(distinct), 'initial_rgb_sha256': digests, 'per_view': observed,
                **{key: features.avg(observed, key) for key in
                   ('stroke_px', 'sharpness', 'residual', 'foreground_weight_share', 'footprint_over_stroke', 'large_weight_share')},
                'feature_seconds': shared + perf_counter() - start,
            })
        return answer

    @torch.no_grad()
    def ed_shift(self, side, params):
        f0 = self.fit_views(side)[0]
        cols, _, _ = rasterization(
            means=params['means'], quats=params['quats'], scales=params['scales'].exp(),
            opacities=params['opacities'].sigmoid(), colors=params['sh0'],
            viewmats=self.view_t[f0][None], Ks=self.native_t[None],
            width=self.size[0], height=self.size[1], sh_degree=0, packed=True,
            near_plane=0.2, far_plane=20.0, render_mode='RGB+ED',
        )
        ed = cols[0, :, :, 3].cpu().numpy()
        ds = ed[mask_from_quad(self.quad(side, f0), self.size, 0) > 0]
        ds = ds[ds > 0.2]
        if not len(ds):
            return 0.0
        c_cam = (self.poses[f0][:3, :3] @ self.quads[side].mean(0) + self.poses[f0][:3, 3])[2]
        return float(np.clip(c_cam - float(np.median(ds)), 0.0, 0.05))

    def load_scores(self):
        self.room_rgb = {f: f32(self.archive.rgb(f))[None] / 255.0 for f in self.room}
        k = self.k.copy()
        k[:2, 2] -= 0.5
        self.room_masks = {f: torch.from_numpy(np.logical_and.reduce(
            [room_mask(self.size, self.poses[f], k, q) for q in self.quads.values()])).cuda() for f in self.room}
        matrix.require(all(bool(m.any()) for m in self.room_masks.values()), 'Empty off-target room mask')

    @torch.no_grad()
    def detail(self, folder, params, horizon):
        scores = []
        for side in self.names:
            cfg = self.qualified['targets'][side]
            bright = bool(cfg['bright'])
            for f in self.roles[side]['score']:
                row = self.records[side][f]
                (x0, y0, _, _), k, size = self.window(side, f)
                pred, _, _ = render(params, self.view_t[f], k, size)
                g = cv2.cvtColor((pred[0].clamp(0, 1) * 255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
                shift = np.eye(3)
                shift[:2, 2] = [x0, y0]
                dims = tuple(row['crop_size'])
                patch = centered_crop(g, np.asarray(row['crop_h']) @ shift, dims)
                source = self.qualification / f'{side}_{f:04d}.png'
                matrix.check_file(source, row['reference_crop_sha256'])
                ref = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
                path = folder / f'{side}_{f:04d}.png'
                cv2.imwrite(str(path), patch)
                metrics = crop_score(path, ref, np.ones(dims[::-1], bool), row['answer'])
                raw = transcript(patch, bright=bright)
                metrics.update(ocr_raw=raw, ocr_exact=int(raw == row['answer']), cer=cer(raw, row['answer']),
                               crop_sha256=sha(path))
                scores.append({'side': side, 'frame': f, 'text': 'line', 'answer': row['answer'],
                               'horizon': horizon, 'reference_sha256': sha(source), 'render': str(path), **metrics})
        return scores

    @torch.no_grad()
    def room_score(self, params, folder):
        results = []
        for f, mask in self.room_masks.items():
            pred, _, _ = render(params, self.view_t[f], self.native_t, self.size)
            err = (pred[0].clamp(0, 1) - self.room_rgb[f][0]).square().mean(dim=-1)
            results.append({'frame': f, 'off_target_psnr_db': psnr(float(err[mask].mean())),
                            'full_view_psnr_db': psnr(float(err.mean())), 'valid_pixels': int(mask.sum())})
        return results


def warm(room, seed, folder, initial):
    folder.mkdir(exist_ok=True, parents=True)
    state = folder / 'state.pt'
    receipt = folder / 'warm.json'
    if receipt.exists():
        rec = read(receipt)
        matrix.check_file(folder / 'warm.csv', rec['schedule_sha256'])
        return matrix.check_file(state, rec['checkpoint_sha256'])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    xyz, rgb, scales = initial
    cap = matrix.CAP
    repeat = max(cap - len(xyz), 0)
    ids = np.r_[rng.permutation(len(xyz))[:cap], rng.choice(len(xyz), repeat)]
    points = xyz[ids].copy()
    if repeat:
        points[-repeat:] += rng.normal(0.0, 0.22 * scales[ids[-repeat:], None], size=(repeat, 3))
    params = torch.nn.ParameterDict({
        'means': f32(points),
        'scales': f32(np.repeat(np.log(scales[ids, None] * 0.75), 3, axis=1)),
        'quats': f32(np.tile([1.0, 0.0, 0.0, 0.0], (cap, 1))),
        'opacities': f32(np.full(cap, -1.1)),
        'sh0': f32(((rgb[ids] - 0.5) / 0.28209479177387814)[:, None]),
        'shN': f32(np.zeros((cap, 0, 3))),
    })
    opt = optimizers_for(params)
    started = perf_counter()
    events = []
    for i, f in enumerate(sort_fit(rng, room.fit, WARM)):
        events.append({'step': i, 'frame': int(f), 'loss': update(i, params, opt, room.fit_sample(int(f)), room.size)})
        if (i + 1) % 400 == 0:
            print(f'{room.slug} {seed} warm {i + 1}/{WARM}', flush=True)
    torch.cuda.synchronize()
    matrix.require(np.isfinite([e['loss'] for e in events]).all(), 'Nonfinite warm training')
    save_state(state, params, opt, {}, rng, WARM - 1)
    csv_rows(folder / 'warm.csv', events)
    write(receipt, {
        'checkpoint_sha256': sha(state), 'initial_unique_points': len(xyz), 'gaussians': cap,
        'seconds': perf_counter() - started, 'schedule_sha256': sha(folder / 'warm.csv'),
    })
    return state


def freeze_choices(out, rows, room, frozen):
    folds.ROOMS[room.slug] = (out, room.names)
    packet_path = out / 'choices.json'
    feature_sha = sha(out / 'features.json')
    if packet_path.exists():
        packet = read(packet_path)
        matrix.require(packet['features_sha256'] == feature_sha, 'Changed feature packet')
        matrix.require(packet['frozen_model_sha256'] == MODEL_SHA, 'Changed candidate model')
        return packet['cases']
    started = perf_counter()
    profs = folds.profiles(rows, room.slug)
    _, guarded, forecasts = folds.ridge_choices(room.slug, profs, frozen['model'])
    choices = {'frozen_predictor': guarded}
    decision_seconds = {'frozen_predictor': perf_counter() - started}
    for name in folds.BASELINES:
        started = perf_counter()
        if name == 'native':
            choices[name] = 'AA'
        else:
            # The pinned comparator computes its choice from both target profiles.
            profiles = folds.profiles(rows, room.slug)
            choices[name] = folds.baseline_cases(room.slug, profiles)[name]
        decision_seconds[name] = perf_counter() - started
    freeze(packet_path, {
        'frozen_model_sha256': MODEL_SHA, 'profiles': profs, 'cases': choices, 'forecasts': forecasts,
        'features_sha256': feature_sha, 'primary_baseline_set': list(folds.BASELINES),
        'decision_seconds': decision_seconds,
        'development_strongest': 'targeted',
        'gate': {'lead_exact': 1, 'native_loss_allowed': 0, 'require_selected_guards_each_seed': True},
    })
    return choices


def action_charge(receipt, target_features, decision_seconds, name):
    matrix.require(len(target_features) == 2, 'A charge requires two serial target measurements')
    replay = float(receipt['replay_seconds'])
    capture = float(receipt['capture']['archive_seconds'])
    online = 0.0
    if name in WIDTH_POLICIES:
        online = fsum(float(row['width_seconds']) for row in target_features.values())
    if name in FULL_FEATURE_POLICIES:
        online = fsum(float(row['feature_seconds']) for row in target_features.values())
    parts = (replay, capture, online, float(decision_seconds))
    matrix.require(all(isfinite(value) and value >= 0 for value in parts), 'Invalid action charge')
    return dict(replay_seconds=replay, archive_seconds=capture, online_feature_seconds=online,
                decision_seconds=float(decision_seconds), charged_seconds=fsum(parts))


def replay_branch(room, root, seed, case, state, schedule, rng):
    arm = root / case
    done = arm / 'receipt.json'
    if done.exists():
        rec = read(done)
        matrix.require(rec['start_sha256'] == sha(state), f'Changed replay start {arm}')
        for name, digest in rec['sha256'].items():
            matrix.check_file(arm / name, digest)
        return
    arm.mkdir(exist_ok=True)
    idx = 0 if case[1] == 'A' else 1
    side, action = room.names[idx], case[idx]
    role = 'wide' if action == 'E' else 'targeted'
    frames = room.roles[side][role] if action in 'CDE' else []
    cap_s = room.capture[f'{side}_{role}']['archive_seconds'] if frames else 0.0
    ptr = {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    params, opt, _ = restore(state, rng)
    photos = {f: room.photo_sample(side, f) for f in frames}
    if action != 'A':
        parents = matrix.rank_parents(params, room.support[side], np.ones(matrix.CAP, bool), matrix.SPLITS)
        rank = (params['opacities'].sigmoid() * params['scales'].exp().amax(dim=1).square()).detach().cpu().numpy().argsort()
        donors = rank[~np.isin(rank, parents)][:matrix.SPLITS]
    if frames:
        means = params['means'].detach().cpu().numpy()
        scales = params['scales'].exp().amax(1).detach().cpu().numpy()
        shift = room.ed_shift(side, params)
        points, logs, quats, suppression = courtyard.build_slab(room, side, means, scales, shift)
        split_rows = np.r_[parents, donors]
        suppression = suppression[~np.isin(suppression, split_rows)]
        pool_ids = rank[~np.isin(rank, np.r_[suppression, split_rows])][:len(points)]
        matrix.require(len(pool_ids) == len(points), 'Insufficient slab donor rows')
        pool = torch.as_tensor(pool_ids, device='cuda')
        dist = np.linalg.norm(means - room.quads[side].mean(0), axis=1)
        protected = ((((scales > 0.25) & (dist > 0.75)) | (scales > 1.0)) & ~np.isin(np.arange(matrix.CAP), pool_ids))
        frozen_rows = torch.as_tensor(np.flatnonzero(protected), device='cuda')
        ptr = {
            'ed_shift_m': shift, 'photo_slab_rows': pool_ids.tolist(),
            'suppressed_rows': suppression.tolist(), 'photo_protected_rows': int(protected.sum()),
        }
    split = action in 'BD'
    if split:
        matrix.install_split(params, opt, parents, donors)
    if frames:
        courtyard.lock_slab(params, pool, suppression, points, logs, quats)
        with torch.no_grad():
            params['opacities'][pool] = -0.2
            params['sh0'][pool] = 0.0
    events = []
    for step, (kind, f) in enumerate(schedule_events(schedule, frames, matrix.PROTOCOL), WARM):
        if kind == 'extra_targeted':
            sample, size = photos[f]
            loss = courtyard.photo_update(step, params, opt, sample, size, frozen_rows)
        else:
            loss = update(step, params, opt, room.fit_sample(f), room.size)
        if frames:
            courtyard.lock_slab(params, pool, suppression, points, logs, quats)
        events.append({'step': step, 'role': kind, 'frame': f, 'loss': loss})
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    peak_alloc = torch.cuda.max_memory_allocated()
    peak_res = torch.cuda.max_memory_reserved()
    matrix.verify_timeline(events, schedule, frames, WARM)
    matrix.require(np.isfinite([e['loss'] for e in events]).all(), 'Nonfinite replay')
    csv_rows(arm / 'updates.csv', events)
    torch.save({k: v.detach().cpu() for k, v in params.items()}, arm / 'model.pt')
    write(done, {
        'seed': seed, 'case': case, 'start_sha256': sha(state), 'gaussians': matrix.CAP,
        'frames': frames, 'capture': {'archive_seconds': cap_s, 'source': 'matched source-video presentation timestamps'},
        'charged_seconds': elapsed + cap_s, 'replay_seconds': elapsed,
        'peak_allocated_bytes': peak_alloc, 'peak_reserved_bytes': peak_res,
        'split': {'parent_ids': parents.tolist(), 'donor_ids': donors.tolist()} if split else {},
        'photo_slab_rows': [], 'suppressed_rows': [], **ptr,
        'sha256': {n: sha(arm / n) for n in ('updates.csv', 'model.pt')},
    })
    print(f'{room.slug} {seed}/{case}: {elapsed + cap_s:.1f} s', flush=True)


def run_room_training(qual_dir, out):
    """Run warm checkpoints, fit-only features, sealed choices, and 27 model.pt endpoints WITHOUT scoring."""
    registration_sha = verify_registration()
    roster_path = out.parent / 'roster_seal.json'
    roster = read(roster_path)
    room_entry, = [item for item in roster['rooms'] if item['room_slug'] == out.name]
    matrix.require(roster['registration_sha256'] == registration_sha and len(roster['rooms']) == 6,
                   'Training requires the registered six-room roster')
    matrix.check_file(qual_dir / 'decision.json', room_entry['decision_sha256'])
    frozen = read(MODEL_PATH)
    matrix.require(frozen['budgets'] == policy.BUDGET and frozen['min_gain'] == policy.MIN_GAIN, 'Threshold mismatch')
    out.mkdir(parents=True, exist_ok=True)
    room = QualifiedRoom(qual_dir, load_fit_images=True)
    freeze(out / 'protocol.json', {
        **matrix.PROTOCOL,
        'cases': list(matrix.CASES), 'panels': list(room.names), 'seeds': list(matrix.SEEDS),
        'scene': room.scene, 'room_slug': room.slug, 'roles': room.roles, 'fit': room.fit, 'room': room.room,
        'capture': room.capture, 'size': list(SIZE), 'warm': WARM, 'development_only': False,
        'score_release': 'all 6 panel rooms trained and policy choices frozen first',
        'qualification': str(qual_dir),
        'qualification_sha256': sha(qual_dir / 'decision.json'),
        'roster_sha256': sha(roster_path), 'registration_sha256': registration_sha,
        'frozen_model_sha256': MODEL_SHA,
        'script_sha256': {p: sha(Path(p)) for p in (
            __file__, screener.__file__, matrix.__file__, policy.__file__,
            folds.__file__, features.__file__, courtyard.__file__,
        )},
    })
    initial = room.initial()
    all_features = []
    warm_inputs = {}
    for seed in sorted(matrix.SEEDS):
        root = out / f'seed{seed}'
        state = warm(room, seed, root, initial)
        rng = np.random.default_rng(seed + 500)
        ordered = sort_fit(rng, room.fit, 1100).tolist()
        sched_path = root / 'schedule.json'
        if not sched_path.exists():
            write(sched_path, {'core': ordered[:1000], 'extra': ordered[1000:]})
        schedule = read(sched_path)
        p, opt, _ = restore(state, rng)
        feat_path = root / 'features.json'
        if not feat_path.exists():
            write(feat_path, room.measure(state, seed, p))
        rows = read(feat_path)
        all_features.extend(rows)
        del p, opt
        warm_inputs[seed] = root, state, schedule, rng
    write(out / 'features.json', all_features)
    freeze_choices(out, all_features, room.slug, frozen)
    for seed, (root, state, schedule, rng) in warm_inputs.items():
        for case in matrix.CASES:
            replay_branch(room, root, seed, case, state, schedule, rng)
    print(f'{room.slug}: choices frozen and all 27 model.pt endpoints trained (scores withheld).', flush=True)


def score_room(qual_dir, out):
    room = QualifiedRoom(qual_dir, load_fit_images=False)
    choices = read(out / 'choices.json')
    endpoints = {f'{seed}/{case}': read(out / f'seed{seed}/{case}/receipt.json')['sha256']['model.pt']
                 for seed in matrix.SEEDS for case in matrix.CASES}
    freeze(out / 'score_release.json', {
        'choices_sha256': sha(out / 'choices.json'),
        'qualification_sha256': sha(qual_dir / 'decision.json'),
        'endpoints_sha256': endpoints,
    })
    room.load_scores()
    for seed in sorted(matrix.SEEDS):
        for case in matrix.CASES:
            arm = out / f'seed{seed}/{case}'
            receipt = read(arm / 'receipt.json')
            model = matrix.check_file(arm / 'model.pt', receipt['sha256']['model.pt'])
            if {'detail.csv', 'room.csv'} <= set(receipt['sha256']):
                continue
            params = torch.load(model, map_location='cuda', weights_only=True)
            matrix.score_endpoint(arm, room, params)
            for p in arm.iterdir():
                if p.is_file() and p.name != 'receipt.json':
                    receipt['sha256'][p.name] = sha(p)
            write(arm / 'receipt.json', receipt)
    matrix.aggregate(out, room.names)
    files = {p.relative_to(out).as_posix(): sha(p)
             for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'verification.json'}
    write(out / 'verification.json', {'branches': len(matrix.SEEDS) * len(matrix.CASES), 'sha256': files})
    audit_room(qual_dir, out)
    evaluate_single_room(out, room.slug, room.names, choices)


def audit_room(qual_dir, out):
    protocol = read(out / 'protocol.json')
    room = QualifiedRoom(qual_dir, load_fit_images=False)
    release = read(out / 'score_release.json')
    matrix.require(sha(out / 'choices.json') == release['choices_sha256'], 'Edited choices')
    matrix.require(sha(qual_dir / 'decision.json') == release['qualification_sha256'], 'Edited qual')
    q = room.qualified
    vts = {int(r['frame']): r for r in read(room.archive.data / 'video_timestamps.json')['frames']}
    fit = set(protocol['fit'])
    room_set = set(protocol['room'])
    package = {f for s in protocol['panels'] for r in ('targeted', 'wide', 'score') for f in protocol['roles'][s][r]}
    unused = set(q['unused_frames'])
    matrix.require(not (fit & room_set) and not (fit & package) and not (room_set & package), 'Role overlap')
    matrix.require(len(fit | room_set | package | unused) == room.archive.n_frames, 'Omitted frames')
    for p, dig in protocol['script_sha256'].items():
        matrix.check_file(Path(p), dig)
    matrix.check_file(MODEL_PATH, protocol['frozen_model_sha256'])
    ver = read(out / 'verification.json')
    for rel, dig in ver['sha256'].items():
        matrix.check_file(out / rel, dig)
    per_seed = {(int(r['seed']), r['case']): r for r in policy.rows(out / 'per_seed.csv')}
    matrix.require(len(per_seed) == ver['branches'] == 27, 'Incorrect branch count')

    checks = []
    for seed in sorted(matrix.SEEDS):
        root = out / f'seed{seed}'
        warm_rec = read(root / 'warm.json')
        state = root / 'state.pt'
        matrix.require(sha(state) == warm_rec['checkpoint_sha256'] and warm_rec['gaussians'] == 120064, 'Warm mismatch')
        matrix.require(all(int(r['frame']) in fit for r in policy.rows(root / 'warm.csv')), 'Non-fit warm')
        sched = read(root / 'schedule.json')
        matrix.require(set(sched['core'] + sched['extra']) <= fit, 'Non-fit schedule')
        base = {r['frame']: r for r in policy.rows(root / 'AA/room.csv')}
        matrix.require(set(map(int, base)) == room_set and len(base) == 25, 'Room views != 25')
        for frow in read(root / 'features.json'):
            matrix.require(frow['checkpoint_sha256'] == warm_rec['checkpoint_sha256'], 'Feature ckpt mismatch')
            matrix.require(set(map(int, frow['initial_rgb_sha256'])) <= fit, 'Feature non-fit frame')
        for case in matrix.CASES:
            arm = root / case
            rec = read(arm / 'receipt.json')
            summary = per_seed[seed, case]
            matrix.require(rec['start_sha256'] == warm_rec['checkpoint_sha256'], 'Start mismatch')
            matrix.require(rec['sha256']['model.pt'] == release['endpoints_sha256'][f'{seed}/{case}'], 'Release mismatch')
            idx = 0 if case[1] == 'A' else 1
            side, action = protocol['panels'][idx], case[idx]
            role = 'wide' if action == 'E' else 'targeted'
            has_photo = action in 'CDE'
            expected_frames = protocol['roles'][side][role] if has_photo else []
            matrix.require(rec['frames'] == expected_frames, 'Photo frames mismatch')
            if has_photo:
                span = max(vts[f]['timestamp_pos_s'] for f in expected_frames) - min(vts[f]['timestamp_pos_s'] for f in expected_frames)
                matrix.require(isclose(rec['capture']['archive_seconds'], span) and 0 < span <= 4.0, 'Capture span mismatch')
            else:
                matrix.require(rec['capture']['archive_seconds'] == 0.0, 'Unexpected capture charge')
            splits = rec.get('split', {})
            pids, dids = splits.get('parent_ids', []), splits.get('donor_ids', [])
            if any(c in 'BD' for c in case):
                matrix.require(len(pids) == len(dids) == 16 and len(set(pids) | set(dids)) == 32, 'Split count mismatch')
            else:
                matrix.require(not pids, 'Unexpected split')
            if has_photo:
                pool = set(rec['photo_slab_rows'])
                sup = set(rec['suppressed_rows'])
                sp = set(pids) | set(dids)
                matrix.require(pool and not (pool & sup) and not (pool & sp) and not (sup & sp) and 0 <= rec['ed_shift_m'] <= 0.05,
                               'Slab/suppression/ed_shift violation')
            obs = {r['frame']: r for r in policy.rows(arm / 'room.csv')}
            matrix.require(set(obs) == set(base) and all(r['valid_pixels'] == base[f]['valid_pixels'] for f, r in obs.items()),
                           'Room score mask mismatch')
            deltas = [float(r['off_target_psnr_db']) - float(base[f]['off_target_psnr_db']) for f, r in obs.items()]
            avg, worst = mean(deltas), min(deltas)
            matrix.require(isclose(avg, float(summary['room_mean_delta_db']), abs_tol=1e-9)
                           and isclose(worst, float(summary['room_worst_delta_db']), abs_tol=1e-9)
                           and (avg >= -0.1 and worst >= -0.5) == (summary['room_pass'] == 'True'), 'Room guard mismatch')
            det = policy.rows(arm / 'detail.csv')
            for side in protocol['panels']:
                side_rows = [r for r in det if r['side'] == side]
                matrix.require(sum(int(r['ocr_exact']) for r in side_rows) == int(summary[f'{side}_exact'])
                               and len(side_rows) == 2, 'Text exact count mismatch')
                for sr in side_rows:
                    rf = int(sr['frame'])
                    matrix.require(sr['reference_sha256'] == room.records[side][rf]['reference_crop_sha256'], 'Crop ref mismatch')
                    matrix.check_file(arm / f'{side}_{rf:04d}.png', sr['crop_sha256'])
            checks.append({'seed': seed, 'case': case, 'room_pass': avg >= -0.1 and worst >= -0.5,
                           'action_time_pass': rec['charged_seconds'] <= 180.0})
    write(out / 'matrix_audit.json', {'receipt_sha256': sha(out / 'verification.json'), 'branches': len(checks), 'checks': checks})


def evaluate_single_room(out, slug, names, choices_packet):
    by_sc = policy.unique(policy.rows(out / 'per_seed.csv'), 'seed', 'case')
    feats = read(out / 'features.json')
    matrix.require(set(choices_packet['decision_seconds']) == {'frozen_predictor', *folds.BASELINES},
                   'Missing sealed policy decision timing')
    features_by_seed = {seed: {r['artifact']: r for r in feats if int(r['seed']) == seed} for seed in matrix.SEEDS}
    matrix.require(all(set(rows) == set(names) for rows in features_by_seed.values())
                   and len(feats) == 2 * len(matrix.SEEDS), 'Incomplete online feature timing')
    cases = choices_packet['cases']
    per_seed_rows, policy_rows = [], []

    def eval_case(case, name):
        rows = []
        for seed in sorted(matrix.SEEDS):
            r = by_sc[str(seed), case]
            base = by_sc[str(seed), 'AA']
            rec = read(out / f'seed{seed}/{case}/receipt.json')
            raw = sum(int(r[f'{s}_exact']) for s in names)
            nat = sum(int(base[f'{s}_exact']) for s in names)
            decision = 0.0 if name == 'timed_oracle' else choices_packet['decision_seconds'][name]
            charge = action_charge(rec, features_by_seed[seed], decision, name)
            cap_s = charge['archive_seconds']
            r_pass = r['room_pass'] == 'True'
            t_pass = charge['charged_seconds'] <= 180.0
            c_pass = (cap_s == 0.0 and not rec['frames']) or (0.0 < cap_s <= 4.0 and bool(rec['frames']))
            elig = r_pass and t_pass and c_pass
            rows.append({
                'room': slug, 'seed': seed, 'case': case, 'raw_exact': raw, 'native_exact': nat,
                'eligible': elig, 'room_pass': r_pass, 'runtime_pass': t_pass, 'capture_pass': c_pass,
                **charge,
                'room_mean_db': float(r['room_mean_delta_db']), 'room_worst_db': float(r['room_worst_delta_db']),
                'room_worst_frame': int(r['room_worst_frame']),
                'raw_diff_vs_native': raw - nat,
                **{f'{side}_diff_vs_native': int(r[f'{side}_exact']) - int(base[f'{side}_exact']) for side in names},
                'effective_exact': raw if elig else nat,
            })
        every = all(x['eligible'] for x in rows)
        return rows, {
            'room': slug, 'case': case,
            'raw_exact': sum(x['raw_exact'] for x in rows),
            'guarded_exact': sum(x['raw_exact'] for x in rows) if every else sum(x['native_exact'] for x in rows),
            'native_exact': sum(x['native_exact'] for x in rows),
            'score_count': 12, 'every_guard': every, 'eligible_seeds': sum(x['eligible'] for x in rows),
            'min_mean_db': min(x['room_mean_db'] for x in rows), 'min_view_db': min(x['room_worst_db'] for x in rows),
            'max_charged_seconds': max(x['charged_seconds'] for x in rows), 'archive_seconds': rows[0]['archive_seconds'],
        }

    eval_cache = {c: eval_case(c, 'timed_oracle') for c in matrix.CASES}
    eligible_cases = [case for case in matrix.CASES if eval_cache[case][1]['every_guard']]
    oracle_case = max(eligible_cases, key=lambda case: eval_cache[case][1]['guarded_exact'], default='AA')
    tied_oracle = [c for c in matrix.CASES if eval_cache[c][1]['every_guard'] and eval_cache[c][1]['guarded_exact'] == eval_cache[oracle_case][1]['guarded_exact']]

    for pname in ('frozen_predictor', *folds.BASELINES, 'timed_oracle'):
        if pname == 'timed_oracle':
            chosen = oracle_case
            rows, psum = eval_cache[chosen]
        else:
            chosen = cases[pname]
            rows, psum = eval_case(chosen, pname)
        for x in rows:
            per_seed_rows.append({'policy': pname, **x})
        policy_rows.append({'policy': pname, **psum, 'oracle_tied_cases': ','.join(tied_oracle) if pname == 'timed_oracle' else ''})
    policy.table(out / 'policy_scores.csv', policy_rows)
    policy.table(out / 'policy_per_seed.csv', per_seed_rows)


def seal_roster(panel_dir, spec_paths):
    """Seal 6 qualified independent rooms BEFORE any GPU training."""
    panel_dir.mkdir(parents=True, exist_ok=True)
    matrix.check_file(MODEL_PATH, MODEL_SHA)
    registration_sha = verify_registration()
    queue_scenes = [r['scene'] for r in read(QUEUE_PATH)['screen_in_order']]
    roster = []
    seen_scenes = set()
    for qdir in spec_paths:
        q = read(qdir / 'decision.json')
        matrix.require(q.get('qualified'), f'{qdir} not qualified')
        scene = q['scene']
        matrix.require(scene in queue_scenes and scene not in seen_scenes, f'Invalid or duplicate scene {scene}')
        seen_scenes.add(scene)
        roster.append({
            'room_slug': q['room_slug'], 'scene': scene, 'queue_rank': queue_scenes.index(scene) + 1,
            'qualification_dir': str(qdir), 'decision_sha256': sha(qdir / 'decision.json'),
            'panels': q['panels'], 'answers': [q['targets'][p]['answer'] for p in q['panels']],
        })
    matrix.require(len(roster) == 6, f'Panel requires 6 qualified rooms, got {len(roster)}')
    ranks = [item['queue_rank'] for item in roster]
    matrix.require(ranks == sorted(ranks), 'Roster order differs from the registered queue')
    freeze(panel_dir / 'roster_seal.json', {
        'registration_sha256': registration_sha,
        'frozen_model_sha256': MODEL_SHA,
        'queue_sha256': sha(QUEUE_PATH),
        'rooms': roster,
        'runner_sha256': sha(Path(__file__)),
        'screener_sha256': sha(Path(screener.__file__)),
    })
    print(f'Sealed 6-room panel roster at {panel_dir / "roster_seal.json"}', flush=True)


def evaluate_panel(panel_dir):
    roster = read(panel_dir / 'roster_seal.json')
    matrix.require(len(roster['rooms']) == 6, 'Panel requires 6 rooms')
    matrix.require(roster['registration_sha256'] == verify_registration(), 'Changed registration')
    matrix.check_file(MODEL_PATH, MODEL_SHA)
    matrix.check_file(QUEUE_PATH, roster['queue_sha256'])
    # Seal all 162 trained endpoints across all 6 rooms BEFORE scoring any endpoint
    all_choices, all_quals, all_endpoints = {}, {}, {}
    for item in roster['rooms']:
        slug = item['room_slug']
        rdir = panel_dir / slug
        qdir = Path(item['qualification_dir'])
        matrix.require(sha(qdir / 'decision.json') == item['decision_sha256'], f'Changed qual for {slug}')
        all_quals[slug] = item['decision_sha256']
        all_choices[slug] = sha(rdir / 'choices.json')
        for seed in sorted(matrix.SEEDS):
            for case in matrix.CASES:
                rec = read(rdir / f'seed{seed}/{case}/receipt.json')
                ep = rdir / f'seed{seed}/{case}/model.pt'
                matrix.check_file(ep, rec['sha256']['model.pt'])
                all_endpoints[f'{slug}/{seed}/{case}'] = rec['sha256']['model.pt']
    matrix.require(len(all_endpoints) == 162, f'Expected 162 endpoints, got {len(all_endpoints)}')
    freeze(panel_dir / 'panel_score_release.json', {
        'roster_seal_sha256': sha(panel_dir / 'roster_seal.json'),
        'frozen_model_sha256': MODEL_SHA,
        'qualification_sha256': all_quals,
        'choices_sha256': all_choices,
        'endpoints_sha256': all_endpoints,
    })

    all_room_rows, all_seed_rows = [], []
    for item in roster['rooms']:
        rdir = panel_dir / item['room_slug']
        qdir = Path(item['qualification_dir'])
        score_room(qdir, rdir)
        all_room_rows.extend(policy.rows(rdir / 'policy_scores.csv'))
        all_seed_rows.extend(policy.rows(rdir / 'policy_per_seed.csv'))
    policy.table(panel_dir / 'panel_by_room.csv', all_room_rows)
    policy.table(panel_dir / 'panel_per_seed.csv', all_seed_rows)

    grouped = {p: [r for r in all_room_rows if r['policy'] == p] for p in ('frozen_predictor', *folds.BASELINES, 'timed_oracle')}
    summary = []
    for p, rws in grouped.items():
        summary.append({
            'policy': p,
            'raw_exact_total': sum(int(r['raw_exact']) for r in rws),
            'guarded_exact_total': sum(int(r['guarded_exact']) for r in rws),
            'native_exact_total': sum(int(r['native_exact']) for r in rws),
            'exact_gain_vs_native': sum(int(r['guarded_exact']) - int(r['native_exact']) for r in rws),
            'min_room_raw_diff_vs_native': min(int(r['raw_exact']) - int(r['native_exact']) for r in rws),
            'rooms_every_guard_pass': sum(r['every_guard'] == 'True' for r in rws),
            'max_charged_seconds': max(float(r['max_charged_seconds']) for r in rws),
            'min_view_db': min(float(r['min_view_db']) for r in rws),
            'min_mean_db': min(float(r['min_mean_db']) for r in rws),
        })
    policy.table(panel_dir / 'panel_policy_summary.csv', summary)
    by_name = {r['policy']: r for r in summary}
    best_fixed_val = max(by_name[b]['guarded_exact_total'] for b in folds.BASELINES)
    tied_fixed = [b for b in folds.BASELINES if by_name[b]['guarded_exact_total'] == best_fixed_val]
    strongest_fixed = tied_fixed[0]
    cand = by_name['frozen_predictor']
    oracle = by_name['timed_oracle']
    lead = cand['guarded_exact_total'] - best_fixed_val
    panel_pass = (lead >= 1 and cand['min_room_raw_diff_vs_native'] >= 0 and cand['rooms_every_guard_pass'] == 6)

    retrospective_fixed = {
        item['room_slug']: max(
            (r for r in all_room_rows if r['room'] == item['room_slug'] and r['policy'] in folds.BASELINES),
            key=lambda r: (int(r['guarded_exact']), -list(folds.BASELINES).index(r['policy'])),
        )
        for item in roster['rooms']
    }

    decision = {
        'panel_pass_successor_rule': panel_pass,
        'original_one_room_gate_note': 'Stage 6 still requires a fresh single room passing the original one-room gate',
        'rooms': [r['room_slug'] for r in roster['rooms']],
        'audited_branches': 162,
        'frozen_model_sha256': MODEL_SHA,
        'lead_over_strongest_fixed': lead,
        'strongest_fixed_policy': strongest_fixed,
        'tied_strongest_fixed_policies': tied_fixed,
        'strongest_fixed_guarded_exact': best_fixed_val,
        'candidate': cand,
        'timed_oracle_pooled_guarded_exact': oracle['guarded_exact_total'],
        'oracle_headroom_over_strongest_fixed': oracle['guarded_exact_total'] - best_fixed_val,
        'retrospective_best_fixed_per_room': {
            slug: {'policy': row['policy'], 'case': row['case'], 'guarded_exact': int(row['guarded_exact'])}
            for slug, row in retrospective_fixed.items()
        },
        'per_room_summary': {
            item['room_slug']: {
                row['policy']: {'case': row['case'], 'raw': int(row['raw_exact']), 'guarded': int(row['guarded_exact']), 'guard_pass': row['every_guard'] == 'True'}
                for row in all_room_rows if row['room'] == item['room_slug']
            } for item in roster['rooms']
        },
    }
    write(panel_dir / 'panel_decision.json', decision)
    files = {p.relative_to(panel_dir).as_posix(): sha(p)
             for p in sorted(panel_dir.rglob('*')) if p.is_file() and p.name != 'verification.json'}
    write(panel_dir / 'verification.json', {'rooms': 6, 'branches': 162, 'sha256': files})
    print(f'PANEL DECISION: pass={panel_pass}, cand={cand["guarded_exact_total"]}/72, '
          f'strongest_fixed({strongest_fixed})={best_fixed_val}/72, oracle={oracle["guarded_exact_total"]}/72', flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p_seal = sub.add_parser('seal-roster')
    p_seal.add_argument('--panel-dir', type=Path, required=True)
    p_seal.add_argument('--qual-dirs', type=Path, nargs=6, required=True)
    p_train = sub.add_parser('train-room')
    p_train.add_argument('--qual-dir', type=Path, required=True)
    p_train.add_argument('--output', type=Path, required=True)
    p_eval = sub.add_parser('evaluate-panel')
    p_eval.add_argument('--panel-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == 'seal-roster':
        seal_roster(args.panel_dir, args.qual_dirs)
    elif args.cmd == 'train-room':
        run_room_training(args.qual_dir, args.output)
    elif args.cmd == 'evaluate-panel':
        evaluate_panel(args.panel_dir)
