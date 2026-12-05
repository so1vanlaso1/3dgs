"""Run the independent two-image Stage 5 confirmation on a qualified room."""

from argparse import ArgumentParser
from itertools import combinations
from math import fsum, isfinite
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pycolmap
import torch

import audit_split_or_rescan_stage5_observations as audit
import qualify_split_or_rescan_stage5_beverage as intake
import run_split_or_rescan_stage5_observations as replay
import run_split_or_rescan_stage5_panel_v2 as policy
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_exposure import freeze
from score_split_or_rescan_stage2 import centered_crop
from screen_split_or_rescan_stage5_panel import rect


class ConfirmationScene(replay.Scene):
    def __init__(self, candidate, out):
        self.name = candidate.slug
        self.slug = self.name
        self.size = (960, 540)
        self.out = out
        source = candidate.out
        split_path = source / 'source_split.json'
        localization_path = source / 'withheld_localization.json'
        split = read(split_path)
        localized = read(localization_path)
        model_dir = source / 'fit_only/0'
        model = pycolmap.Reconstruction(model_dir)
        frames = {int(Path(im.name).stem): im for im in model.images.values() if im.has_pose}
        self.frames = sorted(frames)
        self.context = split['context']
        targets = localized['targets']
        ordered = tuple(candidate.roles)
        self.words = tuple(targets[key]['answer'] for key in ordered)
        self.names = self.words
        self.targets = {targets[key]['answer']: targets[key] for key in ordered}
        self.roles = {targets[key]['answer']: split['roles'][key] for key in ordered}
        tracks = read(candidate.tracks)
        self.records = {targets[key]['answer']: {int(f): r for f, r in tracks[key].items()} for key in ordered}
        queries = localized['queries']
        roles = [f for groups in self.roles.values() for ids in groups.values() for f in ids]
        observed = self.frames + self.context + roles
        replay.matrix.require(len(roles) == 12 and len(set(self.context)) == 25 and len(set(observed)) == len(observed)
                              and not set(self.frames) & set(split['close_pass']), 'Invalid source split')
        replay.matrix.require(set(observed) - set(frames) == {int(f) for f in queries}, 'Missing query receipt')
        self.paths = {f: source / 'undistorted' / f'{f:05d}.png' for f in observed}
        hashes = {str(f): sha(p) for f, p in self.paths.items()}
        replay.matrix.require(len(set(hashes.values())) == len(observed), 'Duplicate image content')
        poses = {f: im.cam_from_world().matrix() for f, im in frames.items()}
        for frame, result in queries.items():
            replay.matrix.require(result.get('inliers', 0) >= 30, f'Fit-only localization failed for {frame}')
            poses[int(frame)] = np.asarray(result['cam_from_world'])
        centers = {f: -p[:, :3].T @ p[:, 3] for f, p in poses.items()}
        self.k = np.asarray(localized['intrinsics'])
        eligible_ids = sorted(p_id for p_id, p in model.points3D.items() if p.error <= 2)
        replay.matrix.require(len(eligible_ids) >= 10000, 'Too few fit landmarks')
        initial_ids = eligible_ids
        if len(initial_ids) > replay.matrix.CAP:
            initial_ids = sorted(np.random.default_rng(43).choice(initial_ids, replay.matrix.CAP, replace=False).tolist())
        points = [model.point3D(p_id) for p_id in initial_ids]
        xyz = np.asarray([p.xyz for p in points])
        c = np.median(xyz, axis=0)
        s = 2 / np.median([np.linalg.norm(centers[f] - c) for f in self.frames])
        replay.matrix.require(np.isfinite(s) and s > 0, 'Invalid normalization')
        self.initial = (s * (xyz - c), np.asarray([p.color for p in points]) / 255)
        self.poses = {f: np.column_stack((p[:, :3], s * (p[:, :3] @ c + p[:, 3]))) for f, p in poses.items()}
        self.quads = {word: s * (np.asarray(target['fit_quad_world']) - c) for word, target in self.targets.items()}
        self.target_audits = {word: self.check_target(word, centers) for word in self.words}
        wide_ref = candidate.wide_reference
        replay.matrix.require(wide_ref in frames, f'Missing common fit reference frame {wide_ref}')
        reference = {w: project(q, self.poses[wide_ref], self.k)[0].mean(0).tolist() for w, q in self.quads.items()}
        replay.matrix.require(reference[self.words[0]][0] < reference[self.words[1]][0], 'Fixed target order mismatch')
        self.max_frame_id = max(observed)
        self.pose4 = {f: np.vstack((p, [0., 0., 0., 1.])) for f, p in self.poses.items()}
        self.pose_array = np.zeros((self.max_frame_id + 1, 4, 4))
        for f, p in self.pose4.items():
            self.pose_array[f] = p
        self.archive = SimpleNamespace(frame_ids=self.frames)
        self.qualified = {'image_sha256': hashes}

        dependencies = [Path(__file__), replay.PROTOCOL, Path(intake.__file__), Path(replay.__file__),
                        Path(policy.__file__), Path(policy.features.__file__), Path(policy.folds.__file__),
                        Path(policy.folds.policy.__file__), Path(audit.__file__), Path(replay.matrix.__file__),
                        Path('scripts/run_split_or_rescan_stage3.py'), Path('scripts/run_split_or_rescan_stage4.py'),
                        Path('scripts/run_split_or_rescan_booth_text_freeze.py'), Path('scripts/score_split_or_rescan_stage2.py'),
                        Path('scripts/score_split_or_rescan_stage3.py'), Path('scripts/screen_split_or_rescan_stage5_panel.py'),
                        Path('scripts/screen_split_or_rescan_stage5_third_room.py'), *model_dir.glob('*.bin'),
                        split_path, localization_path, source / 'fit_only/receipt.json', candidate.spec, candidate.tracks]
        freeze(out / 'protocol.json', {
            'room': self.name, 'scene': split['scene'], 'roles': self.roles, 'fit': self.frames, 'context': self.context,
            'unused_fit_candidates': sorted(set(split['fit']) - set(self.frames)),
            'fit_tracks_le_2px': len(eligible_ids), 'initial_track_count': len(points),
            'target_geometry': {w: self.quads[w].tolist() for w in self.words}, 'target_audits': self.target_audits,
            'wide_reference_frame': wide_ref, 'wide_reference_centers_px': reference,
            'initial_center': c.tolist(), 'fit_scene_scale': float(s), 'frame_sha256': hashes,
            'source_sha256': {p.as_posix(): sha(p) for p in dependencies},
            'comparison_model_sha256': policy.MODEL_SHA, 'fixed_policies': list(policy.folds.BASELINES),
            'cases': list(replay.matrix.CASES), 'seeds': list(replay.matrix.SEEDS), 'gaussians': replay.matrix.CAP,
            'split_slots': replay.matrix.SPLITS, 'warm_updates': replay.WARM_UPDATES, **replay.OPS,
            'photo_recipe': 'Previously tested dimensionless masked RGB recipe. Photo-only arms use no split allocation.',
            'raw_capture_time_in_gate': False, 'minimum_ocr_lead': 1, 'max_compute_seconds': 180,
            'mean_room_db_floor': -.1, 'worst_paired_view_db_floor': -.5,
        })

    def check_target(self, word, centers):
        target = self.targets[word]
        groups = self.roles[word]
        for item in target['roles'].values():
            replay.matrix.require(item['p90_px'] <= 1.25 and item.get('quad_median_error_px', np.inf) <= 3
                                  and (item['role'] == 'wide' or item['ocr'] == word),
                                  f'{word} source gate failed at {item["frame"]}: {item}')
        width = lambda f: self.records[word][f]['width_px']
        replay.matrix.require(min(map(width, groups['targeted'])) > 1.1 * max(
            max(map(width, groups['wide'])), target['max_fit_width_px']), f'{word}: insufficient sampling separation')
        close = groups['targeted'] + groups['score']
        hashes = {f: replay.pixel_hash(self.paths[f]) for f in close}
        focus = np.asarray(target['fit_quad_world']).mean(0)
        evidence = []
        for a, b in combinations(close, 2):
            u, v = centers[a] - focus, centers[b] - focus
            angle = float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))
            baseline = float(np.linalg.norm(u - v) / min(np.linalg.norm(u), np.linalg.norm(v)))
            dist = int(np.count_nonzero(hashes[a] != hashes[b]))
            replay.matrix.require(angle > 2 or baseline > .04 or dist > 4, f'{word}: near duplicate {a}/{b}')
            evidence.append({'frames': [a, b], 'angle_degrees': angle, 'relative_baseline': baseline, 'hash_distance': dist})
        return evidence

    def fit_views(self, word):
        return sorted(f for f in self.frames if f in self.records[word])

    def quad(self, word, f):
        return project(self.quads[word], self.poses[f], self.pixel_center_k)[0]

    def rectify(self, gray, word, frame):
        w, h = self.targets[word]['crop_size']
        quad = np.float32(self.records[word][frame]['quad'])
        homography = cv2.getPerspectiveTransform(quad, rect((0, 0, w - 1, h - 1)))
        return centered_crop(gray, homography, (w, h))


def freeze_case_selection(scene):
    scene.load_cuda()
    rows = []
    frozen = read(replay.matrix.check_file(policy.MODEL_PATH, policy.MODEL_SHA))
    for seed in replay.matrix.SEEDS:
        root = scene.out / f'seed{seed}'
        root.mkdir(exist_ok=True)
        ordered = replay.order(np.random.default_rng(seed + 500), scene.frames, replay.STEPS)
        schedule = {'warm': replay.order(np.random.default_rng(seed), scene.frames, replay.WARM_UPDATES),
                    'core': ordered[:replay.OPS['core_updates']], 'extra': ordered[replay.OPS['core_updates']:]}
        freeze(root / 'schedule.json', schedule)
        state = replay.warm(scene, seed, root, schedule['warm'])
        branch = root / 'features.json'
        if not branch.exists():
            params, opt, _ = replay.restore(state, np.random.default_rng(seed))
            freeze(branch, policy.QualifiedRoom.measure(scene, state, seed, params))
            del params, opt
        rows.extend(read(branch))
    freeze(scene.out / 'features.json', rows)
    policy.freeze_choices(scene.out, rows, scene, frozen)


def evaluate(scene, matrix_audit):
    out = scene.out
    packet = read(out / 'choices.json')
    features = read(out / 'features.json')
    metrics = {(int(r['seed']), r['case']): r for r in replay.read_csv(out / 'per_seed.csv')}
    native = sum(int(metrics[seed, 'AA'][f'{word}_exact']) for seed in replay.matrix.SEEDS for word in scene.words)
    summaries = {}
    for name, case in packet['cases'].items():
        rows = []
        for seed in replay.matrix.SEEDS:
            row = metrics[seed, case]
            field = 'feature_seconds' if name in policy.FULL_FEATURE_POLICIES else 'width_seconds'
            online = (fsum(r[field] for r in features if r['seed'] == seed)
                      if name in policy.FULL_FEATURE_POLICIES | policy.WIDTH_POLICIES else 0.)
            charge = fsum((float(row['replay_seconds']), online, packet['decision_seconds'][name]))
            ok = row['guard_pass'] == 'True' and row['split_failed'] == 'False' and isfinite(charge) and charge <= 180.
            rows.append({'seed': seed, 'eligible': ok, 'compute_seconds': charge, 'online_feature_seconds': online,
                         'exact': sum(int(row[f'{word}_exact']) for word in scene.words),
                         'mean_db': float(row['mean_context_delta_db']), 'worst_db': float(row['worst_context_delta_db'])})
        passed = all(r['eligible'] for r in rows)
        raw = sum(r['exact'] for r in rows)
        summaries[name] = {'case': case, 'raw_exact': raw, 'guarded_exact': raw if passed else native,
                           'all_selected_guards': passed, 'seeds': rows}
    strongest = max(policy.folds.BASELINES, key=lambda name: summaries[name]['guarded_exact'])
    selected = summaries['frozen_predictor']
    lead = selected['raw_exact'] - summaries[strongest]['guarded_exact']
    passed = selected['all_selected_guards'] and lead >= 1 and selected['raw_exact'] >= native
    write(out / 'confirmation_decision.json', {
        'formal_stage5_complete': passed, 'stage6_ready': passed, 'reads_per_policy': 12,
        'strongest_fixed_comparator': strongest, 'lead_exact': lead, 'audited_endpoints': matrix_audit['audited_endpoints'],
        'protocol_sha256': sha(out / 'protocol.json'), 'choices_sha256': sha(out / 'choices.json'),
        'matrix_audit_sha256': sha(out / 'matrix_audit.json'), 'policies': summaries,
    })


def run(candidate, qualify_only=False):
    cv2.setNumThreads(2)
    out = candidate.out / 'confirmation'
    out.mkdir(exist_ok=True)
    scene = ConfirmationScene(candidate, out)
    print(f'{scene.name}: sealed {len(scene.frames)} fit cameras and {len(scene.context)} context cameras', flush=True)
    if qualify_only:
        return
    freeze_case_selection(scene)
    del scene.images
    torch.cuda.empty_cache()
    replay.train(scene)
    del scene.images
    torch.cuda.empty_cache()
    replay.score(scene)
    result = audit.audit(out)
    write(out / 'matrix_audit.json', result)
    evaluate(scene, result)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--room', choices=intake.SOURCES, default=intake.BEVERAGE.slug)
    parser.add_argument('--qualify-only', action='store_true')
    args = parser.parse_args()
    run(intake.SOURCES[args.room], args.qualify_only)
