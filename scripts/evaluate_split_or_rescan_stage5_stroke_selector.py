"""Register, measure, fold-fit and score one fit-only stroke contrast selector."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import pycolmap
import torch

import evaluate_split_or_rescan_stage5_plane_selector as old
from register_split_or_rescan_stage2 import project


FIRST_RUN = old.BASE / 'stage5_recovery_step3_stroke_selector_20261204'
OUT = old.BASE / 'stage5_recovery_step3_stroke_selector_full_frame_20261204'
HEADROOM = old.BASE / 'stage5_recovery_step2_20261203/full_weight_headroom.json'
FIXED_SEEDS = old.BASE / 'stage5_recovery_step3_20261203/decision.json'
RULES = {room: HEADROOM for room in old.TRANSFER[:2]}
RULES.update(toy_display=old.toy.OUT / 'matrix/development_decision.json',
             floral_display=old.plane.MATRIX / 'development_decision.json')
OFFSETS = ((1, 0), (0, 1), (1, 1), (-1, 1))
MIN_CONTRAST = 16
MIN_EDGES = 12
MIN_VIEWS = 3
SIZE = (960, 540)
read, sha, freeze, require = old.read, old.sha, old.freeze, old.require


def register(sources):
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / 'design.json', {
        'code_sha256': sha(Path(__file__)),
        'protocol_sha256': {room: sha(archive / 'protocol.json') for room, (_, archive) in sources.items()},
        'input_sha256': {str(p): sha(p) for p in (*set(RULES.values()), FIXED_SEEDS,
                         old.OUT / 'arm_scores.json', old.OUT / 'fit_features.json', old.OUT / 'decision.json')},
        'scope': 'Exploratory transfer on released rooms. Floral is training-only. No endpoint retraining.',
        'implementation_correction': 'Audit found viewport rasterization changed pixel values versus the full '
                                     'frame. Render full native fit frames and slice afterward. All ranking, '
                                     'fold fitting and scoring rules are unchanged.',
        'first_run_design_sha256': sha(FIRST_RUN / 'design.json'),
        'first_run_decision_sha256': sha(FIRST_RUN / 'decision.json'),
        'transfer_rooms': list(old.TRANSFER), 'seeds': list(old.seeds),
        'feature': 'Use every registered fit camera with a tracked word quadrilateral. Use the 960x540 '
                   'undistorted fit image and full-size warm render at the identical pose/calibration. '
                   'Intersect the tracked crop and projected fit quad, eroded 2 px. '
                   'At each interior pixel use the signed source luma difference between opposite neighbors '
                   'in the strongest of four directions, dividing diagonal differences by sqrt(2). '
                   'BGR source and RGB render converted with the same BT.601 coefficients, on a 0–255 scale. '
                   'Retain source differences of absolute magnitude >=16. These are source text-edge proxies; '
                   'no OCR, score view, supplemental image, or warm render is used to pick edge coordinates. '
                   'At the identical pair in the warm render, orient the difference with the source sign, '
                   'clamp negative retained contrast to zero, and take max(0, abs(source) - retained).',
        'aggregation': 'Median edge loss per view (at least 12 distinct centers), then unweighted median '
                       'across at least 3 views per seed, then median across all 3 seeds. If either fixture '
                       'lacks support, use the fold fallback. Higher loss ranks first, ties use registered '
                       'fixture order. Equal source direction differences use horizontal, vertical, then diagonals.',
        'folds': 'Exhaust the distinct supported training-room top losses as thresholds (activate at >=), '
                 'plus no activation, crossed with the 8 registered fallback rules. Train on the other '
                 'physical rooms, including Floral. Maximize all guards, then total guarded exact reads, '
                 'then fewer plane activations. Remaining ties use descending threshold and registered fixed '
                 'rule order. Seal held-out placement and timing before loading its archived outcomes.',
        'fixed_plane_combined': 'Use the fixture chosen by the registered fixed Combined rule and substitute '
                                'the plane-local Combined replay. Charge the Combined decision features and '
                                'the archived plane setup/replay time. This is a secondary control.',
        'timing': 'Charge each selected seed measured shared fit-camera setup and both-fixture source '
                  'analysis, its own warm checkpoint load and synchronized render/measurement, cheap '
                  'room decision, plus archived plane or fixed-rule compute. Plane compute retains the '
                  'archived fit-setup charge, conservatively. Offline provenance verification, logging, '
                  'and fold fitting are excluded. Also report full three-seed feature time.',
        'gate': 'At least +1 in a held-out room, nonnegative sum over strongest registered fixed rules, '
                'and every selected context, split and 180 s guard. Preserve separate confirmation.',
    })


def directional_contrast(patch):
    inner = np.s_[1:-1, 1:-1]
    return np.stack([(np.roll(patch, (-dy, -dx), (0, 1))[inner] -
                      np.roll(patch, (dy, dx), (0, 1))[inner]) / np.hypot(dx, dy) for dx, dy in OFFSETS])


def source_edges(image, tracked, projected):
    x, y, w, h = cv2.boundingRect(np.float32(tracked))
    x0, y0 = max(0, x - 2), max(0, y - 2)
    x1, y1 = min(SIZE[0], x + w + 2), min(SIZE[1], y + h + 2)
    if min(x1 - x0, y1 - y0) <= 4:
        return None, 0
    masks = []
    for quad in (tracked, projected):
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(quad - [x0, y0]).astype(np.int32), 1)
        masks.append(mask)
    interior = cv2.erode(masks[0] & masks[1], np.ones((5, 5), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)[1:-1, 1:-1]
    directions = directional_contrast(image[y0:y1, x0:x1])
    index = np.argmax(np.abs(directions), axis=0)
    contrast = np.take_along_axis(directions, index[None], axis=0)[0]
    ys, xs = np.where(interior & (np.abs(contrast) >= MIN_CONTRAST))
    count = len(xs)
    if count < MIN_EDGES:
        return None, count
    return ((x0, y0, x1, y1), (index[ys, xs], ys, xs), contrast[ys, xs]), count


def fit_cameras(source, protocol):
    model = pycolmap.Reconstruction(source.out / 'fit_only/0')
    cameras = {int(Path(im.name).stem): im.cam_from_world().matrix() for im in model.images.values() if im.has_pose}
    require(set(cameras) == set(protocol['fit']), 'Fit-camera membership changed')
    center, scale = np.asarray(protocol['initial_center']), protocol['fit_scene_scale']
    poses = {f: np.column_stack((p[:, :3], scale * (p[:, :3] @ center + p[:, 3]))) for f, p in cameras.items()}
    # All fit images use one pinned, undistorted camera. Match the archive convention.
    k = np.asarray(read(source.out / 'withheld_localization.json')['intrinsics'])
    return poses, k


@torch.inference_mode()
def measure_room(source, archive):
    protocol = read(archive / 'protocol.json')
    for filename, digest in protocol['source_sha256'].items():
        old.replay.matrix.check_file(Path(filename), digest)
    tracks = read(source.tracks)
    word_tracks = dict(zip(protocol['roles'], (tracks[key] for key in source.roles), strict=True))
    frames = sorted({f for f in protocol['fit'] if any(str(f) in t for t in word_tracks.values())})
    paths = {f: old.replay.matrix.check_file(source.out / 'undistorted' / f'{f:05d}.png',
                                            protocol['frame_sha256'][str(f)]) for f in frames}
    warm = {seed: old.replay.matrix.check_file(archive / f'seed{seed}' / 'warm.pt',
            read(archive / f'seed{seed}' / 'warm.json')['checkpoint_sha256']) for seed in old.seeds}

    torch.cuda.synchronize()
    started = perf_counter()
    poses, k = fit_cameras(source, protocol)
    pixel_k = k.copy()
    pixel_k[:2, 2] -= .5
    quads = {word: np.asarray(quad) for word, quad in protocol['target_geometry'].items()}
    counts = {word: {} for word in word_tracks}
    edges = {word: {} for word in word_tracks}
    for frame, path in paths.items():
        bgr = cv2.imread(str(path))
        require(bgr is not None and bgr.shape[:2] == SIZE[::-1], f'Changed fit image {path}')
        image = cv2.cvtColor(bgr.astype(np.float32), cv2.COLOR_BGR2GRAY)
        for word, records in word_tracks.items():
            if str(frame) not in records:
                continue
            tracked = np.asarray(records[str(frame)]['quad'])
            projected, depths = project(quads[word], poses[frame], pixel_k)
            edge, count = source_edges(image, tracked, projected) if min(depths) > .05 else (None, 0)
            counts[word][str(frame)] = count
            if edge is not None:
                edges[word][frame] = edge
    views = {f: old.replay.f32(np.vstack((poses[f], [0., 0., 0., 1.]))) for f in frames}
    torch.cuda.synchronize()
    shared_seconds = perf_counter() - started
    observations = {}
    for seed, path in warm.items():
        started = perf_counter()
        state = torch.load(path, map_location='cpu', weights_only=True)
        params = {key: value.cuda() for key, value in state['params'].items()}
        camera = old.replay.f32(k)
        active = sorted({frame for entries in edges.values() for frame in entries})
        rendered_views = {}
        for frame in active:
            rgb = old.replay.render(params, views[frame], camera, SIZE)[0][0]
            rendered_views[frame] = cv2.cvtColor(rgb.clamp(0, 1).mul(255).cpu().numpy(), cv2.COLOR_RGB2GRAY)
        words = {}
        for word, entries in edges.items():
            rows = []
            for frame, (bounds, indices, contrast) in entries.items():
                x0, y0, x1, y1 = bounds
                patch = rendered_views[frame][y0:y1, x0:x1]
                rendered = directional_contrast(patch)[indices]
                retained = np.maximum(0, np.sign(contrast) * rendered)
                loss = np.maximum(0, np.abs(contrast) - retained)
                rows.append({'frame': frame, 'viewport': list(bounds), 'edges': len(loss),
                             'median_source': float(np.median(np.abs(contrast))),
                             'median_retained': float(np.median(retained)), 'loss': float(np.median(loss))})
            words[word] = {'views': rows, 'loss': median(r['loss'] for r in rows) if len(rows) >= MIN_VIEWS else None}
        torch.cuda.synchronize()
        observations[str(seed)] = {'words': words, 'seed_seconds': perf_counter() - started}
        del state, params
    return {'source_edges_by_fit_view': counts, 'shared_seconds': shared_seconds, 'seeds': observations}


def measure(sources):
    folders = OUT / 'features'
    folders.mkdir(exist_ok=True)
    for room, (source, archive) in sources.items():
        path = folders / f'{room}.json'
        if not path.exists():
            print(f'Measuring fit views in {room}', flush=True)
            freeze(path, measure_room(source, archive))
    freeze(OUT / 'feature_release.json', {r: sha(folders / f'{r}.json') for r in sources})


def partition(sources):
    """Split trusted historical outcomes so no held-out row is open in fold fitting."""
    folders = OUT / 'outcomes'
    folders.mkdir(exist_ok=True)
    arms = read(old.OUT / 'arm_scores.json')
    fixed_seeds = read(FIXED_SEEDS)['evaluation']['full_weight']
    for room, (_, archive) in sources.items():
        reference = read(RULES[room])
        reference = reference[room] if room in fixed_seeds else reference
        summaries = reference.get('fixed_rules', reference.get('policies'))
        rules = fixed_seeds[room]['policies'] if room in fixed_seeds else summaries
        for name in old.FIXED:
            for key in ('case', 'raw_exact', 'guarded_exact', 'all_selected_guards'):
                require(rules[name][key] == summaries[name][key], f'Inconsistent archive {room}/{name}/{key}')
        require(reference['strongest_fixed'] == max(rules[n]['guarded_exact'] for n in old.FIXED),
                f'Fixed comparator mismatch in {room}')
        cases = read(archive / 'choices.json')['cases']
        require(cases['combined'] == rules['combined']['case'] and cases['combined'] in old.CASES,
                f'Fixed Combined case mismatch in {room}')
        freeze(folders / f'{room}.json', {'native': reference['native'], 'strongest': reference['strongest_fixed'],
               'fixed': {name: rules[name] for name in old.FIXED}, 'plane': arms[room]})
    freeze(OUT / 'outcome_release.json', {r: sha(folders / f'{r}.json') for r in sources})


def profiles(sources):
    release = read(OUT / 'feature_release.json')
    result = {}
    for room, (_, archive) in sources.items():
        path = old.replay.matrix.check_file(OUT / 'features' / f'{room}.json', release[room])
        data = read(path)
        words = list(read(archive / 'protocol.json')['roles'])
        losses = {word: [data['seeds'][str(seed)]['words'][word]['loss'] for seed in old.seeds] for word in words}
        scores = {word: median(vals) if None not in vals else None for word, vals in losses.items()}
        ranked = None if None in scores.values() else max(words, key=scores.__getitem__)
        result[room] = {'scores': scores, 'top_word': ranked, 'top_loss': scores.get(ranked),
                        'top_case': old.CASES[words.index(ranked)] if ranked is not None else None,
                        'feature_sha256': release[room], 'shared_seconds': data['shared_seconds'],
                        'seed_seconds': {str(s): data['seeds'][str(s)]['seed_seconds'] for s in old.seeds}}
    return result


def outcome(room):
    release = read(OUT / 'outcome_release.json')
    return read(old.replay.matrix.check_file(OUT / 'outcomes' / f'{room}.json', release[room]))


def choose(profile, cutoff, fallback):
    score = profile['top_loss']
    return ('plane', profile['top_case']) if cutoff is not None and score is not None and score >= cutoff else ('fixed', fallback)


def evaluate(data, mode, name, profile=None, decision_seconds=0., control=False):
    rows = data[mode][name] if mode == 'plane' else data[mode][name]['seeds']
    charges = {s: decision_seconds for s in old.seeds}
    if profile is not None:
        charges = {s: decision_seconds + profile['shared_seconds'] + profile['seed_seconds'][str(s)] for s in old.seeds}
    if control:
        charges = {r['seed']: r['compute_seconds'] - r['replay_seconds'] for r in data['fixed']['combined']['seeds']}
    field = 'base_charged_seconds' if mode == 'plane' else 'compute_seconds'
    charged = [{**r, field: r[field] + charges[r['seed']]} for r in rows]
    return old.result(charged, 0., data['native'], mode == 'plane')


def seal(sources):
    if (OUT / 'choices.json').exists():
        return
    all_profiles = profiles(sources)
    folds = {}
    for held in old.TRANSFER:
        training = {room: outcome(room) for room in sources if room != held}
        losses = {all_profiles[room]['top_loss'] for room in training} - {None}
        best = None
        for cutoff in [None, *sorted(losses, reverse=True)]:
            for fallback in old.FIXED:
                choices = {r: choose(all_profiles[r], cutoff, fallback) for r in training}
                evaluated = [evaluate(training[r], *choice, all_profiles[r]) for r, choice in choices.items()]
                key = (all(row['all_selected_guards'] for row in evaluated),
                       sum(row['guarded_exact'] for row in evaluated),
                       -sum(mode == 'plane' for mode, _ in choices.values()))
                if best is None or key > best[0]:
                    best = key, cutoff, fallback, choices
        _, cutoff, fallback, training_choices = best
        start = perf_counter()
        mode, name = choose(all_profiles[held], cutoff, fallback)
        seconds = perf_counter() - start
        folds[held] = {'cutoff': cutoff, 'fallback': fallback, 'mode': mode, 'selection': name,
                       'decision_seconds': seconds, 'training_choices': {r: list(c) for r, c in training_choices.items()}}
    freeze(OUT / 'choices.json', {'design_sha256': sha(OUT / 'design.json'),
                                 'outcome_release_sha256': sha(OUT / 'outcome_release.json'),
                                 'profiles': all_profiles, 'folds': folds})


def score():
    packet = read(OUT / 'choices.json')
    require(packet['design_sha256'] == sha(OUT / 'design.json') and
            packet['outcome_release_sha256'] == sha(OUT / 'outcome_release.json'), 'Changed fold input')
    rows = {}
    for room, choice in packet['folds'].items():
        data = outcome(room)
        profile = packet['profiles'][room]
        fixed_case = data['fixed']['combined']['case']
        control = evaluate(data, 'plane', fixed_case, control=True)
        selector = evaluate(data, choice['mode'], choice['selection'], profile, choice['decision_seconds'])
        ranked = evaluate(data, 'plane', profile['top_case'], profile) if profile['top_case'] is not None else None
        rows[room] = {'selector': selector, 'lead': selector['guarded_exact'] - data['strongest'],
                      'native': data['native'], 'strongest_fixed': data['strongest'],
                      'fixed_plane_combined_case': fixed_case, 'fixed_plane_combined': control,
                      'selector_vs_fixed_plane': selector['guarded_exact'] - control['guarded_exact'],
                      'forced_ranked_plane': ranked,
                      'selected_case': choice['selection'] if choice['mode'] == 'plane'
                      else data['fixed'][choice['selection']]['case'],
                      'total_three_seed_feature_seconds': profile['shared_seconds']+sum(profile['seed_seconds'].values())}
    leads = [r['lead'] for r in rows.values()]
    guarded = all(r['selector']['all_selected_guards'] for r in rows.values())
    ready = max(leads) >= 1 and sum(leads) >= 0 and guarded
    freeze(OUT / 'decision.json', {'choices_sha256': sha(OUT / 'choices.json'), 'rooms': rows,
           'summed_lead': sum(leads), 'all_selected_guards': guarded, 'meets_readiness_gate': ready,
           'formal_stage5_complete': False, 'confirmation_frozen': False})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('register', 'measure', 'partition', 'seal', 'score'))
    phase = parser.parse_args().phase
    cv2.setNumThreads(2)
    sources = old.inputs()
    register(sources)
    if phase in ('measure', 'partition', 'seal'):
        globals()[phase](sources)
    elif phase == 'score':
        score()
