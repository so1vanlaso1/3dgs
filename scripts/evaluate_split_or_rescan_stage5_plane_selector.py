"""Cross-fit one plane-allocation selector on the three released transfer rooms."""

from dataclasses import replace
from math import fsum, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

import run_split_or_rescan_stage5_development_room as toy
import run_split_or_rescan_stage5_floral_plane_allocation as plane


BASE = toy.ROOT
OUT = BASE / 'stage5_recovery_step3_plane_selector_20261203'
TRANSFER = ('beverage_aisle', 'dinosaur_display', 'toy_display')
FLORAL = 'floral_display'
CASES = ('DA', 'AD')
FIXED = toy.panel.folds.BASELINES
read, sha, freeze, require = plane.read, plane.sha, plane.freeze, plane.require
replay, runner, seeds = plane.replay, plane.runner, plane.SEEDS


def inputs():
    sources = {room: (toy.intake.SOURCES[room], toy.step3.ROOTS['full_weight'] / room) for room in TRANSFER[:2]}
    sources['toy_display'] = (toy.register(), toy.OUT / 'matrix')
    floral = plane.floral
    sources[FLORAL] = (replace(floral.source(), out=floral.OUT / 'source_map_v2',
                               spec=floral.OUT / 'source_spec_crop_v2.json'), plane.MATRIX)
    return sources


def archive_check(folder):
    protocol = read(folder / 'protocol.json')
    for name, digest in protocol['source_sha256'].items():
        replay.matrix.check_file(Path(name), digest)
    recipe = read(folder / 'recovery_recipe.json')
    require(recipe['original_weight'] == 1. and recipe.get('photo_weight', recipe.get('detail_weight')) == 1.,
            f'Changed loss weights in {folder}')
    releases = read(folder / 'score_release.json')['model_sha256']
    for seed in seeds:
        root = folder / f'seed{seed}'
        warm = read(root / 'warm.json')['checkpoint_sha256']
        replay.matrix.check_file(root / 'warm.pt', warm)
        pairings = read(root / 'allocation.json')
        for case in ('AA', *CASES):
            branch = root / case
            receipt = read(branch / 'receipt.json')
            require(receipt['start_sha256'] == warm and receipt['schedule_sha256'] == sha(root / 'schedule.json')
                    and receipt['sha256']['model.pt'] == releases[f'{seed}/{case}'], 'Unmatched archive')
            for name, digest in receipt['sha256'].items():
                replay.matrix.check_file(branch / name, digest)
            if case != 'AA':
                require(receipt['split'] == pairings[receipt['target']], 'Changed split allocation')
    return protocol


def measure(folder, protocol):
    observations = {}
    for seed in seeds:
        root = folder / f'seed{seed}'
        warm = torch.load(root / 'warm.pt', map_location='cpu', weights_only=True)['params']
        started = perf_counter()
        allocated = read(root / 'allocation.json')
        values = {}
        for word, quad in protocol['target_geometry'].items():
            ids = allocated[word]['parents']
            require(len(ids) == 16, f'Incomplete original split allocation {folder}/{word}')
            quad = np.asarray(quad)
            center = quad.mean(0)
            normal = np.linalg.svd(quad - center)[2][-1]
            height = np.linalg.norm(quad[[0, 1]] - quad[[3, 2]], axis=1).mean()
            depth = (warm['means'][ids].numpy() - center) @ normal
            sigma = warm['scales'][ids].exp().amax(1).numpy()
            values[word] = float(np.median(np.hypot(depth, sigma) / height))
        observations[str(seed)] = {'values': values, 'seconds': perf_counter() - started,
                                   'warm_sha256': sha(root / 'warm.pt'), 'allocation_sha256': sha(root / 'allocation.json')}
    return observations


def run_arms(sources, protocols):
    for room, (source, archive) in sources.items():
        for word, case in zip(protocols[room]['roles'], CASES, strict=True):
            if room == FLORAL and case == 'DA':
                continue
            out = OUT / room / case
            out.mkdir(parents=True, exist_ok=True)
            scene = toy.confirmation.ConfirmationScene(source, out)
            require(read(out / 'protocol.json') == protocols[room], f'Changed replay protocol in {room}')
            for seed in seeds:
                for name in ('warm.pt', 'schedule.json', 'allocation.json'):
                    runner.copy_verified(archive / f'seed{seed}' / name, out / f'seed{seed}' / name)
            with patch.multiple(plane, MATRIX=archive, OUT=out, WORD=word, CASE=case):
                plane.train(scene)
            del scene.images
            torch.cuda.empty_cache()


def arm_scores(sources, features):
    tables = {}
    for room, (source, archive) in sources.items():
        cases = {}
        for case in CASES:
            reused = room == FLORAL and case == 'DA'
            out = plane.OUT if reused else OUT / room / case
            release = read(out / 'score_release.json')
            scene = toy.confirmation.ConfirmationScene(source, out)
            scene.load_cuda()
            rows = []
            for seed in seeds:
                branch = out / f'seed{seed}' / case
                for name, digest in release[str(seed)].items():
                    replay.matrix.check_file(branch / name, digest)
                if not reused:
                    replay.score_endpoint(scene, branch)
                else:
                    previous = next(r for r in read(out / 'decision.json')['seeds'] if r['seed'] == seed)
                    require(replay.read_csv(branch / 'text.csv') == previous['reads'], 'Changed floral MEATS scores')
                receipt = read(branch / 'receipt.json')
                native_file = archive / f'seed{seed}/AA/context.csv'
                native = {r['frame']: float(r['off_target_psnr_db']) for r in replay.read_csv(native_file)}
                paired = {r['frame']: float(r['off_target_psnr_db']) for r in replay.read_csv(branch / 'context.csv')}
                require(set(paired) == set(native) and len(paired) == 25, 'Unmatched context views')
                deltas = [paired[f] - native[f] for f in paired]
                mean, worst = fsum(deltas) / len(deltas), min(deltas)
                text = replay.read_csv(branch / 'text.csv')
                expected = {(word, str(frame)) for word in scene.words for frame in scene.roles[word]['score']}
                require(len(text) == 4 and {(r['target'], r['frame']) for r in text} == expected and
                        all(int(r['exact']) == (r['ocr'] == r['target']) for r in text), 'Invalid OCR rows')
                seconds = receipt['replay_seconds'] + features[room][str(seed)]['seconds']
                split = receipt['split']
                passed = (isfinite(mean) and isfinite(worst) and mean >= -.1 and worst >= -.5 and
                          split['realized_splits'] == 16 and not split['failed'])
                rows.append({'seed': seed, 'exact': sum(int(r['exact']) for r in text), 'reads': text,
                             'mean_db': mean, 'worst_db': worst, 'split_ok': split['realized_splits'] == 16 and not split['failed'],
                             'base_charged_seconds': seconds, 'preservation_and_split_ok': passed,
                             'receipt_sha256': sha(branch / 'receipt.json'), 'native_context_sha256': sha(native_file)})
            cases[case] = rows
            del scene.images
            torch.cuda.empty_cache()
        tables[room] = cases
    freeze(OUT / 'arm_scores.json', tables)
    return tables


def result(rows, extra_seconds, native, plane_arm):
    exact = [r['exact'] if plane_arm else sum(r['exact_by_word'].values()) for r in rows]
    seconds = [r['base_charged_seconds' if plane_arm else 'compute_seconds'] + extra_seconds for r in rows]
    guarded = [r['preservation_and_split_ok' if plane_arm else 'eligible'] and isfinite(s) and 0 <= s <= 180
               for r, s in zip(rows, seconds, strict=True)]
    passed = all(guarded)
    return {'raw_exact': sum(exact), 'guarded_exact': sum(exact) if passed else native,
            'all_selected_guards': passed, 'seeds': [
                {'seed': r['seed'], 'exact': n, 'seconds': s, 'eligible': ok, 'mean_db': r['mean_db'],
                 'worst_db': r['worst_db'], 'split_ok': r['split_ok']}
                for r, n, s, ok in zip(rows, exact, seconds, guarded, strict=True)]}


def cross_fit(protocols, features, comparators, outcomes):
    profiles = {}
    for room, protocol in protocols.items():
        scores = [median(r['values'][word] for r in features[room].values()) for word in protocol['roles']]
        index = int(np.argmax(scores))
        profiles[room] = (CASES[index], scores[index], scores)

    def choose(room, threshold, fallback):
        case, severity, _ = profiles[room]
        return (True, case) if threshold is not None and severity >= threshold else (False, fallback)

    def evaluate(room, mode, name, decision_seconds=0.):
        reference = comparators[room]
        rows = outcomes[room][name] if mode else reference['fixed_rules'][name]['seeds']
        if not mode:
            rows = [{**r, 'compute_seconds': r['compute_seconds'] + features[room][str(r['seed'])]['seconds']}
                    for r in rows]
        return result(rows, decision_seconds, reference['native'], mode)

    selections = {}
    for held in TRANSFER:
        training = [room for room in protocols if room != held]
        cutoffs = [None, *sorted({profiles[room][1] for room in training}, reverse=True)]
        best = None
        for cutoff in cutoffs:
            for fallback in FIXED:
                choices = {room: choose(room, cutoff, fallback) for room in training}
                fitted = [evaluate(room, *choice) for room, choice in choices.items()]
                key = (all(r['all_selected_guards'] for r in fitted), sum(r['guarded_exact'] for r in fitted),
                       -sum(mode for mode, _ in choices.values()))
                if best is None or key > best[0]:
                    best = (key, cutoff, fallback, choices)
        _, threshold, fallback, train_choices = best
        start = perf_counter()
        mode, name = choose(held, threshold, fallback)
        elapsed = perf_counter() - start
        selections[held] = {'training_rooms': training, 'cutoff': threshold, 'fallback': fallback,
                            'training_choices': {room: list(choice) for room, choice in train_choices.items()},
                            'test_severities': profiles[held][2],
                            'plane': mode, 'selection': name, 'decision_seconds': elapsed}
    freeze(OUT / 'choices.json', selections)
    comparisons = {}
    for room, selection in selections.items():
        mode, name = selection['plane'], selection['selection']
        fixed = comparators[room]
        selected = evaluate(room, mode, name, selection['decision_seconds'])
        alternatives = {case: evaluate(room, True, case) for case in CASES}
        comparisons[room] = {**selected, 'selection': name, 'plane': mode, 'native': fixed['native'],
                             'case': name if mode else fixed['fixed_rules'][name]['case'],
                             'strongest_fixed': fixed['strongest_fixed'], 'lead': selected['guarded_exact'] - fixed['strongest_fixed'],
                             'vs_native': selected['guarded_exact'] - fixed['native'], 'plane_arms': alternatives}
        print(room, mode, name, selected['guarded_exact'], 'lead', comparisons[room]['lead'], flush=True)
    leads = [r['lead'] for r in comparisons.values()]
    passed = all(r['all_selected_guards'] for r in comparisons.values())
    ready = max(leads) >= 1 and sum(leads) >= 0 and passed
    freeze(OUT / 'decision.json', {
        'design_sha256': sha(OUT / 'design.json'), 'scoring_inputs_sha256': sha(OUT / 'scoring_inputs.json'),
        'choices_sha256': sha(OUT / 'choices.json'),
        'arm_scores_sha256': sha(OUT / 'arm_scores.json'), 'comparisons': comparisons,
        'summed_lead': sum(leads), 'all_selected_guards': passed, 'meets_readiness_gate': ready,
        'confirmation_frozen': False, 'formal_stage5_complete': False,
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = inputs()
    protocols = {room: archive_check(folder) for room, (_, folder) in sources.items()}
    baseline_path = BASE / 'stage5_recovery_step2_20261203/full_weight_headroom.json'
    comparator_paths = [baseline_path, toy.OUT / 'matrix/development_decision.json', plane.MATRIX / 'development_decision.json']
    toy_reference = read(comparator_paths[1])
    comparator = {**read(baseline_path), 'toy_display': {**toy_reference, 'fixed_rules': toy_reference['policies']},
                  FLORAL: read(comparator_paths[2])}
    for room, data in comparator.items():
        require(data['audit']['audited_endpoints'] == 27 and len(set(data['fixed_rules']) & set(FIXED)) == 8 and
                max(data['fixed_rules'][name]['guarded_exact'] for name in FIXED) == data['strongest_fixed'],
                f'Invalid comparator in {room}')
    design_path = OUT / 'design.json'
    sealed_runner = OUT / 'runner_at_registration.py'
    registration_code = sealed_runner if sealed_runner.exists() else Path(__file__)
    code = {str(Path(__file__)): sha(registration_code), str(Path(plane.__file__)): sha(Path(plane.__file__)),
            str(runner.RECIPE): sha(runner.RECIPE)}
    freeze(design_path, {
        'code_sha256': code,
        'comparator_sha256': {str(p): sha(p) for p in comparator_paths},
        'protocol_sha256': {room: sha(folder / 'protocol.json') for room, (_, folder) in sources.items()},
        'floral_development_only': True, 'transfer_rooms': list(TRANSFER),
        'feature': 'Median across warm seeds of the median over each fixture’s archived fit-only split parents '
                   'of hypot(signed center distance from fit SVD plane, largest sigma) divided by fit quad height.',
        'selector': 'Fit one severity threshold and fallback fixed rule on the other rooms. If the higher-severity '
                    'fixture meets the threshold, use plane Combined there. Otherwise use the chosen fit-only fixed rule.',
        'training_objective': 'All selected guards first, then summed guarded exact reads, then fewer plane '
                              'choices. Remaining ties use descending threshold and registered fixed rule order. '
                              'Candidate thresholds are training severities plus disabling plane Combined.',
        'fitting': 'For each held-out room, exclude all of its reconstruction outcomes from its fit. Floral '
                   'informed the recipe and is training-only. The other three rooms have released historical outcomes.',
        'budget': 'Same archived parent/donor IDs, schedule, K=2 photos, losses, 16 splits and cap; release models '
                  'before scoring. Charge fit feature and decision time alongside the replay or fallback rule timing.',
    })
    prior_evaluation = BASE / 'stage5_recovery_step3_20261203/decision.json'
    richer = read(prior_evaluation)['evaluation']['full_weight']
    for room in TRANSFER[:2]:
        for name in FIXED:
            aggregate = comparator[room]['fixed_rules'][name]
            per_seed = richer[room]['policies'][name]
            require(all(aggregate[key] == per_seed[key] for key in ('case', 'raw_exact', 'guarded_exact', 'all_selected_guards')),
                    f'Archived fixed-rule mismatch in {room}/{name}')
            comparator[room]['fixed_rules'][name] = per_seed
    freeze(OUT / 'scoring_inputs.json', {
        'design_sha256': sha(design_path), 'scoring_runner_sha256': sha(Path(__file__)),
        'prior_full_weight_per_seed_fixed_rules_sha256': sha(prior_evaluation),
        'change': 'Join the registered beverage and dinosaur fixed-rule aggregates to their archived '
                  'per-seed rows. Match placement, exact totals and eligibility before using per-seed timing.',
    })
    features_path = OUT / 'fit_features.json'
    if not features_path.exists():
        freeze(features_path, {room: measure(folder, protocols[room]) for room, (_, folder) in sources.items()})
    features = read(features_path)
    score_path = OUT / 'arm_scores.json'
    if not score_path.exists():
        run_arms(sources, protocols)
        arm_scores(sources, features)
    scores = read(score_path)
    cross_fit(protocols, features, comparator, scores)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    main()
