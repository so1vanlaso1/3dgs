"""Evaluate the frozen development-first Stage 5 endpoint matrix (CPU, post-scoring only).

This module implements the scoring rules frozen by amendment
stage5-amendment-01-development-first-20261205 on top of the unchanged per-seed gate
implementation in evaluate_split_or_rescan_stage5_recovery_step3.evaluate_case:

  * endpoint availability, where a missing or unverified endpoint makes the affected oracle
    comparison 'undetermined' instead of silently reducing the action space;
  * family oracle headroom (ordinary / two-scale / full), distinct from guard failure
    ('no_feasible_lead');
  * the eight registered fixed comparators plus the same-recipe fixed two-scale comparator;
  * the matched single-scale vs two-scale comparison (identical fixture, photographs,
    parent/donor installation and schedule), validated from the saved receipts;
  * charged-time compute accounting (replay + online selection work + decision seconds);
  * the development readiness gate that authorizes the deferred third-room search.

No GPU work and no file I/O happens here: every input is a metrics row in the frozen
checks.score shape (from scored batch artifacts or synthetic/released records), and the
orchestrator supplies availability. The regression tests exercise every frozen rule.
"""

from math import fsum, isfinite

import evaluate_split_or_rescan_stage5_recovery_step3 as step3


SEEDS = (43, 71, 101)
SPLIT_DOSE = 16
GAUSSIAN_CAP = 120064
MEAN_DB_FLOOR = -0.10
WORST_DB_FLOOR = -0.50
CHARGED_TIME_LIMIT = 180
MINIMUM_LEAD = 1
ORDINARY_CASES = ('AA', 'BA', 'CA', 'DA', 'EA', 'AB', 'AC', 'AD', 'AE')
DIRECTIONS = ('DA', 'AD')
REQUIRED_ROOM_IDS = ('rank04_play_running', 'rank06_seek_undefeated')
# The eight registered fixed policies in their frozen registration order, followed by the
# same-recipe fixed two-scale comparator. Ties resolve to the earliest entry in this order.
FIXED_ORDER = ('native', 'split', 'targeted', 'combined', 'wide', 'frequency', 'coverage',
               'residual_targeted', 'fixed_two_scale')
FIXED_POLICIES = FIXED_ORDER[:-1]
WIDTH_POLICIES = {'split', 'targeted', 'combined', 'wide', 'coverage'}
# Receipt fields the matched single-scale/two-scale comparison must share verbatim.
MATCHED_FIELDS = ('start_sha256', 'schedule_sha256', 'photo_frames', 'split', 'gaussians',
                  'optimizer_steps', 'forward_renders', 'backward_passes',
                  'supplemental_unique_images', 'target', 'action', 'seed')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evaluate_case(metrics, case, names, online, decision_seconds, native):
    """The frozen per-policy gate implementation, unchanged."""
    return step3.evaluate_case(metrics, case, names, online, decision_seconds, native)


def complete(rows):
    """True when one endpoint has a metrics row for every paired seed."""
    return isinstance(rows, dict) and set(rows) == set(SEEDS)


def character_edit_distance(reference, hypothesis):
    """Return the Levenshtein distance used to derive per-read character error rate."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, 1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref_char != hyp_char)))
        previous = current
    return previous[-1]


def row_from_scored_artifacts(words, score_frames_by_word, text_rows, context_rows, native_context,
                              receipt, timing):
    """Rebuild one checks.score-shaped metrics row from scored endpoint artifacts (CPU).

    The guard arithmetic mirrors probe_split_or_rescan_stage5_clothing_edge_placement.score:
    context deltas against the room's AA context, the frozen -0.10/-0.50 dB floors, the split
    dose and the exact-OCR row validation.
    """
    require(len(context_rows) == 25
            and len({r['frame'] for r in context_rows}) == 25
            and {r['frame'] for r in context_rows} == set(native_context),
            'Unpaired context views')
    delta = [float(r['off_target_psnr_db']) - float(native_context[r['frame']]) for r in context_rows]
    mean, worst = fsum(delta) / len(delta), min(delta)
    require(set(score_frames_by_word) == set(words), 'Score frame words do not match sealed words')
    expected = set()
    for word in words:
        frames = [str(frame) for frame in score_frames_by_word[word]]
        require(len(frames) == 2 and len(set(frames)) == 2,
                f'{word} must have exactly two distinct sealed score frames')
        expected.update((word, frame) for frame in frames)
    observed = [(r['target'], str(r['frame'])) for r in text_rows]
    require(len(text_rows) == len(expected)
            and len(set(observed)) == len(observed)
            and set(observed) == expected
            and all(int(r['exact']) in (0, 1)
                    and int(r['exact']) == (r['ocr'] == r['target']) for r in text_rows),
            'Invalid score rows')
    exact_by_word = {word: sum(int(r['exact']) for r in text_rows if r['target'] == word)
                     for word in words}
    require(all(0 <= exact_by_word[word] <= 2 for word in words)
            and sum(exact_by_word.values()) <= 4, 'Exact-read count exceeds four sealed reads')
    cer_errors_by_word = {word: sum(character_edit_distance(word, r['ocr'])
                                    for r in text_rows if r['target'] == word)
                          for word in words}
    cer_characters_by_word = {word: len(word) * len(score_frames_by_word[word]) for word in words}
    cer_errors = sum(cer_errors_by_word.values())
    cer_characters = sum(cer_characters_by_word.values())
    split = receipt['split'] or {}
    return {
        **{f'{word}_exact': exact_by_word[word] for word in words},
        **{f'{word}_cer_errors': cer_errors_by_word[word] for word in words},
        **{f'{word}_cer_characters': cer_characters_by_word[word] for word in words},
        **{f'{word}_cer': cer_errors_by_word[word] / cer_characters_by_word[word]
           for word in words},
        'exact_reads': sum(exact_by_word.values()),
        'cer_errors': cer_errors, 'cer_characters': cer_characters,
        'cer': cer_errors / cer_characters,
        'guard_pass': str(isfinite(mean) and isfinite(worst) and mean >= MEAN_DB_FLOOR
                          and worst >= WORST_DB_FLOOR),
        'split_failed': str(split.get('failed', False)),
        'realized_splits': split.get('realized_splits', 0),
        'mean_context_delta_db': mean, 'worst_context_delta_db': worst,
        'replay_seconds': timing['end_to_end_seconds'],
    }


def policy_online(case, name, work, width_seconds=None):
    """The panel's frozen online-work charging rule, extended for the two-scale directions.

    'oracle_endpoint' charges only the endpoint's intrinsic cost (allocation for B/D actions);
    policy selection work is charged to the policies that actually perform it, so no family's
    headroom is inflated or deflated by another policy's accounting.
    """
    if name in ('candidate', 'residual_targeted', 'frequency',
                'plane_candidate_single_scale', 'plane_candidate_two_scale'):
        seconds = work['restore_seconds'] + work['feature_seconds']
    elif name in WIDTH_POLICIES or name == 'fixed_plane_combined':
        seconds = work['width_seconds']
    else:
        seconds = 0.
    if 'B' in case or 'D' in case:
        seconds += work['allocation_seconds']
    if width_seconds is not None:
        seconds += width_seconds
    return seconds


def decision_seconds_for(name, choices, width_seconds=None):
    if name in ('candidate', 'residual_targeted', 'frequency',
                'plane_candidate_single_scale', 'plane_candidate_two_scale'):
        # Width selection is charged once, as online selection work (policy_online); the
        # decision seconds are the sealed candidate decision only.
        return shared_seconds_per_seed(choices['seconds']['candidate'])
    if name == 'fixed_two_scale':
        # This policy consumes the already-sealed ordinary Combined fixture selection.
        return shared_seconds_per_seed(choices['seconds']['combined'])
    return shared_seconds_per_seed(choices['seconds'][name])


def shared_seconds_per_seed(seconds):
    """Amortize one room-level operation evenly across the three required seeds."""
    value = float(seconds)
    require(isfinite(value) and value >= 0, 'Shared timing must be finite and nonnegative')
    return value / len(SEEDS)


def fixture_index_of(case):
    """The joint.branch convention: the action sits in position 0 unless case[1] == 'A'."""
    require('D' in case or case in ORDINARY_CASES, f'Unknown case {case}')
    return 0 if case[1] == 'A' else 1


def direction_for_fixture_index(index):
    """The two-scale plane direction that acts on words[index]."""
    require(index in (0, 1), 'Fixture index out of range')
    return 'DA' if index == 0 else 'AD'


def fixed_policy_results(words, ordinary, choices, native):
    """Score the eight registered fixed policies from the ordinary matrix rows.

    A fixed policy whose sealed case has incomplete rows is returned as unavailable; the room
    is then undetermined, never silently re-scored over a reduced action space.
    """
    results = {}
    for name in FIXED_POLICIES:
        case = choices['cases'][name]
        require(case in ORDINARY_CASES, f'Unknown fixed case {case} for {name}')
        if not complete(ordinary.get(case, {})):
            results[name] = {'case': case, 'unavailable': True, 'raw_exact': None,
                             'guarded_exact': None, 'all_selected_guards': False, 'seeds': []}
            continue
        metrics = {(seed, case): ordinary[case][seed] for seed in SEEDS}
        online = {seed: policy_online(case, name, choices['per_seed_feature_work'][str(seed)])
                  for seed in SEEDS}
        results[name] = evaluate_case(metrics, case, words, online,
                                      choices['seconds'][name], native)
    return results


def strongest_comparator(results, names=None):
    """Deterministic strongest comparator: max guarded_exact, ties to the frozen order."""
    names = names if names is not None else FIXED_ORDER
    available = [name for name in names if not results[name].get('unavailable')]
    if not available:
        return None, None, []
    best = max(available, key=lambda name: results[name]['guarded_exact'])
    value = results[best]['guarded_exact']
    tied = sorted(name for name in names if results[name].get('guarded_exact') == value)
    return best, value, tied


def family_oracle(results, availability):
    """Oracle headroom over one family with the frozen undetermined rule.

    results/availability are keyed by the same endpoint keys; results may omit unavailable
    endpoints. A missing or unverified endpoint yields 'undetermined' (the action space is never
    silently reduced); present-but-ineligible endpoints yield 'no_feasible_lead'; otherwise the
    value is the maximum raw_exact over guard-eligible endpoints.
    """
    require(set(results) <= set(availability), 'Oracle results contain unknown endpoints')
    missing = sorted(str(key) for key, present in availability.items() if not present)
    if missing:
        return {'status': 'undetermined', 'value': None, 'missing': missing, 'eligible': []}
    require(set(results) == set(availability), 'Oracle inputs disagree on the endpoint set')
    eligible = [key for key, result in results.items() if result['all_selected_guards']]
    if not eligible:
        return {'status': 'no_feasible_lead', 'value': None, 'missing': [], 'eligible': [],
                'best_ineligible_raw': max(result['raw_exact'] for result in results.values())}
    value = max(results[key]['raw_exact'] for key in eligible)
    return {'status': 'determined', 'value': value, 'missing': [], 'eligible': sorted(map(str, eligible))}


def validate_matched(control, candidate, control_installation_sha, candidate_installation_sha,
                     control_schedule_sha, candidate_schedule_sha, case):
    """The matched single-scale/two-scale comparison must differ only in the photo loss."""
    problems = []
    if control.get('case') != case or candidate.get('case') != case:
        problems.append('case identity')
    for label, receipt in (('control', control), ('candidate', candidate)):
        for field in MATCHED_FIELDS:
            if field not in receipt or receipt[field] is None or receipt[field] == '':
                problems.append(f'{label} missing receipt field:{field}')
    for field in MATCHED_FIELDS:
        if (field in control and field in candidate and control[field] is not None
                and candidate[field] is not None and control[field] != candidate[field]):
            problems.append(field)
    if not control_installation_sha or not candidate_installation_sha:
        problems.append('missing installation.json sha256')
    elif control_installation_sha != candidate_installation_sha:
        problems.append('installation.json sha256')
    if not control_schedule_sha or not candidate_schedule_sha:
        problems.append('missing branch schedule.json sha256')
    elif control_schedule_sha != candidate_schedule_sha:
        problems.append('schedule.json sha256')
    return {'problems': problems,
            'compared_fields': list(MATCHED_FIELDS) + ['installation.json sha256',
                                                       'schedule.json sha256', 'case']}


def charged_seconds(replay_seconds, online_seconds, decision):
    """The frozen charged-time accounting: replay + online selection work + decision."""
    return fsum((float(replay_seconds), float(online_seconds), float(decision)))


def evaluate_room(room, ordinary, plane_control, two_scale, choices, width_seconds,
                  receipts, installation_sha, schedule_sha, matched_controls=None):
    """Assemble one room's frozen-amendment evaluation from scored batch artifacts.

    ordinary: {case: {seed: row}} for the nine ordinary cases (from per_seed.csv).
    plane_control: {seed: row} for the residual-selected single-scale plane endpoint.
    two_scale: {case: {seed: row}} for both two-scale directions.
    width_seconds: {case: measured width-selection seconds}.
    receipts/installation_sha/schedule_sha: {(family, case, seed): value}.
    Missing endpoints degrade the room to 'undetermined'; nothing is silently dropped.
    """
    words = list(room['words_sealed_order'])
    residual_case = choices['cases']['candidate']
    require(residual_case in DIRECTIONS, 'The sealed residual candidate is not a plane direction')
    combined_case = choices['cases']['combined']
    fixed_two_scale_case = direction_for_fixture_index(fixture_index_of(combined_case))
    work = choices['per_seed_feature_work']

    ordinary = {case: ordinary.get(case, {}) for case in ORDINARY_CASES}
    two_scale = {case: two_scale.get(case, {}) for case in DIRECTIONS}
    native_rows = {seed: ordinary['AA'].get(seed) for seed in SEEDS}
    native_available = all(row is not None for row in native_rows.values())
    native = (fsum(int(native_rows[seed][f'{word}_exact']) for word in words for seed in SEEDS)
              if native_available else None)

    fixed_results = fixed_policy_results(words, ordinary, choices, native or 0)

    def two_scale_case_result(case, policy='oracle_endpoint'):
        if not complete(two_scale.get(case, {})):
            return None
        if policy == 'fixed_two_scale':
            online = {seed: policy_online(
                case, 'fixed_two_scale', work[str(seed)],
                work[str(seed)]['width_seconds'] + shared_seconds_per_seed(width_seconds.get(case, 0.)))
                for seed in SEEDS}
            decision = decision_seconds_for('fixed_two_scale', choices)
        else:
            online = {seed: policy_online(case, 'oracle_endpoint', work[str(seed)])
                      for seed in SEEDS}
            decision = 0.
        return evaluate_case({(seed, case): two_scale[case][seed] for seed in SEEDS}, case, words,
                             online, decision, native or 0)

    fixed_two_result = two_scale_case_result(fixed_two_scale_case, 'fixed_two_scale')
    if fixed_two_result is None:
        fixed_results['fixed_two_scale'] = {'case': fixed_two_scale_case, 'unavailable': True,
                                            'raw_exact': None, 'guarded_exact': None,
                                            'all_selected_guards': False, 'seeds': []}
    else:
        fixed_results['fixed_two_scale'] = fixed_two_result

    control_complete = complete(plane_control)
    candidates = {}
    if control_complete and native_available:
        candidates['plane_candidate_single_scale'] = evaluate_case(
            {(seed, residual_case): plane_control[seed] for seed in SEEDS}, residual_case, words,
            {seed: policy_online(residual_case, 'plane_candidate_single_scale', work[str(seed)])
             for seed in SEEDS},
            decision_seconds_for('plane_candidate_single_scale', choices), native)
    if complete(two_scale.get(residual_case, {})) and native_available:
        candidates['plane_candidate_two_scale'] = evaluate_case(
            {(seed, residual_case): two_scale[residual_case][seed] for seed in SEEDS},
            residual_case, words,
            {seed: policy_online(residual_case, 'plane_candidate_two_scale', work[str(seed)],
                                 shared_seconds_per_seed(width_seconds.get(residual_case, 0.)))
             for seed in SEEDS},
            decision_seconds_for('plane_candidate_two_scale', choices,
                                 shared_seconds_per_seed(width_seconds.get(residual_case, 0.))), native)
    for name in ('plane_candidate_single_scale', 'plane_candidate_two_scale'):
        candidates.setdefault(name, {'case': residual_case, 'unavailable': True, 'raw_exact': None,
                                     'guarded_exact': None, 'all_selected_guards': False,
                                     'seeds': []})

    # --- Family oracle headroom with the undetermined rule. ---
    ordinary_results = {}
    for case in ORDINARY_CASES:
        if complete(ordinary[case]):
            ordinary_results[('ordinary', case)] = evaluate_case(
                {(seed, case): ordinary[case][seed] for seed in SEEDS}, case, words,
                {seed: policy_online(case, 'oracle_endpoint', work[str(seed)]) for seed in SEEDS},
                0., native or 0)
    two_scale_results = {}
    for case in DIRECTIONS:
        result = two_scale_case_result(case)
        if result is not None:
            two_scale_results[('two_scale', case)] = result
    control_results = {}
    if control_complete and native_available:
        control_results[('control', residual_case)] = evaluate_case(
            {(seed, residual_case): plane_control[seed] for seed in SEEDS}, residual_case, words,
            {seed: policy_online(residual_case, 'oracle_endpoint', work[str(seed)])
             for seed in SEEDS}, 0., native)

    ordinary_availability = {('ordinary', case): complete(ordinary[case]) for case in ORDINARY_CASES}
    two_scale_availability = {('two_scale', case): complete(two_scale.get(case, {}))
                              for case in DIRECTIONS}
    control_availability = {('control', residual_case): control_complete and native_available}
    ordinary_oracle = family_oracle({k: v for k, v in ordinary_results.items()},
                                    {k: ordinary_availability[k] for k in ordinary_availability})
    two_scale_oracle = family_oracle(two_scale_results, two_scale_availability)
    full_results = {**ordinary_results, **two_scale_results, **control_results}
    full_availability = {**ordinary_availability, **two_scale_availability, **control_availability}
    full_oracle = family_oracle(full_results, full_availability)

    # --- Matched single-scale vs two-scale validation across every seed. ---
    matched_problems, matched_fields, matched_pairs_compared = [], None, 0
    matched_controls = matched_controls or {residual_case: plane_control}
    for case in DIRECTIONS:
        control_rows = matched_controls.get(case, {})
        if not complete(control_rows) or not complete(two_scale.get(case, {})):
            matched_problems.append(f'{case}: matched endpoints incomplete')
            continue
        for seed in SEEDS:
            keys = (('plane_control', case, seed), ('two_scale', case, seed))
            if any(key not in receipts or key not in installation_sha or key not in schedule_sha
                   for key in keys):
                matched_problems.append(f'{case}/{seed}: matched evidence record missing')
                continue
            check = validate_matched(
                receipts[keys[0]], receipts[keys[1]],
                installation_sha[keys[0]], installation_sha[keys[1]],
                schedule_sha[keys[0]], schedule_sha[keys[1]], case)
            matched_pairs_compared += 1
            matched_problems.extend(f'{case}/{seed}:{problem}' for problem in check['problems'])
            matched_fields = check['compared_fields']

    strongest_name, strongest_value, tied = strongest_comparator(fixed_results)
    single_name, single_value, single_tied = strongest_comparator(fixed_results, FIXED_POLICIES)
    for oracle in (ordinary_oracle, two_scale_oracle, full_oracle):
        if oracle['status'] == 'determined' and strongest_value is not None:
            oracle['headroom_vs_package_baseline'] = oracle['value'] - strongest_value
        else:
            oracle['headroom_vs_package_baseline'] = None
        if oracle['status'] == 'determined' and single_value is not None:
            oracle['headroom_vs_single_scale_fixed'] = oracle['value'] - single_value
        else:
            oracle['headroom_vs_single_scale_fixed'] = None

    candidate_two = candidates['plane_candidate_two_scale']
    candidate_one = candidates['plane_candidate_single_scale']
    fixed_two = fixed_results['fixed_two_scale']
    available = (not candidate_two.get('unavailable') and not candidate_one.get('unavailable')
                 and strongest_value is not None)
    # Package leadership: a win shared by the fixed two-scale policy supports the intervention
    # package; incremental selection value requires a distinct successful choice.
    package_leader = None
    if not fixed_two.get('unavailable') and not candidate_two.get('unavailable'):
        package_leader = ('plane_candidate_two_scale', candidate_two) if \
            candidate_two['guarded_exact'] >= fixed_two['guarded_exact'] else \
            ('fixed_two_scale', fixed_two)
    elif not fixed_two.get('unavailable'):
        package_leader = ('fixed_two_scale', fixed_two)
    elif not candidate_two.get('unavailable'):
        package_leader = ('plane_candidate_two_scale', candidate_two)
    lead_package = (package_leader[1]['guarded_exact'] - single_value
                    if package_leader and single_value is not None else None)
    lead_selection = (candidate_two['guarded_exact'] - fixed_two['guarded_exact']
                      if not candidate_two.get('unavailable') and not fixed_two.get('unavailable')
                      else None)
    vs_control = (candidate_two['raw_exact'] - candidate_one['raw_exact']) if available else None
    gain = bool(package_leader and single_value is not None
                and package_leader[1]['all_selected_guards'] and lead_package >= MINIMUM_LEAD
                and package_leader[1]['guarded_exact'] >= native)
    determined = (native_available
                  and not any(result.get('unavailable') for result in fixed_results.values())
                  and not any(result.get('unavailable') for result in candidates.values())
                  and ordinary_oracle['status'] != 'undetermined'
                  and two_scale_oracle['status'] != 'undetermined'
                  and full_oracle['status'] != 'undetermined' and not matched_problems)
    return {'room': room['room'], 'words': words, 'residual_case': residual_case,
            'combined_case': combined_case, 'fixed_two_scale_case': fixed_two_scale_case,
            'native': native, 'policies': {**fixed_results, **candidates},
            'strongest_fixed': strongest_name, 'strongest_fixed_guarded': strongest_value,
            'strongest_fixed_ties': tied,
            'single_scale_baseline': {'name': single_name, 'guarded_exact': single_value,
                                      'ties': single_tied},
            'package_leader': package_leader[0] if package_leader else None,
            'oracles': {'ordinary': ordinary_oracle, 'two_scale': two_scale_oracle,
                        'full': full_oracle},
            'matched_validation': {'all_matched': not matched_problems,
                                   'problems': matched_problems, 'compared_fields': matched_fields,
                                   'pairs_compared': matched_pairs_compared},
            'lead_package': lead_package,
            'lead_selection_value': lead_selection,
            'lead_vs_matched_control': vs_control,
            'development_gain': gain,
            'status': 'determined' if determined else 'undetermined',
            'compute': compute_accounting(ordinary, plane_control, two_scale, choices,
                                          width_seconds, residual_case)}


def compute_accounting(ordinary, plane_control, two_scale, choices, width_seconds, residual_case):
    """The frozen charged-time accounting for every scored endpoint and policy."""
    work = choices['per_seed_feature_work']
    accounting = {'ordinary': {}, 'plane_control': {}, 'two_scale': {}, 'policies': {},
                  'online_work_sources': {
                      'width_selection': 'two_scale/width_timing_<case>.json (measured fit-only '
                                         '75th-percentile selection, charged once per direction)',
                      'feature_aggregation_across_seeds': 'residual_plane_choices.json '
                                                          'per_seed_feature_work (restore_seconds, '
                                                          'feature_seconds, allocation_seconds, '
                                                          'width_seconds)',
                      'synchronized_replay': 'measured_replay_work.json end_to_end_seconds '
                                             '(>= receipt replay_seconds)',
                      'decision_seconds': 'residual_plane_choices.json seconds (sealed before '
                                          'scoring; shared room-level decisions are divided by '
                                          'three for per-seed eligibility)',
                      'shared_attribution': 'One room-level selection or direction-width pass is '
                                            'counted once in total and apportioned equally across '
                                            'the three paired seeds; standalone single-seed cost '
                                            'uses the full shared amount.'}}
    for case in ORDINARY_CASES:
        accounting['ordinary'][case] = {
            str(seed): charged_seconds(ordinary[case][seed]['replay_seconds'],
                                       policy_online(case, 'oracle_endpoint', work[str(seed)]), 0.)
            for seed in SEEDS if seed in ordinary.get(case, {})}
    if complete(plane_control):
        accounting['plane_control'][residual_case] = {
            str(seed): charged_seconds(plane_control[seed]['replay_seconds'],
                                       policy_online(residual_case, 'plane_candidate_single_scale',
                                                     work[str(seed)]),
                                       decision_seconds_for('plane_candidate_single_scale',
                                                            choices))
            for seed in SEEDS}
    for case in DIRECTIONS:
        accounting['two_scale'][case] = {
            str(seed): charged_seconds(two_scale[case][seed]['replay_seconds'],
                                       policy_online(case, 'oracle_endpoint', work[str(seed)]), 0.)
            for seed in SEEDS if seed in two_scale.get(case, {})}
    fixed_case = direction_for_fixture_index(fixture_index_of(choices['cases']['combined']))
    if complete(two_scale.get(fixed_case, {})):
        accounting['policies']['fixed_two_scale'] = {
            str(seed): charged_seconds(
                two_scale[fixed_case][seed]['replay_seconds'],
                policy_online(fixed_case, 'fixed_two_scale', work[str(seed)],
                              work[str(seed)]['width_seconds']
                              + shared_seconds_per_seed(width_seconds.get(fixed_case, 0.))),
                decision_seconds_for('fixed_two_scale', choices))
            for seed in SEEDS}
        accounting['single_seed_standalone_seconds'] = {
            'fixed_two_scale': {
                str(seed): accounting['policies']['fixed_two_scale'][str(seed)]
                + (len(SEEDS) - 1) * (shared_seconds_per_seed(choices['seconds']['combined'])
                                      + shared_seconds_per_seed(width_seconds.get(fixed_case, 0.)))
                for seed in SEEDS}}
    return accounting


def readiness_gate(room_results):
    """The frozen two-room development gate; partial-room decisions are rejected."""
    require(set(room_results) == set(REQUIRED_ROOM_IDS)
            and len(room_results) == len(REQUIRED_ROOM_IDS),
            f'Readiness requires exactly the registered rooms {REQUIRED_ROOM_IDS}')
    require(all(result.get('room') == room for room, result in room_results.items()),
            'Readiness room keys must match the evaluated registered room identities')
    determined = all(result['status'] == 'determined' for result in room_results.values())
    matched = all(result['matched_validation']['all_matched'] for result in room_results.values())
    leads = {room: result['lead_package'] for room, result in room_results.items()}
    qualifying = sorted(room for room, result in room_results.items() if result['development_gain'])
    ready = bool(determined and matched and qualifying
                 and all(lead is not None for lead in leads.values())
                 and fsum(leads.values()) >= 0)
    return {'ready': ready, 'all_rooms_determined': determined, 'all_matched_validated': matched,
            'package_leads': leads, 'summed_package_lead': fsum(v for v in leads.values()
                                                                if v is not None),
            'qualifying_rooms': qualifying,
            'selection_value_leads': {room: result['lead_selection_value']
                                      for room, result in room_results.items()},
            'on_pass': 'authorize the deferred third-room confirmation search under the frozen '
                       'admission rules',
            'on_fail': 'Stage 5 remains open with a development-only conclusion; no confirmation '
                       'search; any continuation requires a new dated amendment'}
