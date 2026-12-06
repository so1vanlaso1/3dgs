"""Regression tests for the frozen Stage 5 endpoint-matrix scoring rules.

CPU-only. Uses synthetic records plus released results (the rank30 residual-plane matrix and
the released two-scale development decision) exactly as the amendment's scoring audit permits.
Covers the eight mandated scenarios: tied policy scores, failed selected guards, native
fallback for failed fixed policies, missing intervention endpoints, ordinary-placement and
two-scale-placement oracle headroom, same-recipe fixed comparator scoring and cross-target OCR
changes, plus matched-comparison validation and charged-time accounting.
"""

import csv
import importlib
import json
from math import isfinite
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

ev = importlib.import_module('evaluate_split_or_rescan_stage5_endpoint_matrix')

WORDS = ('ALPHA', 'BETA')
SEEDS = ev.SEEDS
ROOT = Path('results/split_or_rescan')
RELEASED_MATRIX = ROOT / 'stage5_recovery_step3_residual_plane_two_rooms_20261204/development/rank30/matrix'
RELEASED_TWO_SCALE = ROOT / 'stage5_recovery_step3_residual_plane_two_rooms_20261204/two_scale_development/rank30'


def row(exact=(2, 1), mean_db=0.0, worst_db=-0.1, split_failed='False', realized=None,
        replay=60.0, case='AA'):
    """One synthetic metrics row in the frozen checks.score shape."""
    if realized is None:
        realized = 16 if 'B' in case or 'D' in case else 0
    return {f'{word}_exact': count for word, count in zip(WORDS, exact)} | {
        'guard_pass': str(isfinite(mean_db) and isfinite(worst_db)
                          and mean_db >= ev.MEAN_DB_FLOOR and worst_db >= ev.WORST_DB_FLOOR),
        'split_failed': split_failed, 'realized_splits': realized,
        'mean_context_delta_db': mean_db, 'worst_context_delta_db': worst_db,
        'replay_seconds': replay}


def choices_fixture(combined='DA', candidate='DA'):
    seconds = {'native': 0.1, 'split': 0.2, 'targeted': 0.3, 'combined': 0.4, 'wide': 0.5,
               'frequency': 0.6, 'coverage': 0.7, 'residual_targeted': 0.8,
               'candidate': 0.9, 'fixed_plane_combined': 1.0}
    return {'cases': {'native': 'AA', 'split': 'BA', 'targeted': 'CA', 'combined': combined,
                      'wide': 'EA', 'frequency': 'CA', 'coverage': 'AE',
                      'residual_targeted': 'CA', 'candidate': candidate,
                      'fixed_plane_combined': combined.replace('C', 'D')},
            'seconds': seconds,
            'per_seed_feature_work': {str(seed): {'restore_seconds': 1.0, 'feature_seconds': 2.0,
                                                  'allocation_seconds': 0.5, 'width_seconds': 0.25}
                                      for seed in SEEDS}}


ORDINARY_TOTALS = {'AA': (2, 1), 'BA': (2, 2), 'CA': (3, 1), 'DA': (3, 2), 'EA': (2, 1),
                   'AB': (1, 2), 'AC': (2, 2), 'AD': (3, 1), 'AE': (2, 2)}


def ordinary_fixture():
    return {case: {seed: row(exact, case=case) for seed in SEEDS}
            for case, exact in ORDINARY_TOTALS.items()}


def two_scale_fixture(residual_value=(4, 2), other_value=(3, 2)):
    return {'DA': {seed: row(residual_value, case='DA') for seed in SEEDS},
            'AD': {seed: row(other_value, case='AD') for seed in SEEDS}}


def plane_fixture(value=(3, 1)):
    return {seed: row(value, case='DA') for seed in SEEDS}


def room_entry(room='synthetic_room'):
    return {'room': room, 'words_sealed_order': list(WORDS)}


def receipts_fixture():
    receipts, installation, schedule = {}, {}, {}
    for family in ('plane_control', 'two_scale'):
        for case in ev.DIRECTIONS:
            for seed in SEEDS:
                word = WORDS[0 if case == 'DA' else 1]
                receipts[(family, case, seed)] = {
                    'case': case, 'target': word, 'action': 'D', 'seed': seed,
                    'start_sha256': f'warm{seed}', 'schedule_sha256': f'sched{seed}',
                    'photo_frames': [11, 12],
                    'split': {'parents': [1], 'donors': [2], 'failed': False, 'realized_splits': 16},
                    'gaussians': ev.GAUSSIAN_CAP, 'optimizer_steps': 1100, 'forward_renders': 1200,
                    'backward_passes': 1200, 'supplemental_unique_images': 2}
                installation[(family, case, seed)] = f'install_{seed}_{case}'
                schedule[(family, case, seed)] = f'sched{seed}'
    return receipts, installation, schedule


def evaluate(room=None, ordinary=None, plane=None, two_scale=None, choices=None,
             width_seconds=None, receipts=None, installation=None, schedule=None,
             matched_controls=None):
    default_receipts, default_installation, default_schedule = receipts_fixture()
    plane_rows = plane if plane is not None else plane_fixture()
    matched_controls = (matched_controls if matched_controls is not None
                        else {'DA': plane_rows, 'AD': plane_fixture()})
    return ev.evaluate_room(
        room or room_entry(),
        ordinary if ordinary is not None else ordinary_fixture(),
        plane_rows,
        two_scale if two_scale is not None else two_scale_fixture(),
        choices or choices_fixture(),
        width_seconds if width_seconds is not None else {'DA': 0.4, 'AD': 0.35},
        receipts if receipts is not None else default_receipts,
        installation if installation is not None else default_installation,
        schedule if schedule is not None else default_schedule,
        matched_controls=matched_controls)


def total(case_rows):
    return sum(sum(int(value[f'{word}_exact']) for word in WORDS) for value in case_rows.values())


# --- 1. Tied policy scores --------------------------------------------------------------

def test_tied_policy_scores_resolve_to_the_frozen_order():
    ordinary = ordinary_fixture()
    for seed in SEEDS:
        ordinary['BA'][seed] = row((3, 2), case='BA')
        ordinary['EA'][seed] = row((3, 2), case='EA')
    result = evaluate(ordinary=ordinary)
    policies = result['policies']
    assert policies['split']['guarded_exact'] == policies['wide']['guarded_exact'] == 15
    # Within the eight registered fixed policies, split/combined/wide tie at 15; the frozen
    # registration order resolves the tie deterministically to 'split'.
    best, value, tied = ev.strongest_comparator(policies, ev.FIXED_POLICIES)
    assert value == 15
    assert set(tied) == {'split', 'combined', 'wide'}
    assert best == 'split'
    # The package baseline additionally contains fixed_two_scale (18 on the default fixture).
    package_best, package_value, package_tied = ev.strongest_comparator(policies)
    assert package_value == 18 and package_best == 'fixed_two_scale'
    assert package_tied == ['fixed_two_scale']


def test_tie_between_candidate_and_comparator_yields_zero_selection_lead():
    result = evaluate(two_scale=two_scale_fixture(residual_value=(3, 1), other_value=(3, 1)),
                      plane=plane_fixture((3, 1)))
    assert result['lead_vs_matched_control'] == 0
    assert result['lead_selection_value'] == 0
    assert result['development_gain'] is False


# --- 2/3. Failed guards and native fallback ----------------------------------------------

def test_failed_selected_guard_falls_back_to_native():
    ordinary = ordinary_fixture()
    ordinary['DA'][SEEDS[1]] = row((3, 2), worst_db=-0.6, case='DA')
    result = evaluate(ordinary=ordinary)
    da = ev.evaluate_case({(seed, 'DA'): ordinary['DA'][seed] for seed in SEEDS}, 'DA', WORDS,
                          {seed: 0.0 for seed in SEEDS}, 0.0, result['native'])
    assert da['all_selected_guards'] is False
    assert da['guarded_exact'] == result['native']
    assert da['raw_exact'] == 15
    # One ineligible endpoint does not void the family, but excludes it from the oracle.
    assert "('ordinary', 'DA')" not in str(result['oracles']['ordinary']['eligible'])


def test_fixed_policy_failure_uses_native_fallback():
    ordinary = ordinary_fixture()
    for seed in SEEDS:
        ordinary['CA'][seed] = row((3, 1), mean_db=-0.9, case='CA')
    result = evaluate(ordinary=ordinary)
    targeted = result['policies']['targeted']
    frequency = result['policies']['frequency']
    assert targeted['case'] == frequency['case'] == 'CA'
    assert targeted['guarded_exact'] == result['native']
    assert targeted['all_selected_guards'] is False
    assert targeted['raw_exact'] == 12
    # The fallback participates in the strongest-comparator comparison.
    assert result['strongest_fixed_guarded'] == max(
        policies['guarded_exact'] for policies in result['policies'].values()
        if not policies.get('unavailable'))


def test_frozen_guard_thresholds_and_split_dose():
    assert (ev.MEAN_DB_FLOOR, ev.WORST_DB_FLOOR) == (-0.10, -0.50)
    assert ev.CHARGED_TIME_LIMIT == 180 and ev.SPLIT_DOSE == 16 and ev.GAUSSIAN_CAP == 120064
    assert ev.SEEDS == (43, 71, 101)
    at_floor = row((2, 1), mean_db=-0.10, worst_db=-0.50, case='AA')
    metrics = ev.evaluate_case({(seed, 'AA'): at_floor for seed in SEEDS}, 'AA', WORDS,
                               {seed: 0.0 for seed in SEEDS}, 0.0, 6)
    assert metrics['all_selected_guards'] is True
    below = row((2, 1), mean_db=-0.1001, case='AA')
    metrics = ev.evaluate_case({(seed, 'AA'): below for seed in SEEDS}, 'AA', WORDS,
                               {seed: 0.0 for seed in SEEDS}, 0.0, 6)
    assert metrics['all_selected_guards'] is False
    bad_split = row((2, 1), case='DA', realized=15)
    metrics = ev.evaluate_case({(seed, 'DA'): bad_split for seed in SEEDS}, 'DA', WORDS,
                               {seed: 0.0 for seed in SEEDS}, 0.0, 6)
    assert metrics['all_selected_guards'] is False
    failed_split = row((2, 1), case='DA', split_failed='True', realized=16)
    metrics = ev.evaluate_case({(seed, 'DA'): failed_split for seed in SEEDS}, 'DA', WORDS,
                               {seed: 0.0 for seed in SEEDS}, 0.0, 6)
    assert metrics['all_selected_guards'] is False


# --- 4. Missing intervention endpoints ----------------------------------------------------

def test_missing_ordinary_endpoint_makes_only_affected_oracle_undetermined():
    ordinary = ordinary_fixture()
    del ordinary['EA']
    result = evaluate(ordinary=ordinary)
    assert result['oracles']['ordinary']['status'] == 'undetermined'
    assert result['oracles']['ordinary']['value'] is None
    assert result['oracles']['ordinary']['missing'] == [str(('ordinary', 'EA'))]
    assert result['oracles']['two_scale']['status'] == 'determined'
    assert result['oracles']['full']['status'] == 'undetermined'
    assert result['status'] == 'undetermined'


def test_missing_endpoint_never_silently_shrinks_the_action_space():
    ordinary = ordinary_fixture()
    del ordinary['EA']
    del ordinary['AC']
    result = evaluate(ordinary=ordinary)
    oracle = result['oracles']['ordinary']
    assert oracle['status'] == 'undetermined'
    assert oracle['value'] is None
    assert len(oracle['missing']) == 2
    present = [case for case in ordinary]
    subset_max = max(total(ordinary[case]) for case in present)
    # The undetermined oracle must not report the subset maximum as a usable value.
    assert oracle['value'] != subset_max or oracle['value'] is None


def test_missing_two_scale_direction_makes_two_scale_and_full_oracles_undetermined():
    two_scale = two_scale_fixture()
    del two_scale['AD']
    result = evaluate(two_scale=two_scale)
    assert result['oracles']['two_scale']['status'] == 'undetermined'
    assert result['oracles']['ordinary']['status'] == 'determined'
    assert result['oracles']['full']['status'] == 'undetermined'
    assert result['status'] == 'undetermined'


def test_missing_plane_control_makes_room_undetermined():
    result = evaluate(plane={SEEDS[0]: plane_fixture()[SEEDS[0]]})
    assert result['status'] == 'undetermined'
    assert result['policies']['plane_candidate_single_scale']['unavailable'] is True
    assert result['matched_validation']['all_matched'] is False


# --- 5/6. Oracle headroom ------------------------------------------------------------------

def test_ordinary_oracle_headroom():
    result = evaluate()
    oracle = result['oracles']['ordinary']
    assert oracle['status'] == 'determined'
    # Synthetic per-case totals across the three seeds; DA is the maximum.
    expected_max = max(total(ordinary_fixture()[case]) for case in ORDINARY_TOTALS)
    assert oracle['value'] == expected_max == 15
    assert str(('ordinary', 'DA')) in str(oracle['eligible'])
    assert oracle['headroom_vs_package_baseline'] == expected_max - result['strongest_fixed_guarded']
    assert oracle['headroom_vs_single_scale_fixed'] == (
        expected_max - result['single_scale_baseline']['guarded_exact'])


def test_two_scale_oracle_headroom():
    result = evaluate(two_scale=two_scale_fixture(residual_value=(5, 2), other_value=(4, 2)))
    oracle = result['oracles']['two_scale']
    assert oracle['status'] == 'determined'
    assert oracle['value'] == 21
    assert len(oracle['eligible']) == 2


def test_all_ineligible_family_reports_no_feasible_lead_not_undetermined():
    broken = {'DA': {seed: row((5, 2), worst_db=-0.8, case='DA') for seed in SEEDS},
              'AD': {seed: row((4, 3), mean_db=-0.5, case='AD') for seed in SEEDS}}
    result = evaluate(two_scale=broken)
    oracle = result['oracles']['two_scale']
    assert oracle['status'] == 'no_feasible_lead'
    assert oracle['value'] is None
    assert oracle['best_ineligible_raw'] == 21


# --- 7. Same-recipe fixed two-scale comparator ---------------------------------------------

def test_fixed_two_scale_comparator_follows_the_combined_rule_fixture():
    result = evaluate(choices=choices_fixture(combined='AC', candidate='DA'))
    assert result['fixed_two_scale_case'] == 'AD'
    policy = result['policies']['fixed_two_scale']
    assert policy['case'] == 'AD'
    assert policy['raw_exact'] == total(two_scale_fixture()['AD'])
    work = choices_fixture()['per_seed_feature_work']['43']
    assert policy['seeds'][0]['online_feature_seconds'] == pytest.approx(
        work['allocation_seconds'] + work['width_seconds'] + 0.35 / 3)
    assert policy['seeds'][0]['compute_seconds'] == pytest.approx(
        60.0 + work['allocation_seconds'] + work['width_seconds'] + 0.35 / 3 + 0.4 / 3)


def test_fixed_two_scale_on_the_residual_fixture_is_the_shared_win_case():
    result = evaluate(choices=choices_fixture(combined='DA', candidate='DA'))
    assert result['fixed_two_scale_case'] == 'DA' == result['residual_case']
    assert (result['policies']['fixed_two_scale']['raw_exact']
            == result['policies']['plane_candidate_two_scale']['raw_exact'])
    assert result['package_leader'] in ('fixed_two_scale', 'plane_candidate_two_scale')


def test_comparator_unavailable_when_two_scale_endpoint_missing():
    two_scale = two_scale_fixture()
    del two_scale['AD']
    result = evaluate(choices=choices_fixture(combined='AC'), two_scale=two_scale)
    assert result['policies']['fixed_two_scale']['unavailable'] is True
    assert result['status'] == 'undetermined'


# --- 8. Cross-target OCR changes ------------------------------------------------------------

def test_row_builder_counts_exact_reads_per_target():
    words = ('PLAY', 'RUNNING')
    score_frames = {'PLAY': [3100, 3260], 'RUNNING': [3100, 3260]}
    ocrs = {'PLAY': ('PLAY', 'PLA Y'), 'RUNNING': ('RUNNING', 'RUNNING')}
    text = [{'target': word, 'frame': str(frame), 'ocr': ocr, 'exact': int(ocr == word)}
            for word in words for frame, ocr in zip(score_frames[word], ocrs[word])]
    context = [{'frame': str(frame), 'off_target_psnr_db': 30.0 + frame / 1000}
               for frame in range(25)]
    native_context = {str(frame): 30.0 + frame / 1000 for frame in range(25)}
    built = ev.row_from_scored_artifacts(
        words, score_frames, text, context, native_context,
        {'split': {'failed': False, 'realized_splits': 16}}, {'end_to_end_seconds': 42.0})
    assert built['PLAY_exact'] == 1 and built['RUNNING_exact'] == 2
    assert built['exact_reads'] == 3
    assert built['cer_errors'] == 1 and built['cer_characters'] == 22
    assert built['guard_pass'] == 'True' and built['mean_context_delta_db'] == 0.0
    assert built['replay_seconds'] == 42.0


@pytest.mark.parametrize('mutation', ('swapped', 'missing', 'duplicate'))
def test_row_builder_rejects_swapped_missing_or_duplicate_word_frame_pairs(mutation):
    words = ('BEDDING', 'COTTON')
    frames = {'BEDDING': [25, 33], 'COTTON': [7, 26]}
    text = [{'target': word, 'frame': str(frame), 'ocr': word, 'exact': 1}
            for word, ids in frames.items() for frame in ids]
    if mutation == 'swapped':
        text[0]['target'] = 'COTTON'
    elif mutation == 'missing':
        text.pop()
    else:
        text[-1] = dict(text[0])
    context = [{'frame': str(frame), 'off_target_psnr_db': 30.0} for frame in range(25)]
    with pytest.raises(ValueError, match='Invalid score rows'):
        ev.row_from_scored_artifacts(words, frames, text, context,
                                     {str(frame): 30.0 for frame in range(25)},
                                     {'split': {'failed': False, 'realized_splits': 16}},
                                     {'end_to_end_seconds': 1.0})


def test_cross_target_ocr_change_does_not_leak_into_the_other_target():
    ordinary = ordinary_fixture()
    before = {seed: row((2, 1), case='DA') for seed in SEEDS}
    ordinary['DA'] = {seed: row((1, 1), case='DA') for seed in SEEDS}
    result = evaluate(ordinary=ordinary)
    kwargs = {seed: 0.0 for seed in SEEDS}
    da_after = ev.evaluate_case({(seed, 'DA'): ordinary['DA'][seed] for seed in SEEDS},
                                'DA', WORDS, kwargs, 0.0, result['native'])
    da_before = ev.evaluate_case({(seed, 'DA'): before[seed] for seed in SEEDS},
                                 'DA', WORDS, kwargs, 0.0, result['native'])
    assert da_before['raw_by_word'] == {'ALPHA': 6, 'BETA': 3}
    assert da_after['raw_by_word'] == {'ALPHA': 3, 'BETA': 3}
    assert da_after['raw_exact'] == da_before['raw_exact'] - 3
    # The unrelated split policy keeps its own attribution.
    assert result['policies']['split']['raw_by_word'] == {'ALPHA': 6, 'BETA': 6}


def test_row_builder_rejects_inconsistent_exact_flags():
    text = [{'target': 'A', 'frame': '1', 'ocr': 'A', 'exact': '0'},
            {'target': 'A', 'frame': '2', 'ocr': 'A', 'exact': '1'},
            {'target': 'B', 'frame': '3', 'ocr': 'B', 'exact': '1'},
            {'target': 'B', 'frame': '4', 'ocr': 'B', 'exact': '1'}]
    context = [{'frame': str(frame), 'off_target_psnr_db': 30.0} for frame in range(25)]
    with pytest.raises(ValueError, match='Invalid score rows'):
        ev.row_from_scored_artifacts(('A', 'B'), {'A': [1, 2], 'B': [3, 4]}, text, context,
                                     {str(frame): 30.0 for frame in range(25)},
                                     {'split': {'failed': False, 'realized_splits': 0}},
                                     {'end_to_end_seconds': 1.0})


# --- Matched comparison and charged time ----------------------------------------------------

def test_matched_validation_accepts_identical_installation_and_schedule():
    result = evaluate()
    assert result['matched_validation']['all_matched'] is True
    assert result['matched_validation']['pairs_compared'] == 6
    assert 'installation.json sha256' in result['matched_validation']['compared_fields']
    assert 'photo_frames' in result['matched_validation']['compared_fields']


def test_matched_validation_detects_divergent_photos_or_installation():
    receipts, installation, schedule = receipts_fixture()
    receipts[('two_scale', 'DA', SEEDS[0])] = dict(receipts[('two_scale', 'DA', SEEDS[0])],
                                                   photo_frames=[11, 99])
    installation[('two_scale', 'DA', SEEDS[0])] = 'different_installation'
    result = evaluate(receipts=receipts, installation=installation, schedule=schedule)
    problems = result['matched_validation']['problems']
    assert any('photo_frames' in problem for problem in problems)
    assert any('installation' in problem for problem in problems)
    assert result['status'] == 'undetermined'


def test_matched_validation_rejects_fields_missing_on_both_sides():
    receipts, installation, schedule = receipts_fixture()
    for family in ('plane_control', 'two_scale'):
        receipts[(family, 'AD', SEEDS[0])].pop('photo_frames')
    result = evaluate(receipts=receipts, installation=installation, schedule=schedule)
    assert result['matched_validation']['all_matched'] is False
    assert any('AD/43:control missing receipt field:photo_frames' == problem
               for problem in result['matched_validation']['problems'])
    assert any('AD/43:candidate missing receipt field:photo_frames' == problem
               for problem in result['matched_validation']['problems'])
    assert result['status'] == 'undetermined'


def test_charged_time_accounting_and_limit():
    assert ev.charged_seconds(60.0, 3.5, 0.9) == pytest.approx(64.4)
    at_limit = row((2, 1), replay=179.0, case='AA')
    metrics = ev.evaluate_case({(seed, 'AA'): at_limit for seed in SEEDS}, 'AA', WORDS,
                               {seed: 1.0 for seed in SEEDS}, 0.0, 6)
    assert metrics['all_selected_guards'] is True
    over = row((2, 1), replay=180.0, case='AA')
    metrics = ev.evaluate_case({(seed, 'AA'): over for seed in SEEDS}, 'AA', WORDS,
                               {seed: 1.0 for seed in SEEDS}, 0.0, 6)
    assert metrics['all_selected_guards'] is False  # 181.0 > 180


def test_two_scale_width_selection_is_charged_once_per_direction():
    result = evaluate(width_seconds={'DA': 2.0, 'AD': 3.0})
    accounting = result['compute']['two_scale']
    work = choices_fixture()['per_seed_feature_work']['43']
    assert accounting['DA']['43'] == pytest.approx(60.0 + work['allocation_seconds'])
    assert accounting['AD']['43'] == pytest.approx(60.0 + work['allocation_seconds'])
    fixed = result['compute']['policies']['fixed_two_scale']['43']
    assert fixed == pytest.approx(60.0 + work['allocation_seconds'] + work['width_seconds']
                                   + 2.0 / 3 + 0.4 / 3)
    assert 'width_selection' in result['compute']['online_work_sources']
    assert 'standalone single-seed' in result['compute']['online_work_sources']['shared_attribution']


def test_fixed_two_scale_combined_choice_charge_changes_the_180_second_gate():
    choices = choices_fixture(combined='DA', candidate='DA')
    choices['seconds']['combined'] = 9.0
    for seed in SEEDS:
        choices['per_seed_feature_work'][str(seed)]['width_seconds'] = 1.0
        choices['per_seed_feature_work'][str(seed)]['allocation_seconds'] = 1.0
    directions = {'DA': {seed: row((5, 2), replay=175.0, case='DA') for seed in SEEDS},
                  'AD': {seed: row((4, 2), replay=175.0, case='AD') for seed in SEEDS}}
    result = evaluate(choices=choices, two_scale=directions, width_seconds={'DA': 3.0, 'AD': 3.0})
    fixed = result['policies']['fixed_two_scale']
    assert fixed['case'] == 'DA'
    assert fixed['seeds'][0]['compute_seconds'] == pytest.approx(181.0)
    assert fixed['seeds'][0]['eligible'] is False
    assert fixed['all_selected_guards'] is False


def test_final_decision_rejects_partial_duplicate_or_unknown_room_identities():
    batch = importlib.import_module('run_split_or_rescan_stage5_development_batch')
    first, second = ev.REQUIRED_ROOM_IDS
    batch.require_final_room_ids([first, second], [first, second])
    for room_ids in ([first], [first, first], [first, 'unregistered_room']):
        with pytest.raises(ValueError, match='exactly the registered room identities'):
            batch.require_final_room_ids(room_ids, [first, second])


def test_scoring_and_report_entry_points_reject_before_opening_outcomes(monkeypatch):
    batch = importlib.import_module('run_split_or_rescan_stage5_development_batch')
    runner = importlib.import_module('run_split_or_rescan_stage5_two_scale')

    def reject_early(_manifest=None):
        raise ValueError('both room choice seals are required')

    monkeypatch.setattr(batch.two_scale_runner, 'verify_choice_seals', reject_early)
    monkeypatch.setattr(batch.trial.replay, 'score', lambda *_: pytest.fail('opened outcomes early'))
    with pytest.raises(ValueError, match='both room choice seals'):
        batch.phase_score(SimpleNamespace(room=ev.REQUIRED_ROOM_IDS[0]))

    monkeypatch.setattr(runner, 'verify_math_unchanged', lambda: None)
    monkeypatch.setattr(runner, 'verify_choice_seals', reject_early)
    monkeypatch.setattr(sys, 'argv', ['run_split_or_rescan_stage5_two_scale.py', 'report',
                                      '--room', ev.REQUIRED_ROOM_IDS[0]])
    with pytest.raises(ValueError, match='both room choice seals'):
        runner.main()


def test_one_room_decision_flag_is_rejected_before_reading_scored_rows():
    batch = importlib.import_module('run_split_or_rescan_stage5_development_batch')
    with pytest.raises(ValueError, match='does not accept --room'):
        batch.phase_decide(SimpleNamespace(room=ev.REQUIRED_ROOM_IDS[0]))


def test_removed_or_altered_endpoint_evidence_is_unverified(tmp_path):
    batch = importlib.import_module('run_split_or_rescan_stage5_development_batch')
    artifact = tmp_path / 'text.csv'
    artifact.write_text('sealed score rows', encoding='utf-8')
    key = 'plane_control|DA|43'
    digest = batch.sha(artifact)
    evidence = {key: {'paths_sha256': {artifact.resolve().as_posix(): digest}}}
    assert batch.verify_endpoint_evidence(evidence, [key])[key]['verified'] is True
    artifact.write_text('altered score rows', encoding='utf-8')
    assert batch.verify_endpoint_evidence(evidence, [key])[key]['verified'] is False
    artifact.unlink()
    assert batch.verify_endpoint_evidence(evidence, [key])[key]['verified'] is False


def test_preflight_timestamp_reader_accepts_the_preserved_v1_verified_utc():
    preflight = importlib.import_module('preflight_split_or_rescan_stage5_development_rooms')
    lock = Path('results/split_or_rescan/stage5_development_first_amendment_20261205') \
        / 'cpu_preflight/amendment_runner_lock.json'
    saved = json.loads(lock.read_text(encoding='utf-8-sig'))
    assert 'registered_utc' not in saved and 'verified_utc' in saved
    assert preflight.registered_utc(lock) == saved['verified_utc']


# --- Released-rows dry run -------------------------------------------------------------------

@pytest.mark.skipif(not (RELEASED_MATRIX / 'per_seed.csv').is_file(),
                    reason='released rank30 matrix rows are not present')
def test_released_rank30_fixed_policies_reproduce():
    with (RELEASED_MATRIX / 'per_seed.csv').open(encoding='utf-8', newline='') as stream:
        released = list(csv.DictReader(stream))
    ordinary = {}
    for item in released:
        ordinary.setdefault(item['case'], {})[int(item['seed'])] = item
    choices = json.loads((RELEASED_MATRIX / 'residual_plane_choices.json').read_text(
        encoding='utf-8-sig'))
    decision = json.loads((RELEASED_MATRIX.parent / 'decision.json').read_text(encoding='utf-8-sig'))
    protocol = json.loads((RELEASED_MATRIX / 'protocol.json').read_text(encoding='utf-8-sig'))
    words = tuple(protocol['roles'])
    native = sum(int(ordinary['AA'][seed][f'{word}_exact']) for seed in SEEDS for word in words)
    assert native == decision['native']
    results = ev.fixed_policy_results(words, ordinary, choices, native)
    for name in ev.FIXED_POLICIES:
        assert name in decision['policies'], name
        expected = decision['policies'][name]
        assert results[name]['case'] == expected['case'], name
        assert results[name]['raw_exact'] == expected['raw_exact'], name
        assert results[name]['guarded_exact'] == expected['guarded_exact'], name
        assert results[name]['all_selected_guards'] == expected['all_selected_guards'], name


@pytest.mark.skipif(not (RELEASED_TWO_SCALE / 'decision.json').is_file(),
                    reason='released rank30 two-scale artifacts are not present')
def test_production_score_adapter_reproduces_released_word_cer_and_paired_records():
    protocol = json.loads((RELEASED_TWO_SCALE / 'protocol.json').read_text(encoding='utf-8-sig'))
    words = tuple(protocol['roles'])
    score_frames = {word: protocol['roles'][word]['score'] for word in words}
    matrix = RELEASED_MATRIX
    totals = {word: 0 for word in words}
    cer_errors = cer_characters = 0
    candidate_rows, control_rows = {}, {}
    for seed in SEEDS:
        branch = RELEASED_TWO_SCALE / f'seed{seed}' / 'DA'
        context = list(csv.DictReader((branch / 'context.csv').open(encoding='utf-8-sig', newline='')))
        text = list(csv.DictReader((branch / 'text.csv').open(encoding='utf-8-sig', newline='')))
        native_rows = csv.DictReader((matrix / f'seed{seed}' / 'AA' / 'context.csv').open(
            encoding='utf-8-sig', newline=''))
        native_context = {row['frame']: float(row['off_target_psnr_db']) for row in native_rows}
        receipt = json.loads((branch / 'receipt.json').read_text(encoding='utf-8-sig'))
        timing = json.loads((branch / 'measured_replay_work.json').read_text(encoding='utf-8-sig'))
        metrics = ev.row_from_scored_artifacts(words, score_frames, text, context, native_context,
                                               receipt, timing)
        for word in words:
            totals[word] += metrics[f'{word}_exact']
        for row in text:
            computed = ev.character_edit_distance(row['target'], row['ocr']) / len(row['target'])
            assert float(row['cer']) == pytest.approx(computed)
        cer_errors += metrics['cer_errors']
        cer_characters += metrics['cer_characters']
        candidate_rows[seed] = {(row['target'], row['frame']): row for row in text}

        control = matrix.parent / 'plane_DA' / f'seed{seed}' / 'DA' / 'text.csv'
        control_rows[seed] = {(row['target'], row['frame']): row for row in
                              csv.DictReader(control.open(encoding='utf-8-sig', newline=''))}

    decision = json.loads((RELEASED_TWO_SCALE / 'decision.json').read_text(encoding='utf-8-sig'))
    assert totals == decision['revised']['raw_by_word'] == {'BEDDING': 4, 'COTTON': 0}
    assert sum(totals.values()) == decision['revised']['raw_exact'] == 4
    assert cer_characters == 3 * sum(2 * len(word) for word in words) == 78
    pairs = list(csv.DictReader((RELEASED_TWO_SCALE / 'paired_reads.csv').open(
        encoding='utf-8-sig', newline='')))
    assert len(pairs) == 12
    for pair in pairs:
        key = pair['word'], pair['frame']
        candidate, control = candidate_rows[int(pair['seed'])][key], control_rows[int(pair['seed'])][key]
        assert pair['revised_ocr'] == candidate['ocr']
        assert int(pair['revised_exact']) == int(candidate['exact'])
        assert pair['original_ocr'] == control['ocr']
        assert int(pair['original_exact']) == int(control['exact'])
        assert float(control['cer']) == pytest.approx(
            ev.character_edit_distance(pair['word'], pair['original_ocr']) / len(pair['word']))
        assert float(candidate['cer']) == pytest.approx(
            ev.character_edit_distance(pair['word'], pair['revised_ocr']) / len(pair['word']))
    assert sum(int(pair['revised_exact']) for pair in pairs) == 4
    assert sum(int(pair['original_exact']) for pair in pairs) == 4
    assert cer_errors == sum(ev.character_edit_distance(pair['word'], pair['revised_ocr'])
                             for pair in pairs)
    assert cer_errors == 30 and cer_characters == 78
    assert decision['original_plane']['raw_exact'] == 4


def test_released_ad_direction_is_unavailable_not_zero():
    assert not (RELEASED_TWO_SCALE / 'seed43' / 'AD').exists()
    result = ev.family_oracle({}, {('two_scale', 'DA'): True, ('two_scale', 'AD'): False})
    assert result['status'] == 'undetermined'
    assert result['missing'] == ["('two_scale', 'AD')"]
    assert result['value'] is None


@pytest.mark.skipif(not (RELEASED_TWO_SCALE / 'decision.json').is_file(),
                    reason='released two-scale decision is not present')
def test_released_two_scale_decision_is_internally_consistent():
    decision = json.loads((RELEASED_TWO_SCALE / 'decision.json').read_text(encoding='utf-8-sig'))
    revised = decision['revised']
    total_reads = sum(seed_row['exact_by_word'][word] for seed_row in revised['seeds']
                      for word in seed_row['exact_by_word'])
    assert revised['raw_exact'] == total_reads
    assert revised['raw_by_word'] == {
        word: sum(seed_row['exact_by_word'][word] for seed_row in revised['seeds'])
        for word in revised['raw_by_word']}
    if revised['all_selected_guards']:
        assert revised['guarded_exact'] == revised['raw_exact']
    else:
        assert revised['guarded_exact'] == decision['native']
    for seed_row in revised['seeds']:
        assert seed_row['eligible'] == (seed_row['context_ok'] and seed_row['split_ok']
                                        and isfinite(seed_row['compute_seconds'])
                                        and 0 <= seed_row['compute_seconds'] <= 180)


def test_readiness_gate_requires_both_registered_determined_rooms_and_a_qualifying_lead():
    ordinary = ordinary_fixture()
    del ordinary['EA']
    broken = evaluate(ordinary=ordinary)
    broken_a, broken_b = dict(broken), dict(broken)
    broken_a['room'], broken_b['room'] = ev.REQUIRED_ROOM_IDS
    gate = ev.readiness_gate({ev.REQUIRED_ROOM_IDS[0]: broken_a,
                              ev.REQUIRED_ROOM_IDS[1]: broken_b})
    assert gate['ready'] is False
    assert gate['all_rooms_determined'] is False

    # A qualifying room: the two-scale package clearly beats the single-scale fixed baseline.
    good = evaluate(two_scale=two_scale_fixture(residual_value=(6, 2), other_value=(1, 1)),
                    plane=plane_fixture((1, 1)))
    assert good['status'] == 'determined'
    assert good['development_gain'] is True
    with pytest.raises(ValueError, match='exactly the registered rooms'):
        ev.readiness_gate({ev.REQUIRED_ROOM_IDS[0]: good})
    good_a, good_b = dict(good), dict(good)
    good_a['room'], good_b['room'] = ev.REQUIRED_ROOM_IDS
    gate = ev.readiness_gate({ev.REQUIRED_ROOM_IDS[0]: good_a,
                              ev.REQUIRED_ROOM_IDS[1]: good_b})
    assert gate['ready'] is True
    assert gate['qualifying_rooms'] == list(ev.REQUIRED_ROOM_IDS)
    assert all(value >= 1 for value in gate['package_leads'].values())
    assert gate['selection_value_leads'][ev.REQUIRED_ROOM_IDS[0]] == good['lead_selection_value']
