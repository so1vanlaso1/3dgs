"""Registered decision calculation for the Split-or-Rescan crossover pilot.

Implements docs/SPLIT_OR_RESCAN_CROSSOVER_PILOT_HANDOFF.md section 3 exactly:

- Unit: binary exact reading per physical view and seed; nine paired
  observations per target (3 held-out views x 3 seeds).
- Eligibility: an arm is eligible for an oracle comparison only with a
  complete eligible three-seed record. Per seed, guards are the frozen
  room-preservation comparison against same-seed Native on the common
  context views (floors -0.10 dB mean, -0.50 dB worst view), the split dose
  (16 redirected parents and matched donors for split arms, 0 otherwise) and
  the charged-time limit (finite, 0 <= charge <= 180 s). A completed arm
  that fails a guard is ineligible. Missing or unverified evidence is
  reported as undetermined; every guard failure is logged.
- Fixed target: the split candidate must exceed BOTH Native and the RGB
  candidate on the target's total exact reads, and its paired gains over
  EACH comparator must span at least two distinct camera views AND two
  seeds. A paired gain is exact under the candidate and inexact under the
  comparator at the same view and seed. The mirror rule applies to the RGB
  candidate against Native and the split candidate on the other target.
  An ineligible comparator does not establish a repeatable head-to-head
  crossover.
- Whole room: sum exact reads on both targets over the same three seeds for
  each eligible placement, using one placement for all seeds. Compare the
  best eligible split placement with the strongest eligible no-split
  comparator (max of Native, RGB A, RGB B). Headroom is max(0, difference).
  If no RGB placement is eligible the result is guard-limited and Native is
  shown explicitly.

The module is pure Python (no training, rendering or scoring dependencies)
and is exercised by dummy cases before any real endpoint exists:
`python scripts/decide_split_or_rescan_crossover_pilot.py --dummy-tests`.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

ARMS = ('native', 'split_a', 'rgb_a', 'split_b', 'rgb_b')
SPLIT_ARMS = ('split_a', 'split_b')
NO_SPLIT_ARMS = ('native', 'rgb_a', 'rgb_b')
TARGETS = ('A', 'B')
SEEDS = (43, 71, 101)
VIEWS_PER_TARGET = 3
CONTEXT_MEAN_FLOOR_DB = -0.10
CONTEXT_WORST_FLOOR_DB = -0.50
CHARGED_TIME_LIMIT_S = 180.0
SPLIT_DOSE = 16
MIN_GAIN_VIEWS = 2
MIN_GAIN_SEEDS = 2

ARM_TARGET = {'split_a': 'A', 'rgb_a': 'A', 'split_b': 'B', 'rgb_b': 'B'}


def _observations(rec, target):
    """(view, seed) -> exact flag for one arm/seed record's target reads."""
    reads = rec.get('reads', {}).get(target, {})
    return {(view, rec['seed']): int(flag) for view, flag in reads.items()}


def seed_status(rec, native_rec):
    """Eligibility of one arm/seed record: 'eligible', 'ineligible', or
    'undetermined'. Guard failures are returned, never swallowed."""
    if not isinstance(rec, dict) or rec.get('evidence', {}).get('present') is not True:
        return 'undetermined', ['evidence-missing']
    if rec['evidence'].get('hash_verified') is not True:
        return 'undetermined', ['evidence-hash-unverified']
    failures = []
    context = rec.get('context_psnr_db')
    native_context = (native_rec or {}).get('context_psnr_db')
    if context is None:
        failures.append('context-missing')
    elif native_context is None:
        failures.append('native-context-missing')
    elif len(context) != len(native_context):
        failures.append('context-view-count-mismatch')
    else:
        deltas = [a - b for a, b in zip(context, native_context)]
        mean_delta = sum(deltas) / len(deltas)
        worst = min(deltas)
        rec['_preservation'] = {'mean_db': mean_delta, 'worst_db': worst}
        if mean_delta < CONTEXT_MEAN_FLOOR_DB:
            failures.append(f'preservation-mean {mean_delta:.3f} < {CONTEXT_MEAN_FLOOR_DB}')
        if worst < CONTEXT_WORST_FLOOR_DB:
            failures.append(f'preservation-worst {worst:.3f} < {CONTEXT_WORST_FLOOR_DB}')
    charge = rec.get('charged_seconds')
    if charge is None or not isinstance(charge, (int, float)) or charge != charge:
        failures.append('charged-time-missing')
    elif not 0.0 <= charge <= CHARGED_TIME_LIMIT_S:
        failures.append(f'charged-time {charge} outside [0, {CHARGED_TIME_LIMIT_S}]')
    dose = rec.get('split_dose', {})
    required = SPLIT_DOSE if rec['arm'] in SPLIT_ARMS else 0
    realized = int(dose.get('realized_parents', -1)), int(dose.get('realized_donors', -1))
    if required and (rec['arm'] in SPLIT_ARMS):
        if realized != (required, required):
            failures.append(f'split-dose {realized} != ({required}, {required})')
    elif required == 0 and realized != (0, 0):
        failures.append(f'unexpected split dose {realized} on non-split arm')
    for target in TARGETS:
        reads = rec.get('reads', {}).get(target, {})
        if len(reads) != VIEWS_PER_TARGET:
            failures.append(f'{target}-read-count {len(reads)} != {VIEWS_PER_TARGET}')
    if failures:
        return 'ineligible', failures
    return 'eligible', []


def arm_status(records, native_records):
    """Aggregate the three seed records of one arm.

    Returns (status, ledger) with status in
    {'eligible', 'ineligible', 'undetermined'}; the ledger keeps every
    per-seed failure and the missing-seed list.
    """
    ledger, statuses, missing = [], {}, []
    for seed in SEEDS:
        rec = records.get(seed)
        if rec is None:
            missing.append(seed)
            statuses[seed] = 'undetermined'
            ledger.append({'seed': seed, 'status': 'undetermined',
                           'failures': ['record-missing']})
            continue
        rec = dict(rec)
        rec['arm'] = rec.get('arm')
        status, failures = seed_status(rec, native_records.get(seed))
        statuses[seed] = status
        entry = {'seed': seed, 'status': status, 'failures': failures}
        if '_preservation' in rec:
            entry['preservation'] = rec['_preservation']
        ledger.append(entry)
    if missing:
        return 'undetermined', ledger
    values = list(statuses.values())
    if all(s == 'eligible' for s in values):
        return 'eligible', ledger
    if any(s == 'ineligible' for s in values):
        return 'ineligible', ledger
    return 'undetermined', ledger


def _totals(reads_by_arm_seed_target, arm, target, statuses):
    total = 0
    for seed in SEEDS:
        if statuses.get(seed) != 'eligible':
            return None
        total += sum(reads_by_arm_seed_target[(arm, seed, target)].values())
    return total


def fixed_target(candidate, comparator, data):
    """Handoff section 3 'Fixed target' for one designated target.

    data[arm][seed] = record; reads keyed by view id. Returns a decision
    dict with totals, paired gains/losses, span checks and a status in
    {'established', 'not-established', 'comparator-ineligible',
    'candidate-ineligible', 'undetermined'}.
    """
    target = ARM_TARGET[candidate]
    records = {seed: data.get(candidate, {}).get(seed) for seed in SEEDS}
    native = {seed: data.get('native', {}).get(seed) for seed in SEEDS}
    comp_records = {seed: data.get(comparator, {}).get(seed) for seed in SEEDS}
    cand_status, cand_ledger = arm_status(records, native)
    comp_status, comp_ledger = arm_status(comp_records, native)
    decision = {
        'target': target, 'candidate': candidate, 'comparator': comparator,
        'candidate_status': cand_status, 'comparator_status': comp_status,
        'candidate_ledger': cand_ledger, 'comparator_ledger': comp_ledger,
    }
    if cand_status == 'undetermined' or comp_status == 'undetermined':
        decision['status'] = 'undetermined'
        decision['reason'] = 'missing or unverified evidence on candidate or comparator'
        return decision
    if comp_status == 'ineligible':
        decision['status'] = 'comparator-ineligible'
        decision['reason'] = ('an ineligible comparator does not establish a repeatable '
                              'head-to-head crossover')
        return decision
    if cand_status == 'ineligible':
        decision['status'] = 'candidate-ineligible'
        decision['reason'] = 'completed arm failed a guard'
        return decision
    cand_totals = _totals_reads(data, candidate, target, cand_status)
    comp_totals = _totals_reads(data, comparator, target, comp_status)
    decision['candidate_total_exact'] = cand_totals
    decision['comparator_total_exact'] = comp_totals
    decision['exceeds_comparator_total'] = bool(cand_totals > comp_totals)
    gains, losses = [], []
    comp_obs = {(view, seed): flag
                for seed in SEEDS
                for (view, seed), flag in _observations(data[comparator][seed], target).items()}
    for seed in SEEDS:
        for (view, _seed), flag in _observations(data[candidate][seed], target).items():
            if flag == 1 and comp_obs[(view, seed)] == 0:
                gains.append({'view': view, 'seed': seed})
            elif flag == 0 and comp_obs[(view, seed)] == 1:
                losses.append({'view': view, 'seed': seed})
    gain_views = sorted({g['view'] for g in gains})
    gain_seeds = sorted({g['seed'] for g in gains})
    decision['paired_gains'] = gains
    decision['paired_losses'] = losses
    decision['gain_views'] = gain_views
    decision['gain_seeds'] = gain_seeds
    decision['gain_span_ok'] = (len(gain_views) >= MIN_GAIN_VIEWS
                                and len(gain_seeds) >= MIN_GAIN_SEEDS)
    established = (decision['exceeds_comparator_total'] and decision['gain_span_ok'])
    decision['status'] = 'established' if established else 'not-established'
    if not established:
        decision['reason'] = []
        if not decision['exceeds_comparator_total']:
            decision['reason'].append('candidate total does not exceed comparator total')
        if not decision['gain_span_ok']:
            decision['reason'].append(
                f'paired gains span {len(gain_views)} view(s) and {len(gain_seeds)} seed(s); '
                f'{MIN_GAIN_VIEWS} views and {MIN_GAIN_SEEDS} seeds required')
    return decision


def _totals_reads(data, arm, target, status):
    total = 0
    for seed in SEEDS:
        total += sum(int(v) for v in data[arm][seed]['reads'][target].values())
    return total


def whole_room(data):
    """Handoff section 3 'Whole room': best eligible split placement versus
    the strongest eligible no-split comparator, one placement for all seeds.
    """
    statuses, ledgers = {}, {}
    for arm in ARMS:
        records = {seed: data.get(arm, {}).get(seed) for seed in SEEDS}
        native = {seed: data.get('native', {}).get(seed) for seed in SEEDS}
        statuses[arm], ledgers[arm] = arm_status(records, native)
    totals = {}
    for arm in ARMS:
        if statuses[arm] != 'eligible':
            continue
        totals[arm] = sum(_totals_reads(data, arm, t, statuses[arm]) for t in TARGETS)
    split_eligible = [a for a in SPLIT_ARMS if a in totals]
    no_split_eligible = [a for a in NO_SPLIT_ARMS if a in totals]
    result = {
        'arm_statuses': statuses,
        'arm_ledgers': ledgers,
        'eligible_totals': totals,
        'split_placements_eligible': split_eligible,
        'no_split_placements_eligible': no_split_eligible,
    }
    rgb_eligible = [a for a in ('rgb_a', 'rgb_b') if a in totals]
    if not rgb_eligible:
        result['guard_limited'] = True
        result['native_shown'] = totals.get('native')
        result['note'] = ('no RGB placement is eligible; the result is guard-limited and '
                          'Native is shown explicitly')
    else:
        result['guard_limited'] = False
    if not split_eligible or not no_split_eligible:
        result['headroom_db'] = None
        result['headroom'] = 'undetermined'
        result['best_split'] = None
        result['strongest_no_split'] = None
        return result
    best_split = max(split_eligible, key=lambda a: totals[a])
    strongest = max(no_split_eligible, key=lambda a: totals[a])
    result['best_split'] = {'arm': best_split, 'total_exact': totals[best_split]}
    result['strongest_no_split'] = {'arm': strongest, 'total_exact': totals[strongest]}
    result['headroom'] = max(0, totals[best_split] - totals[strongest])
    result['headroom_note'] = ('zero headroom with complete eligible arms gives no reason '
                               'to train a selector for this objective on this recipe')
    return result


def interpret(fixed_a, fixed_b, room):
    """Handoff section 3 'Interpretation' labels."""
    labels = []
    a_ok = fixed_a['status'] == 'established'
    b_ok = fixed_b['status'] == 'established'
    if a_ok and b_ok:
        labels.append('repeatable crossover: supports further study of choosing an action '
                      'for a designated target')
    if isinstance(room.get('headroom'), int) and room['headroom'] > 0:
        labels.append('positive whole-room headroom: supports further study of choosing '
                      'both action and placement')
    if room.get('guard_limited'):
        labels.append('guard-limited result: identifies a feasibility contrast')
    if (room.get('headroom') == 0 and not room.get('guard_limited')
            and all(s == 'eligible' for s in room['arm_statuses'].values())):
        labels.append(room.get('headroom_note', ''))
    labels.append('this one-room pilot cannot establish transfer or validate a learned selector')
    return [x for x in labels if x]


def decide(data):
    fixed_a = fixed_target('split_a', 'native', data)
    fixed_a_rgb = fixed_target('split_a', 'rgb_a', data)
    fixed_b = fixed_target('rgb_b', 'native', data)
    fixed_b_split = fixed_target('rgb_b', 'split_b', data)
    room = whole_room(data)
    receipt = {
        'fixed_target_A': {'vs_native': fixed_a, 'vs_rgb_a': fixed_a_rgb},
        'fixed_target_B': {'vs_native': fixed_b, 'vs_split_b': fixed_b_split},
        'whole_room': room,
    }
    crossover = (fixed_a['status'] == 'established' and fixed_a_rgb['status'] == 'established'
                 and fixed_b['status'] == 'established'
                 and fixed_b_split['status'] == 'established')
    receipt['crossover'] = {
        'established': crossover,
        'fixed_target_A_established': fixed_a['status'] == 'established'
        and fixed_a_rgb['status'] == 'established',
        'fixed_target_B_established': fixed_b['status'] == 'established'
        and fixed_b_split['status'] == 'established',
    }
    receipt['interpretation'] = interpret(
        {'status': 'established' if receipt['crossover']['fixed_target_A_established']
         else fixed_a['status']},
        {'status': 'established' if receipt['crossover']['fixed_target_B_established']
         else fixed_b['status']},
        room)
    return receipt


# --------------------------------------------------------------------------
# Dummy cases (handoff section 4, item 4): crossover, tie, off-target loss,
# timed or preservation failure, missing evidence. Synthetic only; no real
# endpoint data.
# --------------------------------------------------------------------------

def _rec(arm, seed, reads_a, reads_b, *, mean_db=0.0, worst_db=0.0, charge=10.0,
         dose=None, present=True, hash_verified=True, context_n=25):
    dose = dose if dose is not None else (SPLIT_DOSE if arm in SPLIT_ARMS else 0)
    return {
        'arm': arm, 'seed': seed,
        'evidence': {'present': present, 'hash_verified': hash_verified},
        'context_psnr_db': [30.0 + i * 0.01 for i in range(context_n)],
        'context_offset_db': mean_db, 'context_worst_offset_db': worst_db,
        'charged_seconds': charge,
        'split_dose': {'realized_parents': dose, 'realized_donors': dose},
        'reads': {'A': reads_a, 'B': reads_b},
    }


def _apply_offsets(rec):
    """Context PSNR lists are Native-equal by default; dummy cases apply the
    requested preservation offsets by shifting the arm's list."""
    if rec is None:
        return rec
    rec = dict(rec)
    shift = rec.pop('context_offset_db', 0.0)
    worst = rec.pop('context_worst_offset_db', 0.0)
    rec['context_psnr_db'] = [v + shift for v in rec['context_psnr_db']]
    if worst < shift:
        rec['context_psnr_db'][0] += worst - shift
    return rec


def _dataset(spec):
    data = {}
    for arm, seeds in spec.items():
        data[arm] = {}
        for seed, rec in seeds.items():
            data[arm][seed] = _apply_offsets(rec)
    return data


def dummy_cases():
    cases = {}

    # 1. Crossover: split wins A against both comparators, RGB wins B against
    #    both comparators, whole-room headroom positive. split_a reads 3/seed
    #    on A (9 total); rgb_b reads 2/seed on B (6 total); headroom 3.
    spec = {
        'native': {s: _rec('native', s, {'v1': 0, 'v2': 0, 'v3': 0},
                           {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'split_a': {s: _rec('split_a', s, {'v1': 1, 'v2': 1, 'v3': 1},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'rgb_a': {s: _rec('rgb_a', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'split_b': {s: _rec('split_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'rgb_b': {s: _rec('rgb_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 1, 'v2': 1, 'v3': 0}) for s in SEEDS},
    }
    r = decide(_dataset(spec))
    cases['crossover'] = {
        'receipt': r,
        'expect': {'crossover': True, 'headroom': 3, 'best_split': 'split_a'},
        'check': (r['crossover']['established'] is True
                  and r['whole_room']['headroom'] == 3
                  and r['whole_room']['best_split']['arm'] == 'split_a'
                  and r['whole_room']['strongest_no_split']['arm'] == 'rgb_b'),
    }

    # 2. Tie: every arm reads the same; headroom zero, no crossover.
    spec = {
        arm: {s: _rec(arm, s, {'v1': 1, 'v2': 0, 'v3': 0}, {'v1': 0, 'v2': 1, 'v3': 0})
              for s in SEEDS}
        for arm in ARMS
    }
    r = decide(_dataset(spec))
    cases['tie'] = {
        'receipt': r,
        'expect': {'crossover': False, 'headroom': 0},
        'check': (r['crossover']['established'] is False
                  and r['whole_room']['headroom'] == 0
                  and any('no reason' in str(x) for x in r['interpretation'])),
    }

    # 3. Off-target loss: split wins A but destroys B; whole-room total falls
    #    behind the RGB placement even though the fixed target may hold.
    spec = {
        'native': {s: _rec('native', s, {'v1': 0, 'v2': 0, 'v3': 0},
                           {'v1': 1, 'v2': 1, 'v3': 1}) for s in SEEDS},
        'split_a': {s: _rec('split_a', s, {'v1': 1, 'v2': 1, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'rgb_a': {s: _rec('rgb_a', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 1, 'v2': 1, 'v3': 1}) for s in SEEDS},
        'split_b': {s: _rec('split_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                            {'v1': 1, 'v2': 1, 'v3': 1}) for s in SEEDS},
        'rgb_b': {s: _rec('rgb_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 1, 'v2': 1, 'v3': 1}) for s in SEEDS},
    }
    r = decide(_dataset(spec))
    cases['off_target_loss'] = {
        'receipt': r,
        'expect': {'crossover': False, 'headroom': 0, 'split_a_wins_A': True},
        'check': (r['fixed_target_A']['vs_native']['status'] == 'established'
                  and r['crossover']['established'] is False
                  and r['whole_room']['headroom'] == 0
                  and r['whole_room']['strongest_no_split']['arm'] == 'native'
                  and len(r['fixed_target_A']['vs_native']['paired_losses']) == 0),
    }

    # 4a. Timed failure: split_a seed 101 exceeds 180 s -> arm ineligible,
    #     fixed-target A not established (candidate-ineligible).
    spec = {
        'native': {s: _rec('native', s, {'v1': 0, 'v2': 0, 'v3': 0},
                           {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'split_a': {s: _rec('split_a', s, {'v1': 1, 'v2': 1, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0},
                            charge=(181.0 if s == 101 else 10.0)) for s in SEEDS},
        'rgb_a': {s: _rec('rgb_a', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'split_b': {s: _rec('split_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'rgb_b': {s: _rec('rgb_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 1, 'v2': 0, 'v3': 1}) for s in SEEDS},
    }
    r = decide(_dataset(spec))
    cases['timed_failure'] = {
        'receipt': r,
        'expect': {'fixed_target_A': 'candidate-ineligible', 'crossover': False},
        'check': (r['fixed_target_A']['vs_native']['status'] == 'candidate-ineligible'
                  and r['crossover']['established'] is False
                  and any('charged-time' in f
                          for e in r['fixed_target_A']['vs_native']['candidate_ledger']
                          for f in e['failures'])),
    }

    # 4b. Preservation failure: rgb_a breaches the mean floor on one seed and
    #     rgb_b the worst-view floor on another -> no eligible RGB placement,
    #     guard-limited whole room, Native shown explicitly, crossover not
    #     established through either RGB comparator.
    spec = {
        'native': {s: _rec('native', s, {'v1': 0, 'v2': 0, 'v3': 0},
                           {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'split_a': {s: _rec('split_a', s, {'v1': 1, 'v2': 1, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'rgb_a': {s: _rec('rgb_a', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 0, 'v2': 0, 'v3': 0},
                          mean_db=(-0.20 if s == 43 else 0.0)) for s in SEEDS},
        'split_b': {s: _rec('split_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'rgb_b': {s: _rec('rgb_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 1, 'v2': 0, 'v3': 1},
                          worst_db=(-0.60 if s == 71 else 0.0)) for s in SEEDS},
    }
    r = decide(_dataset(spec))
    cases['preservation_failure'] = {
        'receipt': r,
        'expect': {'guard_limited': True, 'crossover': False, 'headroom': 6},
        'check': (r['whole_room']['guard_limited'] is True
                  and r['whole_room']['native_shown'] == 0
                  and r['whole_room']['headroom'] == 6
                  and r['fixed_target_A']['vs_rgb_a']['status'] == 'comparator-ineligible'
                  and r['fixed_target_B']['vs_native']['status'] == 'candidate-ineligible'
                  and r['crossover']['established'] is False
                  and any('preservation-mean' in f
                          for e in r['whole_room']['arm_ledgers']['rgb_a']
                          for f in e['failures'])
                  and any('preservation-worst' in f
                          for e in r['whole_room']['arm_ledgers']['rgb_b']
                          for f in e['failures'])),
    }

    # 5. Missing evidence: split_b seed 71 record absent -> comparisons
    #    involving split_b are undetermined and split_b does not participate
    #    in the eligible-placement maxima; the headroom over eligible arms is
    #    still reported (split_a 6 vs rgb_b 6 here), never silently reduced.
    spec = {
        'native': {s: _rec('native', s, {'v1': 0, 'v2': 0, 'v3': 0},
                           {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'split_a': {s: _rec('split_a', s, {'v1': 1, 'v2': 1, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'rgb_a': {s: _rec('rgb_a', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'split_b': {s: _rec('split_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS if s != 71},
        'rgb_b': {s: _rec('rgb_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 1, 'v2': 0, 'v3': 1}) for s in SEEDS},
    }
    r = decide(_dataset(spec))
    cases['missing_evidence'] = {
        'receipt': r,
        'expect': {'fixed_target_B_vs_split': 'undetermined', 'headroom': 0,
                   'split_b_status': 'undetermined'},
        'check': (r['fixed_target_B']['vs_split_b']['status'] == 'undetermined'
                  and r['whole_room']['headroom'] == 0
                  and r['whole_room']['arm_statuses']['split_b'] == 'undetermined'
                  and 'split_b' not in r['whole_room']['split_placements_eligible']
                  and r['crossover']['established'] is False),
    }

    # 6. Span failure: split beats the comparator total by one read but the
    #    paired gains sit in a single view -> fixed target not established.
    spec = {
        'native': {s: _rec('native', s, {'v1': 0, 'v2': 0, 'v3': 0},
                           {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'split_a': {s: _rec('split_a', s, {'v1': 1, 'v2': 0, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'rgb_a': {s: _rec('rgb_a', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'split_b': {s: _rec('split_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                            {'v1': 0, 'v2': 0, 'v3': 0}) for s in SEEDS},
        'rgb_b': {s: _rec('rgb_b', s, {'v1': 0, 'v2': 0, 'v3': 0},
                          {'v1': 1, 'v2': 0, 'v3': 1}) for s in SEEDS},
    }
    r = decide(_dataset(spec))
    ft = r['fixed_target_A']['vs_native']
    cases['span_failure'] = {
        'receipt': r,
        'expect': {'fixed_target_A': 'not-established'},
        'check': (ft['status'] == 'not-established'
                  and ft['candidate_total_exact'] > ft['comparator_total_exact']
                  and ft['gain_span_ok'] is False
                  and len(ft['gain_views']) == 1),
    }
    return cases


def run_dummy_tests(output_path=None):
    cases = dummy_cases()
    results = {}
    all_pass = True
    for name, case in cases.items():
        passed = bool(case['check'])
        all_pass &= passed
        results[name] = {
            'passed': passed,
            'expect': case['expect'],
            'receipt': case['receipt'],
        }
    report = {
        'purpose': ('score-blind verification of the registered decision arithmetic with '
                    'small synthetic cases; no real endpoint data'),
        'cases': results,
        'all_passed': all_pass,
        'n_cases': len(results),
    }
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dummy-tests', action='store_true',
                        help='run the synthetic decision-arithmetic cases')
    parser.add_argument('--data', type=Path,
                        help='real endpoint record JSON (arm -> seed -> record)')
    parser.add_argument('--output', type=Path,
                        help='write the decision receipt or dummy-test report here')
    args = parser.parse_args()
    if args.dummy_tests:
        report = run_dummy_tests(args.output)
        print(f"{report['n_cases']} dummy cases, all_passed={report['all_passed']}")
        for name, res in report['cases'].items():
            print(f"  {name}: {'PASS' if res['passed'] else 'FAIL'}")
        raise SystemExit(0 if report['all_passed'] else 1)
    if args.data is None:
        parser.error('provide --dummy-tests or --data')
    data = json.loads(args.data.read_text(encoding='utf-8'))
    receipt = decide(data)
    text = json.dumps(receipt, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
