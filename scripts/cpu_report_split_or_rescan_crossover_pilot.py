"""Score-blind CPU report for the Split-or-Rescan crossover pilot package.

Checks artifact completeness, registration integrity, screening-ledger order,
pose-rule freezing, guard and decision-rule registration, decision-arithmetic
dummy verification, role disjointness and fit-only provenance when a room is
qualified, and the absence of any reconstruction score artifact in the
package. CPU-only; opens no score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

PILOT = Path('results/split_or_rescan/crossover_pilot_20261206')
SCORE_ARTIFACT_NAMES = {'model.pt', 'text.csv', 'context.csv', 'per_seed.csv',
                        'updates.csv', 'scored_rows.json', 'score_release.json',
                        'warm.pt', 'warm.json'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PILOT / 'cpu_report' /
                        'cpu_report_results.json')
    args = parser.parse_args()

    checks = []

    def check(name, ok, detail):
        checks.append({'check': name, 'passed': bool(ok), 'detail': detail})

    registration = load(PILOT / 'registration.json')
    check('registration_queue_length', len(registration['queue']) == 12,
          f"{len(registration['queue'])} candidates")
    check('registration_exclusions_present',
          registration['exclusions']['total_excluded_scenes'] > 0,
          f"{registration['exclusions']['total_excluded_scenes']} excluded scenes")
    registration_path = PILOT / 'registration.json'
    receipts = sorted((PILOT / 'screening').glob('rank*/rank*_inventory.json'))
    sealed_first = (bool(receipts) and
                    registration_path.stat().st_mtime <
                    min(p.stat().st_mtime for p in receipts))
    check('registration_sealed_before_screening', sealed_first,
          f'registration mtime {registration_path.stat().st_mtime} vs first '
          f'inventory {min((p.stat().st_mtime for p in receipts), default=None)}')

    ledger = load(PILOT / 'screening' / 'ledger.json')
    queue_ranks = [row['rank'] for row in registration['queue']]
    dispositions = [c['rank'] for c in ledger['candidates']]
    check('ledger_order_matches_queue', dispositions == sorted(dispositions)
          and all(r in queue_ranks for r in dispositions),
          f'dispositioned ranks {dispositions}')
    check('ledger_no_retries', all(not c.get('retried') for c in ledger['candidates']),
          'every disposition is final')
    check('ledger_first_unmet_criterion',
          all(c.get('first_unmet_criterion') for c in ledger['candidates']),
          'every rejection records its first unmet criterion')
    check('ledger_video_hashes', all(c.get('video_sha256') for c in ledger['candidates']),
          'every screened candidate records its video sha256')

    rule = load(PILOT / 'pose_separation_rule.json')
    check('pose_rule_frozen', bool(rule.get('frozen_utc')) and
          bool(rule.get('status', '').startswith('frozen')),
          rule.get('frozen_utc', ''))

    decision_rules = load(PILOT / 'decision_math' / 'decision_rules.json')
    check('decision_rules_registered', decision_rules['unit_and_eligibility']
          ['paired_observations_per_target'] == 9, 'nine paired observations per target')
    check('guards_frozen', decision_rules['guards_per_seed']['room_preservation']
          ['mean_psnr_floor_db'] == -0.10
          and decision_rules['guards_per_seed']['room_preservation']
          ['worst_view_psnr_floor_db'] == -0.50
          and decision_rules['guards_per_seed']['charged_time']['limit_seconds'] == 180.0,
          'preservation floors and 180 s limit registered')

    dummy = load(PILOT / 'decision_math' / 'dummy_case_results.json')
    required = {'crossover', 'tie', 'off_target_loss', 'timed_failure',
                'preservation_failure', 'missing_evidence'}
    check('dummy_cases_complete', required <= set(dummy['cases']),
          f"{sorted(dummy['cases'])}")
    check('dummy_cases_pass', dummy['all_passed'] is True,
          f"{dummy['n_cases']} cases")

    room_dir = PILOT / 'room'
    if room_dir.is_dir() and any(room_dir.iterdir()):
        room_manifest = load(room_dir / 'role_manifest.json')
        fit = set(room_manifest['fit_views'])
        score = set(room_manifest['score_views'])
        targeted = set(room_manifest['targeted_views'])
        context = set(room_manifest['context_views'])
        check('role_disjointness_fit_vs_score', not (fit & score),
              'fit and score views disjoint')
        check('role_disjointness_fit_vs_targeted', not (fit & targeted),
              'fit and targeted views disjoint')
        check('role_disjointness_score_vs_targeted', not (score & targeted),
              'score and targeted views disjoint')
        check('role_disjointness_context', not ((fit | score | targeted) & context),
              'context views disjoint from fit/roles')
        check('role_hashes_present',
              all(row.get('sha256') for group in ('fit_views', 'score_views',
                                                  'targeted_views', 'context_views')
                  for row in room_manifest[group]),
              'every role row carries a content hash')
        manifest = load(PILOT / 'endpoint_manifest.json')
        check('endpoint_count', manifest['endpoint_count'] == 15,
              f"{manifest['endpoint_count']} endpoints")
        arms = {e['arm'] for e in manifest['endpoints']}
        seeds = {e['seed'] for e in manifest['endpoints']}
        check('endpoint_arms_seeds', arms == {'native', 'split_a', 'rgb_a', 'split_b',
                                              'rgb_b'} and seeds == {43, 71, 101},
              f'arms {sorted(arms)} seeds {sorted(seeds)}')
    else:
        for name in ('role_disjointness_fit_vs_score', 'role_disjointness_fit_vs_targeted',
                     'role_disjointness_score_vs_targeted', 'role_disjointness_context',
                     'role_hashes_present', 'endpoint_count', 'endpoint_arms_seeds'):
            checks.append({'check': name, 'passed': None,
                           'detail': 'not applicable: no room qualified in this phase'})

    stray = []
    for path in PILOT.rglob('*'):
        if path.is_file() and path.name in SCORE_ARTIFACT_NAMES:
            stray.append(path.as_posix())
    check('no_reconstruction_score_artifacts', not stray, f'stray: {stray}')

    inventory = []
    for path in sorted(PILOT.rglob('*')):
        if path.is_file():
            inventory.append({'path': path.relative_to(PILOT).as_posix(),
                              'sha256': sha(path)})
    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'cpu_only': True,
        'reconstruction_scores_opened': False,
        'checks': checks,
        'n_checks': len(checks),
        'n_passed': sum(1 for c in checks if c['passed'] is True),
        'n_failed': sum(1 for c in checks if c['passed'] is False),
        'n_not_applicable': sum(1 for c in checks if c['passed'] is None),
        'artifact_inventory': inventory,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('n_checks', 'n_passed', 'n_failed',
                                             'n_not_applicable')}, indent=2))
    for c in checks:
        flag = {True: 'PASS', False: 'FAIL', None: 'N/A'}[c['passed']]
        print(f"  {flag} {c['check']}: {c['detail']}")
    print(args.output, sha(args.output))


if __name__ == '__main__':
    main()
