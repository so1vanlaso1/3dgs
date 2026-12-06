# Stage 5 Protocol Correction — 2026-12-06

This version 2 correction addresses the score adapter, prospective order, matched evidence and time accounting in the development-first diagnostic. The 2026-12-05 amendment, endpoint manifest, room seals, original preflight report and original runner lock remain unchanged. Corrected reports and any future batch decision are written under `results/split_or_rescan/stage5_development_first_correction_20261206/`.

No training or reconstruction scoring was run for the two newly locked development rooms. The released rank30 audit below is CPU-only evidence for the production adapter. The two-room GPU batch remains on hold pending its separate review and authorization.

## Preserved version 1 freeze

The original amendment registration still binds the same two development rooms and unchanged numerical thresholds. The saved version 1 artifacts have these SHA-256 digests:

| Version 1 artifact | SHA-256 |
| --- | --- |
| `amendment_registration.json` | `2ed75b9e7717d3655bd30f3c69cc4c6e57bece0bb23bf124b144fa5d70cef5e0` |
| `endpoint_manifest.json` | `29f0881fb91fc5c9f49e2ef123f3d38a864626330a8332b29aee5116de62d6c2` |
| `cpu_preflight/preflight_results.json` | `0b83a468c46e3bad6eb5119fae1af39627ddfd466556311b8b918681f1e021fb` |
| `cpu_preflight/amendment_runner_lock.json` | `2d5c600a3de3c8d7650db245c636a99029f0a40463be2002760b5ea9c10e4049` |
| `scoring_regression/regression_results.json` | `cbcc1864daef251bb4a6c8efccc1b958265120bf19140c16c44d6eb8fb7bed47` |

The version 1 runner lock records the generalized two-scale runner as `3634ebee96148d511de4baeeae69db5db9617da83d331c216b8467de324cb375` and the original preflight script as `73e82e9ad391c68723c1be121135b3c2c1613a8f0474cda73b120425588ca758`. The archived regression receipt records the original evaluator as `dbc3a15cf53c4fcd9cea35a038221e1eaa3d83290b0c233262afe0148cf40538`. Version 1 did not record a digest for the batch orchestrator. Version 2's runner lock binds the corrected evaluator, orchestrator, two-scale runner, preflight, released-score audit, this correction document and the executable run plan.

## 1. Sealed score assignments and production aggregation

`row_from_scored_artifacts` now receives `score_frames_by_word`, with the sealed target word as the key. It requires exactly two distinct frames per word, exactly four unique `(word, frame)` rows per seed, exact flags that agree with OCR, and no swapped, missing or duplicate pair. Each word therefore contributes 0–2 exact reads per seed and the endpoint contributes 0–4; the three-seed policy total is 0–12. It also computes edit-distance CER per read, per word and per endpoint.

The CPU audit at [released_rank30_score_aggregation.json](../results/split_or_rescan/stage5_development_first_correction_20261206/released_rank30_score_aggregation.json) exercises that same production adapter on the released rank30 files. It reproduces BEDDING 4/6 and COTTON 0/6, 4/12 exact reads total, and 30 character errors over 78 reference characters (CER 0.384615). All 12 paired OCR/exact rows match their candidate and control `text.csv` rows. The released matrix contains DA only; AD is recorded as unavailable and the two-scale family comparison is `undetermined`, never zero.

Negative regression cases swap a target, remove a row and duplicate a pair. Each is rejected as `Invalid score rows`. The released-file audit and test run use CPU paths and do not train or render an endpoint.

## 2. Prospective order and the two-room denominator

Both `score` and the standalone two-scale `report` entry point verify the two choice packets against their sealed source hashes before opening score outcomes. The executable plan seals rank04 and rank06 choices first, then runs `verify-choices`, before any matrix, plane or two-scale replay. `verify-choices` checks all three seeds and both fixture allocations in each room. It writes the observed allocation and records an explicit infeasible-dose outcome if a seed cannot realize all 16 parent/donor pairs; replay phases then stop.

The readiness gate and final `decide` path require exactly `rank04_play_running` and `rank06_seek_undefeated`, with no duplicate or unknown identity. `decide --room` is rejected before reading scored rows. The final decision file is in the version 2 correction tree and is created only when both rooms' endpoint evidence is present and hash-verified. If evidence is absent or changed, affected rows are removed from the comparison, the affected oracle is undetermined, and a diagnostic is written under `diagnostics/`; the final decision path remains unwritten.

Regression checks reject an early batch score, an early standalone report, a one-room decision, a one-room readiness result, duplicate/unknown room IDs, and removed or altered endpoint evidence.

## 3. Preflight and matched evidence

The timestamp reader accepts either `registered_utc` or the preserved lock's `verified_utc`. The version 2 preflight writes to `results/split_or_rescan/stage5_development_first_correction_20261206/cpu_preflight/`, leaving the version 1 report and lock untouched. Run the same preflight command twice against the sealed room tree. The existing lock reader is also tested directly against the preserved version 1 lock.

Before scoring, the batch verifies each branch's seed, case, target, photo frames, warm-state digest, branch-local schedule digest, allocation, split dose, installation, model and updates receipt, and synchronized timing receipt. After scoring, it records hashes for the actual text/context files, release records and width-selection receipts. The final comparison checks both DA and AD matched controls for seeds 43, 71 and 101 (six direction/seed pairs). Mandatory receipt fields must exist on both sides; missing fields no longer compare equal. Each branch's own schedule file is checked against its receipt, even though the schedules share the same frozen content.

Each room's aggregation receipt binds `scored_rows.json`. Its 39 endpoint-evidence records cover 27 ordinary endpoints, six direction-matched single-scale controls and six two-scale endpoints. A missing or corrupted file invalidates only the affected endpoint evidence and forces the relevant comparison to `undetermined`.

## 4. Comparable 180-second accounting

All branches now use the same synchronized external replay boundary: immediately before the branch call through the endpoint receipt, with CUDA synchronization before and after. Ordinary `per_seed.csv` replay time remains as a cross-check, while the charged row uses `measured_replay_work.json`, just as the plane and two-scale branches do. The 180-second threshold is unchanged.

Per-seed restore, feature and allocation work is charged to the seed that performed it. A room-level decision or width-selection measurement that is shared across the three required seeds is counted once in total and divided equally across the three per-seed eligibility checks. A standalone single-seed deployment cost would use the full shared amount; this correction makes no single-seed deployment claim.

The fixed two-scale comparator follows the ordinary Combined choice, so its charge now includes per-seed Combined width-feature work, one-third of the Combined decision time, the two-scale direction-width lookup, allocation and replay. A CPU boundary regression uses a 175-second replay, 1-second allocation, 1-second per-seed width-feature pass, a 9-second Combined decision and a 3-second direction-width lookup. Ordinary Combined charges 180 seconds; fixed two-scale charges 181 seconds and is ineligible. This crosses the frozen threshold because the consumed Combined selection work is no longer omitted.

Worked charges with those example values:

| Policy | Per-seed charge |
| --- | --- |
| Ordinary Native (`AA`) | `175 replay = 175 s` |
| Ordinary Combined (`DA`) | `175 replay + 1 allocation + 1 width feature + 9/3 decision = 180 s` |
| Plane candidate, single-scale | `175 replay + 1 restore + 2 feature + 1 allocation + 9/3 decision = 182 s` |
| Plane candidate, two-scale | `182 + 3/3 direction-width selection = 183 s` |
| Fixed two-scale on Combined fixture | `175 replay + 1 allocation + 1 Combined width feature + 9/3 Combined decision + 3/3 direction-width selection = 181 s` |

The regression suite checks the crossing at 180 seconds and the fixed two-scale charge components.

## Verification commands

Use the repository virtual environment because the system pytest configuration requests an unavailable `pytest_check` plugin:

```powershell
.\.venv\Scripts\python.exe -m pytest -o addopts='' --confcutdir=tests -q tests/test_stage5_endpoint_matrix_regression.py
.\.venv\Scripts\python.exe scripts/audit_split_or_rescan_stage5_correction_released_rank30.py
.\.venv\Scripts\python.exe scripts/preflight_split_or_rescan_stage5_development_rooms.py --output-dir results/split_or_rescan/stage5_development_first_correction_20261206/cpu_preflight
.\.venv\Scripts\python.exe scripts/preflight_split_or_rescan_stage5_development_rooms.py --output-dir results/split_or_rescan/stage5_development_first_correction_20261206/cpu_preflight
.\.venv\Scripts\python.exe scripts/run_split_or_rescan_stage5_development_batch.py verify
```

The executable future run order is [GPU_EXECUTION_COMMANDS_20261206.md](../results/split_or_rescan/stage5_development_first_correction_20261206/GPU_EXECUTION_COMMANDS_20261206.md). It documents the order and stop conditions; this correction did not execute that GPU plan.
