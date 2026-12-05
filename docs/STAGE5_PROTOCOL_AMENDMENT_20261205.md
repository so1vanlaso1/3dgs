# Stage 5 Protocol Amendment 01 — Development-First Execution Order

- **Amendment id:** `stage5-amendment-01-development-first-20261205` (version 1)
- **Sealed:** first frozen 2026-12-05T15:42:44+00:00; re-frozen 2026-12-05T17:23:19+00:00
  after final implementation corrections, while nothing was published. The machine-readable
  freeze is
  `results/split_or_rescan/stage5_development_first_amendment_20261205/amendment_registration.json`
  (sha256 `2ed75b9e…`)
- **Amends:** the three-room roster-sealed-before-scoring sequence of
  `stage5_recovery_step3_residual_plane_two_rooms_20261204/preregistration.json` and the
  `role_precedence` note of `stage5_source_first_intake_20261205/registration.json`, as
  directed by the 2026-12-05 scientific review recorded in `docs/EXPERIMENT_LOG.md`.
- **Status:** CPU implementation, protocol freeze, sealed source manifests, CPU preflight and
  scoring regression audit complete. **No Gaussian training, no warm-up training, no GPU
  experiment batch has been launched, and no fresh reconstruction score has been opened.**
- **Documented here:** the dated amendment; the frozen roster and future confirmation
  admission rule; the 72-endpoint matrix; runner generalization; the context reconciliation;
  the scoring and compute rules; the preflight evidence; the blockers.

## 0. Authorization boundary (unchanged by this amendment)

Until independent scientific review returns, this amendment authorizes only:

- protocol documents, registrations, manifests and hashes;
- CPU-only, score-blind preflight and scoring-regression checks;
- runner generalization that leaves the tested intervention mathematics byte-identical.

It does **not** authorize launching Gaussian training, warm-up training or the GPU experiment
batch; searching for additional datasets; redesigning the loss; retraining the predictor;
modifying numerical acceptance gates; or opening fresh reconstruction scores. All numerical
acceptance thresholds are preserved exactly.

## 1. Amended execution order

1. **Freeze before any development score is opened** (completed by this amendment):
   - the two prospective development rooms and their sealed roles (§2);
   - the future confirmation candidate ordering, source-only admission requirements, venue
     exclusions, attempt limit and first-qualified-room rule (§3);
   - the 72-endpoint diagnostic matrix, its comparators, baseline split and oracle rules (§4,
     §5, §9);
   - every frozen numerical parameter (§6).
2. **Development batch** (future GPU execution, §12): seal choices, train the nine ordinary
   placements, both matched single-scale plane controls, both two-scale plane endpoints and
   score all 72 endpoints for each room.
3. **Decision** (CPU): endpoint-matrix evaluation with the undetermined-on-missing rule,
   matched-comparison audit, compute accounting and the readiness gate (§9, §11).
4. **Deferred third-room search:** starts only if the development readiness gate passes
   (§11), under the frozen admission rules (§3). If it fails or endpoints are undetermined,
   Stage 5 remains open with a development-only conclusion and any continuation requires a
   new dated amendment.

**Neither development room may be replaced after observing results.** Both rooms remain in
the denominator regardless of outcome.

## 2. Frozen development roster

| Slot | Room | Rank | Scene | Fixtures (sealed order) | Wide reference | Fit cameras / tracks ≤2 px | Context |
|---|---|---|---|---|---|---|---|
| Development 1 | `rank06_seek_undefeated` (original rank 6 bookstore) | 6 | `84148bf4…b8e3` | UNDEFEATED, SEEK | frame 0 | 78 / 12,515 | 25 frozen |
| Development 2 | `rank04_play_running` (fresh rank 4 clothing store) | 4 | `de4fa262…83e2` | RUNNING, PLAY | frame 260 | 152 / 11,012 | 25 frozen from 30 localized |

- Qualification decisions: `rank06_camera_coverage_review_20261205/qualification_decision_20261205.json`
  (sha256 `5cd581c3…2261`) and `rank04_detail/decision.json` (sha256 `39312ee1…b454`).
- Sealed role assignments (K = 2 views per role; two targeted photos per fixture):
  - UNDEFEATED: targeted [1470, 1440], score [1380, 1229], wide [990, 1050]
  - SEEK: targeted [3480, 3450], score [3540, 3420], wide [30, 90]
  - RUNNING: targeted [3237, 3280], score [3160, 3210], wide [50, 210]
  - PLAY: targeted [3325, 3370], score [3100, 3260], wide [0, 134]
- Fixture order is the registered common-reference rule: the minimum-ID fit frame at which
  every fixture quad projects fully inside the image with positive depth and incidence > 0.12
  against its front-observation normal, fixtures ordered left-to-right by mean projected u
  (rank06: frame 0, the only candidate; rank04: frame 260 of 70 candidates).
- Sealed ConfirmationScene-compatible source manifests (roles, tracks, split, localization,
  renamed fit models, hard-linked evaluation images with hash gates) live under
  `rooms/<room>/` and were proven loader-equivalent by instantiating the production
  `ConfirmationScene` on CPU for both rooms.
- The rank04 opening-sweep wide-role poses (frames 0, 50, 134, 210) were not persisted at
  qualification time; they were re-derived deterministically (seed 42, stored feature
  databases, same registered procedure) and every one of the 12 opening frames reproduced its
  persisted inlier count exactly, with the four role frames reproducing their persisted
  projected-quad median errors to < 1e-6 px.

## 3. Future confirmation admission rule (frozen before development scores open)

- **Start:** only after the development readiness gate (§11) passes.
- **Candidate ordering:** a new pre-registered queue built with the sealed source-first intake
  selection procedure (two bounded unseen catalogue IDs per category in catalogue order,
  interleaved in listed category order), excluding every scene in `venue_exclusions.json`
  (86 scenes frozen: every scene hash sealed in any protocol, registered queue or development
  manifest under `results/split_or_rescan`, plus the two development rooms) and every previously
  dispositioned candidate. The queue is hash-sealed with a UTC timestamp before any screening;
  candidates are screened in registered rank order.
- **Source-only admission requirements** (all must pass; evidence sealed before any score):
  1. two physically distinct static fixtures per room;
  2. ≥ 4 exact native English OCR reads per fixture across distinct views, assigned as two
     targeted and two scoring views;
  3. word region identifiable by stable landmarks outside the fixture's complete close pass;
  4. fit-only map with close passes withheld: one registered component, ≥ 10,000 tracks ≤ 2 px;
  5. every held-out role/context view localized with ≥ 30 inliers; homography p90 ≤ 1.25 px;
     projected-quad median error ≤ 3 px;
  6. width separation: minimum targeted width > 1.1 × max(maximum fit width, maximum wide width);
  7. view separation: every role pair and role/fit pair satisfies angle > 2° or relative
     baseline > 4% or perceptual-hash distance > 4;
  8. exactly 25 primary context views frozen by the registered even-interval coverage rule,
     disjoint from fit/roles/close passes; unique image hashes across all observed frames;
  9. a common fit reference frame exists; fixtures ordered left-to-right in it;
  10. venue independence: distinct physical interior from both development rooms and every
      previously scored room;
  11. all dispositions, roles and evidence hashes sealed before any reconstruction score opens.
- **Attempt limit:** one pre-registered batch of at most 12 candidates per confirmation search
  phase. Continuation beyond the limit requires a new dated amendment; it is never automatic.
- **First-qualified-room rule:** the first candidate in the frozen order passing every
  requirement becomes the confirmation room; screening stops immediately; its roles are sealed;
  it may not be replaced after qualification or after any reconstruction score is opened.
  Failed candidates are dispositioned with their first unmet criterion and are never retried.
- The same venue physically filmed as an excluded room is excluded even under a different
  scene id.

## 4. Diagnostic endpoint matrix (72 endpoints)

Per room and per seed (43, 71, 101), 12 endpoint slots are registered — 36 per room, 72 across
both rooms, before any valid provenance-matched reuse:

| Family | Count/seed | Definition |
|---|---|---|
| ordinary | 9 | the standard single-scale matrix `AA, BA, CA, DA, EA, AB, AC, AD, AE` |
| two_scale_plane | 2 | two-scale plane Combined on fixture 1 (`DA`) and fixture 2 (`AD`) |
| single_scale_plane_control | 1 | original single-scale plane Combined on the residual-selected fixture |

- The single-scale plane control is distinct from the same-case ordinary endpoint (plane-local
  installation vs standard split installation), so no reuse applies in this batch; the frozen
  deduplication rule permits reuse only on an exact `dedup_key` match (room, seed, case, loss
  recipe, installation recipe, photo frames) with receipt/hash verification.
- Each two-scale direction also has its matched single-scale plane control trained by the batch
  plane phase (`plane_DA`, `plane_AD`); the residual one doubles as the 12th policy slot, the
  other is the matched-control prerequisite for the non-residual direction. Both are scored;
  the prerequisite is diagnostic infrastructure, not a 13th policy slot.
- Full manifest: `endpoint_manifest.json` (72 slots with directories, warm states, schedules,
  allocations, photo frames, loss recipes, matched-control pointers and dedup keys).

## 5. Comparators and baseline split

- The **eight registered fixed policies** are preserved unchanged: `native, split, targeted,
  combined, wide, frequency, coverage, residual_targeted` (sealed case mapping from each
  room's `residual_plane_choices.json`).
- Added: the **same-recipe fixed two-scale comparator** `fixed_two_scale` — the two-scale plane
  Combined applied to the fixture selected by the ordinary registered Combined width rule,
  scored from the registered two-scale endpoint on that fixture, charged width selection +
  allocation + zero decision seconds (the rule is registered, not re-decided).
- **Baseline split (frozen):** the single-scale baseline is the strongest of the eight fixed
  policies; the package baseline adds `fixed_two_scale`. A win shared by the fixed two-scale
  policy supports the intervention package; **incremental selection value requires a distinct
  successful choice** and is reported separately as the candidate lead over `fixed_two_scale`.
  Historical gains earned by a different recipe are excluded from the new threshold.

## 6. Frozen numerical parameters (all preserved)

K = 2 photos per targeted fixture and 2 views per role; seeds 43, 71, 101; paired warm states
(`matrix/seed<S>/warm.pt`, replay rng seed+500); 16-split dose; Gaussian cap 120,064; warm 1,601
updates, core 1,000 + extra 100 with the unchanged sealed schedule and photo-slot semantics;
the tested 50/50 two-scale loss `0.5 × (0.8 masked L1 + 0.2 masked SSIM) + 0.5 × masked L1 after
area downsampling to the fit-derived 75th-percentile width`; mean context PSNR floor −0.10 dB;
worst-view context PSNR floor −0.50 dB; charged-time limit 180 s; minimum OCR lead 1; 12 reads
per policy; 25 context views; scoring crop 225×72, `bright=False`; registered intrinsics are
the fit cameras' pinhole K with the radial term quantified in the preflight (≤ 1.48 px on role
and wide-reference frames, versus ordering margins > 200 px and a 49 px room-mask dilation).

## 7. Runner generalization and math identity

`scripts/run_split_or_rescan_stage5_two_scale.py` (the task text's
`run_split_or_rescan_stage5_two_scale.py` does not exist; this is the released two-scale runner,
hash `d740a8e4…c55` as recorded throughout the log) was generalized:

- removed: `RANKS = (19, 30)`, `CASE = 'DA'`, `scene.words[0]`, the `plane_DA`-derived control
  path, the panel `REGISTRATION/ROOT/LOCK` resolution, the released `comparisons.csv` baseline
  and the released-room decision reads;
- added: manifest-driven room resolution, both fixture directions via the `joint.branch`
  convention (`DA`→words[0], `AD`→words[1], ambiguity-checked), per-direction width selection
  and timing files, matched-control resolution `plane_<case>`, optional training-read baseline,
  a runtime `verify_math_unchanged()` guard and fit/report phases;
- **the intervention mathematics (`area_weights`, `ReducedPhoto`, `two_scale_joint`) is
  byte-identical** to the frozen snapshot `two_scale_math_snapshot.json`
  (source sha256 `782633bf…13dd7`), enforced statically by the preflight and dynamically by
  the runner and the batch verify phase;
- the pre-generalization file remains reproducible from git at the released hash; the
  generalized file is `3634ebee…375` (see `cpu_preflight/amendment_runner_lock.json`). Diff:
  `runner_diff/two_scale_runner_generalization.diff`.

## 8. Context reconciliation (rank04: 30 localized → 25 evaluator views)

The evaluator requires exactly 25 primary context views. rank04 localized 30. The frozen
reconciliation applies the registered source-only coverage rule (the rank06 qualification
precedent, `make_rank06_context_contact.py` line 12): over the route-ordered localized
candidates keep indices `round(i·(n−1)/24)`, i = 0…24. For n = 30 this drops frames
**491, 947, 1403, 1783, 2239** and freezes
`[263, 339, 415, 567, 643, 719, 795, 871, 1023, 1099, 1175, 1251, 1327, 1479, 1555, 1631,
1707, 1859, 1935, 2011, 2087, 2163, 2315, 2391, 2467]`. The same rule reproduces the rank06
sealed 25-view freeze exactly (consistency-checked). No reconstruction outcome influenced the
selection; the rule, the ordered candidate lists and the frozen sets are sealed in
`context_freeze.json`.

## 9. Scoring, oracle and compute rules

Implemented in `scripts/evaluate_split_or_rescan_stage5_endpoint_matrix.py` and regression-tested
(25/25 passing, including a released-rows dry run that reproduces the released rank30 fixed
policy scores exactly):

- **Eligibility (unchanged):** per seed, context deltas within −0.10/−0.50 dB, split dose
  realized (16 for B/D actions, 0 otherwise), finite charge with 0 ≤ charge ≤ 180 s. A policy's
  guarded score falls back to Native when any selected seed fails.
- **Missing endpoints:** any missing, unscored or hash-failing endpoint makes every oracle
  comparison containing its family `undetermined` — the action space is never silently reduced.
  Present-but-ineligible families report `no_feasible_lead`, distinctly.
- **Oracle headroom:** ordinary (9), two-scale (2) and full (12) room-level oracles with
  headroom against both the single-scale fixed baseline and the package baseline.
- **Discrimination:** insufficient headroom (oracle ≤ package baseline), incorrect fixture
  selection (residual two-scale below an eligible other-fixture two-scale endpoint, or
  `fixed_two_scale` outscores the candidate), ineffective family (max of two-scale/control ≤
  best ordinary non-plane endpoint), loss-vs-selection (matched candidate−control delta;
  `fixed_two_scale` − single-scale baseline), and context/compute failure (per-endpoint guard
  fields).
- **Matched comparison:** the single-scale and two-scale comparisons must use identical
  fixtures, photographs, parent/donor installation and schedules; validated from saved receipts
  (`start_sha256`, `schedule_sha256`, `photo_frames`, `split`, `gaussians`, step/render/backward
  counts, `installation.json` and `schedule.json` hashes) for every seed.
- **Charged time:** replay (`measured_replay_work.json` end-to-end) + online selection work +
  decision seconds; see `COMPUTE_ACCOUNTING_20261205.md`. All online policy-selection work is
  accounted: width selection (per direction, measured), feature aggregation across seeds
  (restore/feature/allocation/width from the sealed choices packet) and synchronized replay.

## 10. CPU preflight (score-blind) — complete, 72/72 checks green

`scripts/preflight_split_or_rescan_stage5_development_rooms.py` ran with
`CUDA_VISIBLE_DEVICES=-1` (torch reports no CUDA, uninitialized) and opened no reconstruction
score. Results: `cpu_preflight/preflight_results.json` (72 checks, 0 failures, both rooms,
both fixture directions). Verified: target ordering and case mapping; sealed source and
evaluation frame identities (re-hashed against the original qualification evidence); the
fit-only common reference; camera coordinates, depths and scene normalization (reproduced to
1e-12); role quad re-projection (reproduced persisted median errors to 0.0); target crop masks
(positive inner support on every targeted frame); native and reduced dimensions (two distinct
scales everywhere, factors 0.54–0.74); the fit-only 75th-percentile width calculation
(reproduced exactly); positive reduced-mask support (identity loss 0, zero-prediction loss > 0);
context off-target mask support; the absence of released-room dependencies in the runner and of
any score artifact under the sealed directories.

## 11. Development readiness gate

Frozen in `endpoint_manifest.json` and implemented in `readiness_gate()`:

1. all 72 endpoint slots present, hash-verified and scored for both rooms (otherwise the
   affected comparisons are undetermined and the gate is not passed);
2. matched single-scale vs two-scale comparisons verified identical;
3. at least one room where the leading package policy (better-guarded of
   `plane_candidate_two_scale` and `fixed_two_scale`) is ≥ 1 read above the strongest of the
   eight registered single-scale fixed policies and ≥ Native, with all selected seeds passing
   the context, split and charged-time guards;
4. summed package lead across both rooms nonnegative;
5. incremental selection value reported separately; a shared win supports the package.

Pass → authorize the deferred third-room search under §3. Fail → Stage 5 remains open with a
development-only conclusion; no confirmation search; continuation requires a new dated
amendment.

## 12. Future GPU batch

Exact commands, ordering, prerequisites and stop conditions:
`GPU_EXECUTION_COMMANDS_20261205.md`. Nothing in this section has been executed.

## 13. Deliverables index (sha256 prefixes)

- This document: `docs/STAGE5_PROTOCOL_AMENDMENT_20261205.md`
- Machine freeze: `amendment_registration.json` (`2ed75b9e…`), `development_roster.json`
  (`f6fb0f5c…`), `endpoint_manifest.json` (`29f0881f…`), `context_freeze.json` (`ecb068c5…`),
  `venue_exclusions.json` (`306e0791…`), `two_scale_math_snapshot.json` (`264cedef…`)
- Room seals: `rooms/rank06_seek_undefeated/manifest_seal.json` (`1a25143a…`),
  `rooms/rank04_play_running/manifest_seal.json` (`5a19d3ed…`)
- Preflight: `cpu_preflight/preflight_results.json` (`0b83a468…`),
  `cpu_preflight/amendment_runner_lock.json` (`2d5c600a…`)
- Scoring audit: `scoring_regression/regression_results.json` (`cbcc1864…`, 25/25)
- Runner diff: `runner_diff/two_scale_runner_generalization.diff`
- Scripts: generalized runner (`3634ebee…`), registration/export
  (`f6423d28…`), preflight (`73e82e9a…`), endpoint-matrix evaluator (`dbc3a15c…`), batch
  orchestrator (`569439ce…`), tests (`bdc82f0d…`)

## 14. Blockers and limitations

Detailed in `BLOCKERS_AND_LIMITATIONS_20261205.md`. Headlines: no third room qualified (the
search is deferred by design, not blocked); the rank04 targeted/score views share one late
traversal; the GPU phases reuse panel machinery not yet run on these rooms; the released
two-scale evidence showed zero net gain, so the prior for a development win is low; the
readiness outcome is unknown until the future batch runs.