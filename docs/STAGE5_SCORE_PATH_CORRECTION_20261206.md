# Stage 5 score-path correction — 2026-12-06

## Scope

The v2 GPU run completed both rooms' registered replay and fit phases, but its first score command stopped before loading any scored outcomes. The failure was a caller mismatch: run_split_or_rescan_stage5_development_batch.py requested fixture_index_of from the two-scale runner, while fixture_index_of is defined by the endpoint-matrix evaluator. The error was an AttributeError at the first ordinary endpoint receipt check.

The v2 source files, v2 CPU report and lock, room seals, dose receipt, replay artifacts, and v2 execution plan remain unchanged. The v3 orchestrator is an isolated copy. It fixes the helper lookup by calling evaluator.fixture_index_of(case) in case_target_action. The initial post-replay CPU audit then showed that the v2 verifier expected 1,200 renders for every ordinary branch, although the registered original-branch cases AA, BA and AB have no supplemental-photo slots and their frozen receipts correctly record 1,100 forward/backward renders. Photo-bearing branches record 1,200. The v3 verifier derives this fixed 100-render increment from the sealed two-photo frame list and retains 1,100 optimizer steps, the 16-split checks, and all other receipt requirements. These are score-path and receipt-validation fixes only; they do not change training math or any completed replay artifact.

The failed score call ended before trial.replay.score, score_endpoint, or the two-scale report phase. No per-endpoint text/context score, scored_rows.json, score_aggregation_receipt.json, room decision, final batch decision, or diagnostic was created by that call.

## Post-replay CPU gate

Because the original v2 preflight correctly rejects trained model and plane artifacts, the post-replay gate is separate and score-blind. The first audit attempt is preserved at score_path_fix_v3/cpu_score_preflight. The corrected gate writes to score_path_fix_v3/cpu_score_preflight_corrected and verifies:

1. The original v2 report and lock are unchanged and passed all 72 checks.
2. The sealed amendment and both choice packets remain valid.
3. The frozen allocation receipt still records exactly 16 parents and 16 donors for both words, both rooms and all three seeds.
4. All 78 completed replay/fit endpoints (27 ordinary, six matched plane controls and six two-scale fits per room) pass the production artifact and receipt verifier.
5. No held-out text/context score files, aggregation receipt, or decision file has been opened or created.

The v3 lock binds this score-readiness preflight, v3 orchestrator, evaluator, two-scale runner, registration script, released-score audit, this correction note and the score-only execution plan. It lives under score_path_fix_v3 and does not replace the v2 lock. A failed CPU check stops before scoring.

## Execution

After the post-replay CPU gate and v3 runner verification pass, score rank04 and rank06 in that order, then run the whole-roster decision without a room filter. Do not rerun matrix, plane or two-scale fitting. If an endpoint is missing or its receipt fails verification, preserve the comparison as undetermined and do not write a final decision.

This score-path repair does not alter the registered acceptance rules. A development readiness result is separate from formal Stage 5 completion and Stage 6 readiness.
