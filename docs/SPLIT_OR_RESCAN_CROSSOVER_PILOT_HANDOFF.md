# Split or Rescan crossover pilot

6 December 2026 · Proposed protocol and coding-agent handoff

## Objective and authorization

Determine whether a useful split-versus-RGB choice exists under matched reconstruction budgets. The fixed-target question is whether split helps on one priority target and RGB on the other. The whole-room question is whether the best split placement beats the best RGB placement when both can target either fixture. The archived STYLE result rested on one camera in one seed, and RGB aimed at the other fixture matched its whole-room score. COTTON showed a stronger RGB advantage. These results motivate this pilot. [Research brief](SPLIT_OR_RESCAN_RESEARCH_BRIEF_20261206.md)

Current scope ends at CPU qualification, registration, and dry-run verification. Return the package and stop before training, GPU preflight, endpoint scoring, or confirmation intake. This pilot is separate from the completed Stage 5 development batch. Qualification and a positive pilot leave the formal advancement flags as recorded.

## 1. Qualify one room

- Register a bounded source queue and its order before inspecting candidates. Use the first eligible room. Exclude venues and source traversals previously used to develop or score these recipes, including the archived crossover examples and the December 6 development rooms. Check duplicates by venue, source identifiers and available metadata. If using a warm checkpoint, check its training manifest against the proposed score frames and their neighboring bursts.
- Require two static text targets with reliable transcripts, distinct physical placements, pose and crop registration, and two usable targeted fit photographs per target. Check the split parent and donor inventory against the frozen recipe on all three warm states. Apply existing compatible qualification thresholds for pose, support and source readability. Record any proposed change or unavailable check for review before sealing.
- Designate A as a split candidate using readable original training views, usable coverage and an existing warm-render deficit on authorized development views. Designate B as an RGB candidate using weaker original support and a measurable gain in the two targeted photos, such as better stroke sampling or a clearer angle. Define the ranking or tie-break from fit-only evidence before evaluating candidate recipes. These labels encode hypotheses.
- Require three physically distinct held-out camera poses per target. Adjacent video frames and near-duplicate poses count once. Freeze a pose separation or deduplication rule before applying it. Use one common set of score frames and crops for all arms. Confirm that the reference text is readable and the crop valid under a blinded source-only check. Keep score-view RGB, OCR results and crops out of training, target selection, registration fitting and recipe tuning. Use fit inputs for all decisions other than score eligibility.
- List core originals, extra originals, targeted A, targeted B and score views in the role manifest. Record source ID, frame and timestamp, pose ID, target ID, split role and hashes. Put near-duplicate frames and pose clusters on the same side of the fit/score boundary. Document whether there are separate capture traversals and whether timing is measured.
- If the predeclared source queue is exhausted or any required input cannot be verified, return the rejection ledger and stop at qualification. A room missing the evidence required for the matrix yields no pilot outcome.

## 2. Freeze the 15 endpoints

Score both A and B from every endpoint, even when the intervention targets only one.

| Arm | A | B |
| --- | --- | --- |
| Native | Native | Native |
| Split A | Redirect splits | Native |
| RGB A | Add targeted RGB | Native |
| Split B | Native | Redirect splits |
| RGB B | Native | Add targeted RGB |

Run each arm in seeds 43, 71 and 101 after separate authorization. Use the archived ordinary-action recipes. Match the warm-state hash, core update order and count, extra-update count, optimizer, model cap, rendering and scoring settings within seed. The extra-update image source is part of the treatment. Native and split receive the original-view schedule for the extra updates, while RGB uses its two registered targeted photos. Verify that the runner implements that contrast before sealing. Defaults inherited from the archived panel are 1,000 core and 100 extra updates, 16 redirected parents and matched donors on split, two targeted photos on RGB and a 120,064-Gaussian cap. The two-scale and plane-fit diagnostics are separate intervention families.

Use the frozen room-preservation comparisons against same-seed Native on the common context views, with floors of -0.10 dB mean and -0.50 dB worst view. Use a 180-second action limit per seed and freeze what it charges, including required intervention-specific preparation and replay. Record capture seconds separately. Archived photos provide a reconstruction-budget comparison with unknown live acquisition effort. Freeze the OCR evaluator, normalization, transcript, edit distance, crop and view identities.

## 3. Register the decision calculation

- **Unit and eligibility.** Use binary exact reading per physical view and seed. Each target has nine paired observations. Report character edits and their reference-character denominator alongside exact reads, with scores for the untargeted fixture. Require a complete eligible three-seed arm for an oracle comparison. Log every guard failure. Report missing or unverified evidence as undetermined. A completed arm that fails a guard is ineligible.
- **Fixed target.** Split A must exceed both Native and RGB A on A's total exact reads. Require the paired gains over each comparator to span at least two distinct camera views and two seeds. For the proposed crossover, apply the mirror rule to RGB B against Native and Split B on B. Define a paired gain as exact under the candidate and inexact under its comparator at the same view and seed. Report paired losses as well. An ineligible comparator does not establish a repeatable head-to-head crossover.
- **Whole room.** Sum exact reads on A and B over the same three seeds for each eligible placement. Compare the best eligible split placement with the strongest eligible no-split comparator, the maximum of Native, RGB A and RGB B. Use one placement for all seeds. Calculate headroom as the larger of zero and the difference between those totals. Report which placements were eligible. If RGB has no eligible placement, label the result as guard-limited and show Native explicitly.
- **Interpretation.** A repeatable crossover supports a further study of choosing an action for a designated target. Positive whole-room headroom supports further study of choosing both action and placement. A guard-limited result identifies a feasibility contrast. Zero headroom with complete eligible arms gives no reason to train a selector for that objective on this recipe. This one-room pilot cannot establish transfer or validate a learned selector.

## 4. Return the CPU package for scientific review

1. Dated registration and source screening ledger with the queue order, attempt limit, exclusion rules, selected room or blocker, and the evidence for each qualification check.
2. Target and role manifests, pose separation and split-leakage checks, source data provenance, and content hashes. Include candidate recipe and warm-state IDs.
3. Fifteen-endpoint manifest with recipe, seed, masks, caps, input hashes and output paths. Include runner and evaluator versions, exact proposed commands and execution stop conditions.
4. Score-blind CPU report checking role disjointness, fit-only input provenance, schedule matching, split inventory, shot count, guard definitions and artifact completeness. Verify the decision arithmetic with small dummy cases for crossover, tie, off-target loss, timed or preservation failure and missing evidence.
5. Short review memo stating what passed, what remains unknown, and whether the room is ready for separate GPU authorization. If it fails qualification, give the specific unmet condition. Record the handoff and all work in the experiment log.

After review and explicit authorization, execute only the frozen endpoints. Seal receipts before scoring and deliver the per-view and per-seed table, guard results, charged times, fixed-target decisions, whole-room headroom and a one-page interpretation.
