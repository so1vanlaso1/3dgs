# Stage 5 development results

6 December 2026 · Split or Rescan?

Neither room recovered an exact word under the registered policies. Two-scale reduced character errors relative to Native in the SEEK / UNDEFEATED room. The matched controls show why the baseline matters: targeting UNDEFEATED with two-scale modestly reduced errors relative to the same single-scale recipe, while targeting SEEK with two-scale increased errors and lost two exact reads from the same diagnostic control. Both lost reads were repeats of one camera view. The registered readiness result remains false.

## Source screening and sealed choices

The seven intake registrations contain **73 distinct scene IDs**, with an archived inventory for every registered rank. The six 12-clip queues were [original fresh](../results/split_or_rescan/stage5_two_scale_fresh_intake_20261204/source_screen_registration.json), [diverse](../results/split_or_rescan/stage5_two_scale_diverse_intake_20261205/source_screen_registration.json), [overlap-first](../results/split_or_rescan/stage5_two_scale_overlap_intake_20261205/source_screen_registration.json), [source-first](../results/split_or_rescan/stage5_source_first_intake_20261205/registration.json), [continuation batch 1](../results/split_or_rescan/stage5_source_continuation_batch_20261205/registration.json) and [continuation batch 2](../results/split_or_rescan/stage5_source_continuation_batch2_20261205/registration.json). The [single-bookstore continuation](../results/split_or_rescan/stage5_source_continuation_20261205/registration.json) added one. The admissions yield was **2/73 screened clips**. Screening depth varied and scene IDs count clips, so this yield measures recruitment effort. The experimental denominator was **two physically distinct development rooms**, with both retained and zero fresh confirmation rooms scored.

Source admission required two separate fixtures with four exact source reads per fixture, evidence of the same word region outside the close pass, and fit-only geometry and localization checks for the reserved views. Rank04 is an ERKE clothing display with a mannequin island and shoe table. Its supplemental and scoring views share one late traversal. Rank06 is a bookstore area with a children's book island and burgundy shelving. Its supplemental and scoring views share a close traversal per fixture, and its fit-derived width estimates use few views. The results describe held-out views on these recorded routes. [Rank04 qualification](../results/split_or_rescan/stage5_source_first_intake_20261205/rank04_detail/decision.json) · [Rank06 qualification](../results/split_or_rescan/stage5_two_scale_fresh_intake_20261204/rank06_camera_coverage_review_20261205/qualification_decision_20261205.json)

| Room | Sealed fixture order | Supplemental frames | Held-out score frames | Residual-selected candidate | Fixed two-scale |
| --- | --- | --- | --- | --- | --- | 
| rank04 clothing | 1 RUNNING, 2 PLAY | RUNNING 3237, 3280 · PLAY 3325, 3370 | RUNNING 3160, 3210 · PLAY 3100, 3260 | AD on PLAY | DA on RUNNING |
| rank06 bookstore | 1 UNDEFEATED, 2 SEEK | UNDEFEATED 1470, 1440 · SEEK 3480, 3450 | UNDEFEATED 1380, 1229 · SEEK 3540, 3420 | DA on UNDEFEATED | AD on SEEK |

`AA` is Native continuation on both fixtures. `D` denotes Combined (local splits plus the two supplemental photos) on its fixture, with the other fixture untargeted. Both choices were sealed before scoring. Both fixtures in all three seeds per room realized the registered 16 parent and 16 donor allocations. Each matched loss pair used the same warm start, seed, schedule, photos, placement and replay work counts. The cap was 120,064 Gaussians, with 1,000 core and 100 extra updates. The preservation floors were −0.10 dB mean and −0.50 dB worst context PSNR change over 25 frozen views per room, with a 180 s charged limit. [Roster](../results/split_or_rescan/stage5_development_first_amendment_20261205/development_roster.json) · [Choice and dose receipt](../results/split_or_rescan/stage5_development_first_correction_20261206/choice_and_dose_preflight.json) · [Registration](STAGE5_PROTOCOL_AMENDMENT_20261205.md)

## Registered per-room comparisons

Each cell gives exact reads and, where a policy is uniquely defined, character errors over reference characters (CER). The 12 reads per policy per room repeat the same four fixture/view pairs over seeds 43, 71 and 101. They represent four physical views in each room, with six observations per fixture, and are not independent room trials.

| Room | Native AA | Strongest fixed single-scale | Fixed two-scale | Sealed candidate two-scale | Best eligible registered placement |
| --- | --- | --- | --- | --- | --- |
| rank04 | 0/12 · 68/66 | Native AA, eight-way exact tie · 0/12 · 68/66 | RUNNING DA · 0/12 · 68/66 | PLAY AD · 0/12 · 69/66 | 0/12, tied across all 12 eligible slots |
| rank06 | 0/12 · 81/84 | Native AA, eight-way exact tie · 0/12 · 81/84 | SEEK AD · 0/12 · 74/84 | UNDEFEATED DA · 0/12 · 70/84 | 0/12, tied across all 12 eligible slots |

Raw and guarded exact totals agree for these policies. The nine ordinary placements, both two-scale directions and the residual-selected single-scale plane control were eligible in each room. The registered oracle ties across these slots, so it has no unique CER. Its exact-read headroom is zero against both the strongest fixed single-scale policy and fixed two-scale. There were no missing oracle endpoints and all six matched direction/seed pairs per room validated. Candidate and fixed two-scale passed every seed's dose, preservation and time checks. The minimum mean/worst context changes were −0.004/−0.043 dB for the rank04 candidate and −0.001/−0.014 dB for its fixed policy. For rank06 they were −0.011/−0.057 dB and −0.033/−0.123 dB, respectively. Maximum charged times were 14.678/14.622 s in rank04 and 14.936/14.739 s in rank06 (candidate/fixed). Package and selection leads were both zero in each room. [Whole-roster decision](../results/split_or_rescan/stage5_development_first_correction_20261206/batch_decision.json)

## Paired exact reads and character errors

Each entry is **exact flag / character edits** for the fixture, frame and seed. CER divides the edit count by the reference length and can exceed 1 when OCR inserts characters. Both fixture rows are shown for every direction, so each comparison includes the untargeted fixture. `1×` and `2×` mean single-scale and two-scale **plane Combined** on the indicated fixture. Native also represents the strongest fixed single-scale policy after the registered tie-break. The rows were paired from the archived `text.csv` files and their hashes checked against the score evidence. [Rank04 evidence index](../results/split_or_rescan/stage5_development_first_amendment_20261205/rooms/rank04_play_running/scored_rows.json) · [Rank06 evidence index](../results/split_or_rescan/stage5_development_first_amendment_20261205/rooms/rank06_seek_undefeated/scored_rows.json)

### rank04 · RUNNING / PLAY

| Fixture | Frame | Seed | Native | DA 1× | DA 2× fixed | AD 1× | AD 2× candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RUNNING | 3160 | 43 | 0 / 7 | 0 / 5 | 0 / 7 | 0 / 7 | 0 / 7 |
| RUNNING | 3210 | 43 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 |
| RUNNING | 3160 | 71 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 |
| RUNNING | 3210 | 71 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 |
| RUNNING | 3160 | 101 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 |
| RUNNING | 3210 | 101 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 | 0 / 7 |
| PLAY | 3100 | 43 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 9 |
| PLAY | 3260 | 43 | 0 / 3 | 0 / 4 | 0 / 3 | 0 / 4 | 0 / 3 |
| PLAY | 3100 | 71 | 0 / 4 | 0 / 5 | 0 / 4 | 0 / 4 | 0 / 3 |
| PLAY | 3260 | 71 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 2 | 0 / 4 |
| PLAY | 3100 | 101 | 0 / 5 | 0 / 5 | 0 / 5 | 0 / 4 | 0 / 4 |
| PLAY | 3260 | 101 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 4 |

### rank06 · UNDEFEATED / SEEK

| Fixture | Frame | Seed | Native | DA 1× | DA 2× candidate | AD 1× | AD 2× fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UNDEFEATED | 1380 | 43 | 0 / 10 | 0 / 6 | 0 / 5 | 0 / 10 | 0 / 10 |
| UNDEFEATED | 1229 | 43 | 0 / 9 | 0 / 9 | 0 / 9 | 0 / 9 | 0 / 9 |
| UNDEFEATED | 1380 | 71 | 0 / 10 | 0 / 10 | 0 / 10 | 0 / 10 | 0 / 10 |
| UNDEFEATED | 1229 | 71 | 0 / 9 | 0 / 10 | 0 / 8 | 0 / 9 | 0 / 9 |
| UNDEFEATED | 1380 | 101 | 0 / 10 | 0 / 4 | 0 / 4 | 0 / 10 | 0 / 10 |
| UNDEFEATED | 1229 | 101 | 0 / 9 | 0 / 10 | 0 / 10 | 0 / 9 | 0 / 9 |
| SEEK | 3540 | 43 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 3 | 0 / 2 |
| SEEK | 3420 | 43 | 0 / 4 | 0 / 4 | 0 / 4 | **1 / 0** | 0 / 4 |
| SEEK | 3540 | 71 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 3 | 0 / 4 |
| SEEK | 3420 | 71 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 1 | 0 / 1 |
| SEEK | 3540 | 101 | 0 / 4 | 0 / 3 | 0 / 4 | 0 / 1 | 0 / 5 |
| SEEK | 3420 | 101 | 0 / 4 | 0 / 4 | 0 / 4 | **1 / 0** | 0 / 1 |

## What the existing controls localize

### Change the loss, hold the fixture and direction fixed

| Room · plane Combined target | Exact, 1× → 2× | Targeted edits, 1× → 2× | Untargeted edits, 1× → 2× | Whole-room errors, 1× → 2× |
| --- | --- | --- | --- | --- |
| rank04 · DA RUNNING | 0/12 → 0/12 | 40 → 42 | PLAY 28 → 26 | 68/66 → 68/66 |
| rank04 · AD PLAY | 0/12 → 0/12 | 22 → 27 | RUNNING 42 → 42 | 64/66 → 69/66 |
| rank06 · DA UNDEFEATED | 0/12 → 0/12 | 49 → 46 | SEEK 23 → 24 | 72/84 → 70/84 |
| rank06 · AD SEEK | **2/12 → 0/12** | 8 → 17 | UNDEFEATED 57 → 57 | 65/84 → 74/84 |

In rank06 AD, the matched single-scale control read SEEK at frame 3420 in seeds 43 and 101. All three control seeds passed the preservation and split checks. The worst mean/worst-view changes were −0.039/−0.171 dB and the highest archived replay time was 14.312 s. The full registered oracle includes only the residual-selected single-scale plane direction (DA in rank06). The extra single-scale AD endpoint was gathered for matching the AD loss comparison. Its two exact reads therefore show whole-word recovery in a diagnostic endpoint outside the decision action space. They do not alter the registered oracle or readiness, and they rule out a claim that every archived loss control returned zero. [Seed 43 single-scale CSV](../results/split_or_rescan/stage5_development_first_amendment_20261205/rooms/rank06_seek_undefeated/plane_AD/seed43/AD/text.csv) · [Seed 101 single-scale CSV](../results/split_or_rescan/stage5_development_first_amendment_20261205/rooms/rank06_seek_undefeated/plane_AD/seed101/AD/text.csv) · [Registered endpoint scope](STAGE5_PROTOCOL_AMENDMENT_20261205.md)

### Change the fixture, hold two-scale fixed

The sealed selector chose a different fixture from fixed two-scale in each room. In rank04 it changed 68 to 69 edits, all of the net worsening on PLAY, and gained zero exact reads. In rank06 it changed 74 to 70 edits by reducing UNDEFEATED errors from 57 to 46 while SEEK errors rose from 17 to 24. It gained zero exact reads. Thus the four-edit net improvement in rank06 is a descriptive selection effect on CER. The registered result shows zero incremental selection value on exact reading. The two diagnostic single-scale reads cannot be obtained by switching fixtures within the sealed two-scale family.

### Source and rendered crops

These are existing crops at the indicated score views. The clothing source qualification crops have different dimensions from the scoring crops. The visual comparison shows loss of recognizable stroke separation, with no pixel-level measurement inferred across those crop sizes.

| Score view | Source qualification crop | Single-scale render | Two-scale render |
| --- | --- | --- | --- |
| SEEK 3420, seed 43, AD | ![Source SEEK with distinct letters](../results/split_or_rescan/stage5_two_scale_fresh_intake_20261204/rank06_camera_coverage/native_ocr/seek_03420.png) | ![Single-scale SEEK with soft but readable letters](../results/split_or_rescan/stage5_development_first_amendment_20261205/rooms/rank06_seek_undefeated/plane_AD/seed43/AD/SEEK_03420.png) | ![Two-scale SEEK with soft letter boundaries](../results/split_or_rescan/stage5_development_first_amendment_20261205/rooms/rank06_seek_undefeated/two_scale/seed43/AD/SEEK_03420.png) |
| UNDEFEATED 1380, seed 101, DA | ![Source UNDEFEATED with separated strokes](../results/split_or_rescan/stage5_two_scale_fresh_intake_20261204/rank06_camera_coverage/native_ocr/undefeated_01380.png) | — | ![Two-scale UNDEFEATED with softened strokes](../results/split_or_rescan/stage5_development_first_amendment_20261205/rooms/rank06_seek_undefeated/two_scale/seed101/DA/UNDEFEATED_01380.png) |
| RUNNING 3160, seed 43, DA | ![Source RUNNING on clothing](../results/split_or_rescan/stage5_source_first_intake_20261205/rank04_detail/mapped_words_03160_RUNNING.png) | — | ![Two-scale RUNNING with merged dark strokes](../results/split_or_rescan/stage5_development_first_amendment_20261205/rooms/rank04_play_running/two_scale/seed43/DA/RUNNING_03160.png) |
| PLAY 3260, seed 71, AD | ![Source PLAY on the display](../results/split_or_rescan/stage5_source_first_intake_20261205/rank04_detail/mapped_words_03260_PLAY.png) | — | ![Two-scale PLAY with merged edges](../results/split_or_rescan/stage5_development_first_amendment_20261205/rooms/rank04_play_running/two_scale/seed71/AD/PLAY_03260.png) |

At SEEK 3420, both renders retain the broad letter shapes, but the single-scale crop returns `SEEK` and two-scale returns `=` for seed 43. At UNDEFEATED 1380, the candidate returns `URDERATE` for seed 101 (four edits), with visible blur compared with the source. RUNNING and PLAY show distinct source letters and much softer, sometimes merged strokes in the shown renders. These observations locate a source-to-render gap and, for SEEK, a tested loss-dependent OCR change at a fixed pose. **Hypothesis:** reduced-width supervision may change local stroke contrast or spacing enough to cross the OCR threshold. The available crops do not isolate that mechanism from pose and subpixel sampling, Gaussian representation, optimization or compositing.

## Bounded conclusion

The earlier results establish that exact recovery can occur under other archived conditions. In Ancient Tombs, Native and split-only gave 1/6 and 3/6 on one title, while Targeted, Combined and Extra-wide each gave 6/6. In the earlier plane study, BEDDING went from 0/6 Native to 4/6 on held-out views under single-scale plane Combined. The later two-scale change added one UNDERWEAR read (0/6 → 1/6) and left the bedding room exact total at 4/12, with different paired outcomes. These historical results retain their original protocols and do not contribute reads to this batch. [Ancient Tombs and released controls](../plan-splitorrescan.md#research-decision-6-december-2026) · [Earlier crop audit](../results/split_or_rescan/stage5_recovery_step3_residual_plane_two_rooms_20261204/stroke_diagnostic/comparisons.csv) · [Released two-scale decision](../results/split_or_rescan/stage5_recovery_step3_residual_plane_two_rooms_20261204/two_scale_development/decision.json)

Under the tested budgets, sealed choices and room-preservation limits, the registered policies recovered whole words in **0/2 development rooms**. Keep both negative rooms in that denominator. In the bookstore the two-scale policies reduced errors versus Native (81/84 → 74/84 fixed and 70/84 candidate). The same-fixture comparison shows a small improvement on UNDEFEATED and a regression on SEEK, where the excluded diagnostic single-scale direction recovered one physical view in two seeds. Stage 5 remains open and Stage 6 remains on hold. The unresolved contrast is why the matched loss change removed the SEEK 3420 reads while yielding a modest UNDEFEATED error reduction. Any further experiment requires a specific test of an unresolved contrast and a new dated amendment.
