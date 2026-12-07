# Split or Rescan? Held-out word recovery under a fixed reconstruction budget

**Research brief · 6 December 2026**

## Finding

The choice of intervention affected which words could be read in held-out renders. In a retrospective three-room panel, splitting won on one designated target by one read, while targeted RGB won on another across all three seeds. Allowing the RGB target to vary removed the observed whole-room advantage of choosing between interventions. In the subsequent two-room development batch, even the best registered action chosen with knowledge of the outcomes recovered zero exact words.

## Where each action helped

The December 4 ordinary-action matrices compared Native continuation, redirecting 16 split slots, and adding two archived targeted photographs. Each comparison used the same starting checkpoint and update schedule within seed. Both interventions passed the room-preservation and replay-time limits and finished at 120,064 Gaussians. The study measured reconstruction cost. Live acquisition time remains unknown.

| Designated target | Native | Split-only | Targeted RGB | Paired interpretation |
| --- | ---: | ---: | ---: | --- |
| STYLE | 0/6 | 1/6 | 0/6 | Split recovered frame 109 in seed 101. The other two seeds gave zero. |
| COTTON | 1/6 | 0/6 | 4/6 | RGB recovered 1, 1 and 2 views across seeds. It exceeded split in all three. |

Each row covers two physical views repeated across three seeds. The other word in each room stayed at zero under these three placements. These examples were identified after reviewing the outcomes. [STYLE matrix](../results/split_or_rescan/stage5_recovery_step3_residual_plane_two_rooms_20261204/confirmation/matrix/per_seed.csv) · [COTTON matrix](../results/split_or_rescan/stage5_recovery_step3_residual_plane_two_rooms_20261204/development/rank30/matrix/per_seed.csv)

With placement fixed to the second fixture in each of the three rooms, always using RGB yielded 10 whole-room reads. Choosing the better of RGB and split after scoring yielded 11. If RGB could also target either fixture, it reached the same 11 reads. In the clothing room, directing RGB at UNDERWEAR recovered one STYLE read. The practical value of choosing an intervention therefore depends on who chooses the target. These retrospective best choices bound the available gain. They do not establish that a selector can predict the winner. [Third room matrix](../results/split_or_rescan/stage5_recovery_step3_residual_plane_two_rooms_20261204/development/rank41/matrix/per_seed.csv)

## What transferred to other settings

| Setting | Outcome | Scope |
| --- | --- | --- |
| Ancient Tombs pilot | Native 1/6, split 3/6, targeted RGB 6/6, extra-wide RGB 6/6 | Splitting improved on Native. The wide-photo control matched targeted RGB on this title. |
| Booth qualification | Targeted-photo and fitting package 6/6 on the right body versus 0/6 matched original. Left-heading reads fell from 1/6 to 0/6. | All three seeds passed room and time limits. Several components changed together, limiting attribution to any one component. |
| December 6 development batch | Of 73 screened clips, two rooms qualified. Registered actions recovered an exact word in 0/2 rooms. | In the bookstore, Native, fixed two-scale and the candidate gave 81, 74 and 70 edit errors per 84 reference characters. Partial recovery fell short of the exact-word endpoint. |

The studies used different protocols and retain their own denominators. In a diagnostic control outside the December 6 decision set, single-scale fitting recovered SEEK at frame 3420 in two seeds. Matched two-scale lost both reads. This establishes sensitivity to the fitted loss at that view. The underlying rendering mechanism remains unresolved. [Ancient Tombs comparisons](../results/split_or_rescan/stage4_mechanisms_20261130/paired_details.csv) · [Booth qualification](../results/split_or_rescan/stage4_booth_right_final_20261201/README.md) · [Development results and paired crops](STAGE5_DEVELOPMENT_RESULTS_20261206.md)

## Research decision

Report the intervention comparison and the negative selector result together. The archive supports localized word recovery, one exploratory reversal in which action won, and a measured limit on what selection could achieve in the final rooms. A claim of predictive superiority would require a frozen pre-action rule to beat the strongest eligible fixed policy on independent rooms. Formal Stage 5 remains incomplete and Stage 6 stays on hold. [Registered decision](../results/split_or_rescan/stage5_development_first_correction_20261206/batch_decision.json)
