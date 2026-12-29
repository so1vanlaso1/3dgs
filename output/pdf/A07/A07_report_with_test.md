# A07   |   Faster 3D Gaussian Splatting

Can a shorter training schedule improve detail and preserve image quality? A study of structural changes, perceptual supervision and training cost across nine Mip-NeRF 360 scenes.

## Abstract

A07 began as a test of whether regional recovery after densification could guide training. The most reliable gains came from a simpler recipe. We limited late structural edits, refined full images and added intermittent perceptual gradients. We tested the same 21,000-update recipe, C3, against the 30,000-update A06 control, A0, with matched scene, seed and GPU assignments.

On the nine seed-42 development scenes, C3 reduced mean training time by 47.1% and improved all three quality measures in every scene. Five of six additional scene-seed pairs also passed. The only miss was structural similarity on Bicycle at seed 44. Twelve further treatments failed to fix it.

## Primary comparison on development cameras

| Method | PSNR (dB) | SSIM | LPIPS | Time (s) | Gaussians |
| --- | --- | --- | --- | --- | --- |
| A0, clipped | 26.1312 | 0.801101 | 0.22619 | 571.87 | 1.135 M |
| C3, 21K | 26.3386 | 0.803493 | 0.22218 | 302.46 | 1.047 M |
| Change | +0.2074 | +0.002392 | -0.00401 | -269.41 | -87,441 |

Values are equal-scene means. Higher PSNR and SSIM and lower VGG LPIPS indicate better quality. The image scores use the Graphdeco PNG evaluator. Time includes inherited training and fitting-only calibration. The speed factor is the ratio of mean times. Timers exclude evaluation, checkpoint I/O and restaging the calibration cache.

> 4AD failed its selection rule. No candidate qualified for automatic official evaluation. The 1.89x result compares C3 with A0 on development cameras. It cannot establish a speed advantage over FastGS.

## Official test outcome

The fixed C3 recipe averaged 27.593 dB, 0.81694 SSIM and 0.22119 LPIPS across nine scenes. It exceeded base FastGS on all three means and trailed FastGS-Big on all three. Against local FastGS, C3 improved SSIM and LPIPS in every scene, using 2.79 times as many Gaussians on average. Page 12 gives the full comparison.

# Which comparisons are valid?

A07 uses two camera splits and two types of baseline. The distinction determines which performance claims the data support.

## Historical starting point on official views

| Source | PSNR (dB) | SSIM | LPIPS | Time (min) | Count |
| --- | --- | --- | --- | --- | --- |
| A06 archive | 27.4010 | 0.81596 | 0.22485 | 32.57 | 1.150 M |
| FastGS local | 27.4749 | 0.79743 | 0.26126 | 12.33 | 0.381 M |
| FastGS paper | 27.56 | 0.797 | 0.261 | 1.93 | 0.400 M |
| FastGS-Big paper | 27.93 | 0.820 | 0.216 | 3.58 | 1.150 M |

The first two rows cover nine scenes on a GTX 1660 SUPER with the same 246 targets. The archive and the synchronized FastGS run use different clocks. The published rows come from Table 1 of FastGS on an RTX 4090. Timing across those environments is descriptive only. The local FastGS-Big run reached a scored endpoint on Bonsai alone.

A06 gained 0.01853 SSIM and reduced LPIPS by 0.03642 relative to local FastGS, while trailing by 0.074 dB. This motivated a quality-first objective with a soft 2x training-speed target against A0.

## Camera separation and scoring

In ordered camera lists, every eighth image starting at index zero belongs to the official test. The development protocol reserves every eighth remaining camera for validation. The other cameras supply all fitting gradients, recovery signals and near-plane calibration. Development results informed the search.

The main comparison averages views within each scene, then gives each of the nine scenes equal weight. It uses 216 development views at seed 42. Bicycle and Garden at seeds 43, 44 and 45 form a separate repeat set of 129 view observations. These repeats cover only two scenes.

## Decision rule

For each scene and seed, require strictly better PSNR, SSIM and VGG LPIPS against each of three A0 readings. These are the native trainer, the trainer with a fitted near plane and the clipped PNG evaluation. Count a win only when all nine comparisons pass. Report 2x separately for 4AC and 4AD.

> The trainer and PNG pipelines have different score scales. The tables use PNG scores unless marked otherwise. The two SSIM failures on Bicycle measure the same views and are correlated.

# How the method changed

The project tested whether reducing structural disruption and spending computation on useful detail could shorten training without sacrificing generalization.

## 1   |   Test late edits from the same state

A Bonsai experiment forked a shared checkpoint just before 15K. Four arms used the same camera order and switched late opacity resets and growth independently. The table shows native scores at 30K on 32 development views.

| Arm | Resets | Growth | PSNR | SSIM | LPIPS | Gaussians |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | On | On | 31.4498 | 0.93615 | 0.26662 | 469,035 |
| A1 | Off | On | 31.4508 | 0.93484 | 0.26598 | 477,817 |
| A2 | On | Off | 31.0989 | 0.93285 | 0.27440 | 384,639 |
| A3 | Off | Off | 31.4971 | 0.93711 | 0.26524 | 457,543 |

With late resets disabled, disabling growth improved PSNR by 0.046 dB. With resets active it cost 0.351 dB. In 110 of 128 reset-affected patch observations, both RGB and gradient error had yet to recover together by the last sample at 90 updates. These results justified testing a quieter final phase.

## 2   |   Compare selective work with fixed sampling

The regional controller tracked error, learning progress and cost to choose growth, optimization or rest. The 3E Bonsai pilot compared balanced coverage with a fixed schedule. The balanced suffix saved 15.55 seconds, but lost 0.0077 dB and added 0.000118 LPIPS. Early eight-scene transfer produced zero strict joint wins.

## 3   |   Measure where computation goes

In the early Bonsai component profile at 15K, native absolute-gradient backward took 23.34 ms and an Adam copy took 9.38 ms. Attribution on a scored view took 57.71 ms. Scatter reduction lowered that part to 25.30 ms. Those are selected operations on one machine, so extrapolating them to a campaign would be misleading.

> The experiments shifted toward fewer edits, cached views and a stable full-frame refinement phase. Adaptive regional routing remained a hypothesis to test against simpler controls.

# The C3 training recipe

One schedule applies to all scenes. At 21K, C3 uses the averaged parameters and a near plane chosen from fitting images. The new structural corrections in 4AD are excluded.

## Timeline   /   optimizer updates

Formation. Cache fitting pixels, render full images and retain early absolute-gradient growth. Reset opacity at 3K and 6K. Switch to the fitted near plane at 9K and omit the 9K reset. The last scheduled population edit occurs at 11.9K.

Transition. At 12K, reassign up to 0.4% of rows through long-axis splitting paired with removal of weak donors. This keeps the population fixed. Begin feature supervision at 14K. From 15K onward, use the dual-range feature schedule and an RMS term.

## Refinement loss and gradient

> L = 0.65 L1 + 0.35 L_SSIM + 1.125 MSE + 0.20 sqrt(MSE + (4/255)^2)

The expression is the image loss in the last 6K updates. Every second update adds a VGG feature gradient from a patch. Feature calls alternate the original image range and an affine compression of clipped RGB into [0.5, 1]. The algorithm projects away the part opposing the RGB residual within each 8 by 8 block and scales the result to unit RMS. It adds this direction with gain 9 divided by the image element count.

The 21K recipe makes 3,500 feature calls in total. After 12K it averages pairs of higher-order spherical harmonic gradients before updating those parameters. Other groups update every step. The method uses a 64-step half-life for exponential averaging in refinement and tapers learning rates during the final 1,800 updates.

## Fitting-only decision at deployment

Compare the fitted near plane with 75% of its depth. For each of MSE and structural error, drop the most favorable camera gain and average the rest in dB. Use the shorter cutoff only if both remaining gains are positive. Room alone switched at seed 42, gaining 0.1854 PNG dB over the default C3 cutoff.

Implementation sources include quality_4o_engine.py, quality_4p_engine.py, quality_4r_engine.py, quality_4aa_engine.py, quality_4ab_engine.py and run_quality_4x.py.

# Where C3 improved reconstruction

All nine seed-42 scenes passed the quality tests. Treehill alone reached the advisory 2x speed target. Gains below are relative to clipped A0 on the same development views.

## Figure 1    |    PSNR gain in dB

Indoor scenes gained 0.302 dB on average. Outdoor scenes gained 0.132 dB. Room and Bonsai accounted for the largest improvements. Flowers had the narrowest LPIPS gain.

| Scene | Views | PSNR | SSIM | LPIPS | Gain dB | Time (s) | Speed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bicycle | 22 | 22.713 | 0.737284 | 0.22554 | +0.115 | 349.6 | 1.94x |
| Bonsai | 32 | 31.752 | 0.938817 | 0.20398 | +0.429 | 266.5 | 1.85x |
| Counter | 27 | 28.470 | 0.900520 | 0.20493 | +0.118 | 309.9 | 1.76x |
| Flowers | 19 | 21.398 | 0.662022 | 0.27603 | +0.137 | 298.7 | 1.92x |
| Garden | 21 | 27.083 | 0.855071 | 0.13881 | +0.074 | 290.7 | 1.87x |
| Kitchen | 31 | 31.408 | 0.928782 | 0.12458 | +0.201 | 352.9 | 1.80x |
| Room | 34 | 32.444 | 0.924212 | 0.20942 | +0.461 | 274.4 | 1.90x |
| Stump | 14 | 22.532 | 0.686640 | 0.28817 | +0.179 | 278.0 | 1.97x |
| Treehill | 16 | 19.249 | 0.598090 | 0.32816 | +0.154 | 301.4 | 2.02x |
| Mean | 216* | 26.339 | 0.803493 | 0.22218 | +0.207 | 302.5 | 1.89x |

* View count is a total. All 216 leave-one-view-out checks retained a quality win for the corresponding scene. Views share geometry and training data, so this sensitivity test does not measure independent replication.

> C3 averaged 308.6 FPS in the local 1080p render test versus 296.8 for A0. Mean reported C3 peak allocation was 2.93 GiB. The highest was 4.54 GiB. These figures apply to the measured development runs.

# What earned its computation?

Abbreviated screens used different subsets. The tables below keep coverage fixed within each comparison. Time includes the full inherited training path.

## 4AC   /   matched loss changes over four scenes

| Treatment | PSNR (dB) | SSIM | LPIPS | Time (s) |
| --- | --- | --- | --- | --- |
| Standard features | 25.683 | 0.798549 | 0.21082 | 301.35 |
| Dual range | 25.682 | 0.798498 | 0.21071 | 301.40 |
| Standard + RMS | 25.736 | 0.798343 | 0.21119 | 301.57 |
| Dual + RMS (C3) | 25.736 | 0.798299 | 0.21109 | 301.39 |
| No late features | 25.721 | 0.798058 | 0.21433 | 289.47 |
| Half feature rate | 25.729 | 0.798199 | 0.21252 | 295.51 |

On Bicycle, Bonsai, Garden and Flowers, adding RMS to dual-range features gained 0.05465 dB and cost 0.000199 SSIM. Removing the late features saved 11.92 seconds but worsened LPIPS by 0.00324 versus C3. Dual range alone changed PSNR very little relative to standard features.

## 4AC   /   full coverage at seed 42

| Treatment | PSNR (dB) | SSIM | LPIPS | Time (s) |
| --- | --- | --- | --- | --- |
| C3, 21K | 26.339 | 0.803493 | 0.22218 | 302.46 |
| Gated growth | 26.317 | 0.803516 | 0.22208 | 302.77 |
| SH every four steps | 26.335 | 0.803455 | 0.22228 | 298.88 |
| C3, 23K | 26.335 | 0.803552 | 0.22131 | 332.46 |

All four methods passed 9/9 and then 5/6 repeats. Extending C3 to 23K reduced LPIPS by 0.00087 at a cost of 30.0 seconds per scene. Gated growth lost 0.0213 dB. Less frequent color updates saved 1.2%. Concurrent processes were sampled in some alternatives, limiting small timing claims.

## Does adaptive allocation explain the gains?

On the two-scene screen, all nine routing variants had higher mean LPIPS than the sparse fixed control. None achieved the predefined advance. The 4AC routing signal compared recent error reduction for treated and untreated patches. Because patches share Gaussians, it cannot isolate a local causal benefit.

> The data support the complete C3 recipe against A0. They do not establish that recovery-based allocation is the source of the improvement or a novel contribution.

# One repeat changes the conclusion

The additional seeds reuse the same two scenes. The table reports C3 minus clipped A0. Positive PSNR and SSIM and negative LPIPS favor C3.

| Scene | Seed | Gain dB | SSIM change | LPIPS change | Speed | Quality |
| --- | --- | --- | --- | --- | --- | --- |
| Bicycle | 43 | +0.087 | +0.000588 | -0.00351 | 2.03x | Pass |
| Bicycle | 44 | +0.072 | -0.000312 | -0.00331 | 2.05x | Miss |
| Bicycle | 45 | +0.148 | +0.000948 | -0.00178 | 2.05x | Pass |
| Garden | 43 | +0.142 | +0.001970 | -0.00789 | 1.92x | Pass |
| Garden | 44 | +0.078 | +0.000506 | -0.00591 | 1.90x | Pass |
| Garden | 45 | +0.103 | +0.001395 | -0.00728 | 1.91x | Pass |

The repeat averages improved by 0.105 dB, 0.000849 SSIM and 0.00495 lower LPIPS. Bicycle 44 lost 0.000334 trainer SSIM and 0.000312 PNG SSIM against clipped A0. It improved all three native comparisons. Dropping any one of its 22 views still left C3 short.

## Figure 2    |    Bicycle 44, per-view PNG SSIM change

Views are ordered by change, from -0.005091 to +0.005850. The largest declines occurred on _DSC8734.JPG, _DSC8873.JPG and _DSC8745.JPG. The same three views led the losses for the closest 4AD treatment.

## A useful counterexample

The earlier Gain9 run passed Bicycle 44 by 0.000078 PNG SSIM. Its PSNR gain was 0.0406 dB and its LPIPS reduction was 0.00241. C3 improved both margins further and lost SSIM. The comparison involves several schedule and objective changes, so the data cannot identify a single cause.

> Selecting Gain9 for just this case after inspecting the results would leak development information into the reported rule. Keep C3 fixed and report the exception.

# 4AD   |   No treatment passed

Twelve methods each ran on Bicycle 44 and Flowers 42. They used 80,000 new updates across 24 continuations. No method advanced to confirmation. There were zero official updates.

## Change from clipped A0 on the two screening pairs

| Treatment | Bike dB | Bike SSIM | Bike LPIPS | Flowers SSIM | Flowers |
| --- | --- | --- | --- | --- | --- |
| release | +0.053 | -0.000097 | -0.00366 | +0.000742 | Pass |
| structure | +0.045 | -0.000244 | -0.00300 | +0.000838 | Pass |
| strong | +0.016 | -0.000170 | -0.00293 | +0.001005 | Pass |
| pyramid | +0.060 | -0.000710 | -0.00315 | +0.000500 | Pass |
| orthogonal | -3.198 | -0.019108 | +0.05195 | -0.018659 | Miss |
| persistent | -0.411 | -0.001821 | -0.00174 | -0.002486 | Miss |
| bridge | -0.435 | -0.001613 | -0.00185 | -0.002193 | Miss |
| early structure | +0.037 | -0.000267 | -0.00310 | +0.000871 | Pass |
| early bridge | -0.564 | -0.002020 | -0.00073 | -0.003037 | Miss |
| redistribute | -0.562 | -0.001934 | -0.00076 | -0.002972 | Miss |
| long structure | +0.037 | -0.000178 | -0.00403 | +0.001358 | Pass |
| long bridge | -0.502 | -0.001765 | -0.00156 | -0.002070 | Miss |

All score columns are signed PNG changes. The last column uses the full nine quality checks. Every Bicycle result failed. Neither fixed near-plane policy restored positive Bicycle PNG SSIM for any of the 12 methods.

## Why the screen stopped

Release removed the RMS term for the last 2K updates. It was closest on Bicycle, with +0.0528 dB and -0.00366 LPIPS. Its PNG SSIM still fell by 0.000097 and clipped trainer SSIM fell by 0.000119. Omitting one view at a time produced only three quality wins out of 22. Six treatments passed Flowers.

The orthogonal correction projected the SSIM gradient away from the RGB residual in 16 by 16 blocks. Its image-space constraint applies only to a first-order linearization. Shared 3D parameters and Adam can change the direction. Uniform projection lost more than 3 dB on both scenes. Weighting by persistent error reduced the damage but still lost PSNR.

> This is a completed negative screen. The selection rule worked as specified. More late loss-weight trials would add little evidence for the central claim.

# What the project establishes

The main contribution is a controlled account of the quality and compute trade-off in this implementation. The strongest evidence is the matched nine-scene comparison and the documented exception under replication.

## How the evidence accumulated

4J to 4Q   /   PNG replay exposed differences between metric pipelines. The 4O, 4P and 4Q schedules reached the runtime target on both pilots, while the joint quality requirement remained unmet.

4R to 4T   /   Seven of 18 arms cleared the 4R two-scene strict screen. None of the 4S candidates cleared all six repeat pairs. Four 4T arms, including Gain9, passed all six with PNG confirmation.

4U to 4Y   /   Indoor transfer prompted near-plane calibration. The 4X replay passed eight pairs. The nine-scene 4Y run reached 2.10x, with seven quality wins and six joint wins. Flowers missed LPIPS and Counter missed PSNR.

4Z to 4AB   /   No five-scene joint winner emerged in 4Z or 4AA. Both 4AB horizons passed quality on all five scenes once speed was advisory. Neither cleared 2x everywhere.

4AC and 4AD   /   The unified 4AC search produced 108 endpoints, 98 new, with 598,000 additional updates. Reusing 15K and 19K states let 4AD stop after its first 80,000 updates. The two campaigns spent 678,000 new updates in total, excluding their historical inputs.

## Limits and final measurement

Repeated use of development images makes the results exploratory. Only two scenes have extra seeds, and timing comes from separate training jobs on assigned GPUs. The archive contains scores and receipts. It cannot independently establish the visual cause of the Bicycle issue, remeasure GPU clocks or verify missing model tensors.

A separate descriptive benchmark uses one frozen C3 schedule, seed 42, on all nine scenes. Each scene starts from initialization on all non-test cameras. Its 21,000 updates give 189,000 total. All 246 official targets matched both archived baselines. The development decision stands.

## Where the gain came from

Against local FastGS, the five outdoor scenes gained 0.242 dB on average and reduced LPIPS by 0.06232. The four indoor scenes lost 0.037 dB on average despite a 0.265 dB gain over A06. Room was the only indoor PSNR win over FastGS. Bicycle gained the most overall (+0.632 dB) and Treehill lost the most (-0.326 dB).

> A claim of faster training than FastGS requires matching hardware and timing boundaries. Even a favorable quality comparison cannot establish that claim.

# Evidence and reproducibility

The accompanying data folder contains CSV tables and JSON records. Use the editable report, data and build script together to regenerate this document.

## Primary sources

1. FastGS, Training 3D Gaussian Splatting in 100 Seconds. Table 1 reports the published Mip-NeRF 360 means. Table 16 lists individual scenes. Version 2, arXiv 2511.04283.

https://arxiv.org/html/2511.04283v2#S5

2. Graphdeco Gaussian Splatting evaluator, revision 54c035f7834b564019656c3e3fcc3646292f727d. Graphdeco PSNR, SSIM and LPIPS with VGG use decoded 8-bit target and prediction images. The local archive supplies the exact reference image hashes and per-view scores.

3. Project source on the audit branch at 4512192661684d310036bdf24a59983e19881aae for the 4AD run. See docs/EXPERIMENT_LOG.md, docs/A07_4AC.md, docs/A07_4AD.md and the registered scripts. Archive checksums and entry counts appear in data/archive_index.csv.

## Data guide

Historical   /   stage1_fastgs_vs_archived_a06.csv and fastgs_official.csv provide the local reference. stage2_comparisons.csv, stage3e_quality.csv, profile_timings.csv and transfer_comparisons.csv cover early tests.

Main result   /   c3_pairs.csv gives 15 matched measurements, with A0 scores, timing, resource use and quality margins. paired_views.csv holds C3 and 4AD adaptive measurements and their clipped A0 differences.

Mechanisms   /   4ac_summary.json includes the four-scene loss controls, nine-scene finalists and repeat tests. 4ad_screen.csv holds the 24 new adaptive rows. The full comparisons include multiple policies on the same checkpoints.

Audit   /   The 21 review archives from 4J to 4AD passed CRC checks. The final audit replayed 324 comparisons from 4AC and 72 new comparisons from 4AD, including 984 new per-view observations across both fixed cutoffs. Reused controls are counted once.

> The compiled report distinguishes historical official data from development comparisons. The separate measurement follows on page 12.

# Matched camera examples

Middle official camera in each selected scene. The upper row shows the scene and the strip below enlarges the center three times. Labels give per-view PNG PSNR. The last column comes from the separate benchmark.

### Room   /   DSCF4819.JPG

Target

A06    30.18 dB

FastGS    30.18 dB

C3    30.70 dB

### Bonsai   /   DSCF5709.JPG

Target

A06    32.21 dB

FastGS    32.61 dB

C3    32.66 dB

### Bicycle   /   _DSC8776.JPG

Target

A06    26.47 dB

FastGS    25.86 dB

C3    26.52 dB

Source images share the same decoded target pixels. Examples illustrate appearance. Quantitative comparisons use the entire split.

# C3 on the official cameras

This separate benchmark leaves the development verdict unchanged. All 246 camera names and decoded target hashes match the archived local FastGS scores.

| Scene | PSNR | SSIM | LPIPS | Time (s) | FPS | Count M |
| --- | --- | --- | --- | --- | --- | --- |
| Bicycle | 25.436 | 0.775244 | 0.21297 | 331.4 | 214.4 | 1.911 |
| Garden | 27.383 | 0.854746 | 0.13799 | 287.8 | 282.0 | 1.137 |
| Room | 31.878 | 0.920451 | 0.21808 | 277.1 | 382.0 | 0.576 |
| Flowers | 21.651 | 0.614058 | 0.32347 | 297.3 | 290.3 | 1.288 |
| Treehill | 22.552 | 0.631475 | 0.33275 | 300.9 | 271.7 | 1.596 |
| Counter | 28.992 | 0.904803 | 0.20660 | 305.4 | 356.4 | 0.477 |
| Stump | 26.957 | 0.786348 | 0.22462 | 280.5 | 282.2 | 1.523 |
| Kitchen | 31.488 | 0.925184 | 0.13106 | 356.2 | 290.9 | 0.596 |
| Bonsai | 32.000 | 0.940157 | 0.20315 | 264.8 | 432.8 | 0.468 |

## Equal-scene means and signed changes

| Method | PSNR | SSIM | LPIPS |
| --- | --- | --- | --- |
| C3 | 27.59304 | 0.81694 | 0.22119 |
| C3 minus local FastGS | +0.11810 | +0.01951 | -0.04008 |
| C3 minus archived A06 | +0.19200 | +0.00098 | -0.00366 |
| C3 minus published FastGS | +0.03304 | +0.01994 | -0.03981 |
| C3 minus published Big | -0.33696 | -0.00306 | +0.00519 |

Positive PSNR and SSIM changes and negative LPIPS changes favor C3. The local reference shares the target pixels and scorer. Published values are rounded external references.

Mean method time was 5.00 min. Mean reported peak allocation was 3.18 GiB. The mean population was 1.064 million. See official_scenes.csv and official_pairs.csv for paired data.

## Decision

C3 improved PSNR on five of nine scenes against local FastGS and on all nine against A06. The registered initial targets were 27.65 dB, 0.820 SSIM and 0.218 LPIPS. C3 fell short by 0.057 dB, 0.00306 SSIM and 0.00319 LPIPS. All three target tiers remain unmet.

> One seed on two RTX A6000 workers, one GPU per scene. The local FastGS run used a GTX 1660 SUPER. The published timing used an RTX 4090. These results establish no speed ranking.
