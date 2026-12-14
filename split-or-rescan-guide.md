# Split or Rescan

## Stage checklist for the booth poster experiment

**Start here.** Use the two booth recordings for a retrospective development pilot. The first goal is one side-by-side image and one score table for a single line of the English **AN INTERACTIVE JOURNEY** poster. The comparison measures which interventions help under this setup. A better result after splitting can reflect the new parameterization and optimization trajectory as well as the extra local allocation.

**Current status, 30 November 2026.** The candidate photos are extracted and have preliminary pose estimates. Start with Stages 1–3. Launch A–E only after the local pose, replay and budget checks pass and the scoring protocol is frozen. Predictor development starts only if Stage 7 demonstrates repeatable action variation and useful headroom. No branch has been trained or scored.

The proposed research contribution is to estimate **which intervention will improve a specific detail before collecting more photos**, under shared model, capture and compute limits. STRinGS already covers text-aware refinement and OCR evaluation. Stage 9 and the [full protocol](plan-splitorrescan.md) cover the comparison and validation needed to claim a contribution. [STRinGS paper](https://openaccess.thecvf.com/content/WACV2026/html/Raundhal_STRinGS_Selective_Text_Refinement_in_Gaussian_Splatting_WACV_2026_paper.html)

## Stage 1 · Check the booth inputs

- [x] Extract and verify 12 native-resolution images from the second booth recording.
- [ ] Record the archive and selected image hashes from the candidate manifest. Open the contact sheet and confirm that the same English poster appears in the wide, targeted and scoring groups.
- [ ] Open frame 3376 at native resolution and inspect the line you might use for scoring.

Open PowerShell in VS Code. Run this from the Windows checkout.

```powershell
Set-Location -LiteralPath 'D:\gsplat\gsplat'
$pilotInput = 'results\split_or_rescan\archive_revisit_20261130'
$manifestPath = Join-Path $pilotInput 'candidate_manifest.json'
$posePath = Join-Path $pilotInput 'pose_screen.json'
$rgbCandidates = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$poseCandidates = Get-Content -LiteralPath $posePath -Raw | ConvertFrom-Json

$rgbCandidates.images |
    Select-Object frame, role, capture_seconds, visible_fraction_estimate |
    Format-Table -AutoSize

Invoke-Item -LiteralPath (Join-Path $pilotInput 'selected_views.jpg')
Invoke-Item -LiteralPath (Join-Path $pilotInput 'reference_details.jpg')
```

You should see 12 candidates in three groups of four.

| Role | Files and frame IDs | What to use them for |
|---|---|---|
| Initial walkthrough | `newscan.zip`, capture `e1cfcfffe4` | Select the wide RGB-D fit views. Use only those views to build the starting geometry, map and model. |
| Wide control | `710d9d02a3.zip` frames 0, 48, 80, 112 | Give Arm E extra RGB at a wide distance. |
| Targeted close-ups | `710d9d02a3.zip` frames 864, 912, 944, 976 | Give Arms C and D closer RGB of the poster. |
| Scoring candidates | `710d9d02a3.zip` frames 3248, 3296, 3376, 3440 | Start with 3376, the clearest. The first two have visible text blur. Recheck 3440 if you improve its pose. |

Open reference frame 3376 at native resolution.

```powershell
Invoke-Item -LiteralPath (Join-Path $pilotInput '710d9d02a3\selected\003376.png')
```

Optional. To inspect the archived A05-Abs baseline, run the existing launcher from the checkout in a separate terminal. Open the English poster preset in the viewer. Stop the server with **Ctrl+C** in that terminal. If you already have it running on port 8099, open the page directly.

```powershell
& '.\results\iphone_rescan_v2\A05_absgrad_quality_48k\live\launch-viewer.ps1'
```

Open the [local booth viewer](http://127.0.0.1:8099/) once the launcher is running.

**Expected outcome.** One verified input inventory for the booth pilot with the two archives, all 12 candidate frame IDs and one promising reference image. Continue when you can open that reference and identify the same poster across the groups.

## Stage 2 · Freeze the target and image groups

- [ ] Mark the target board or panel in the initial wide images using only the data available before a revisit. Save those masks for Gaussian selection and later policy features.
- [ ] Pick one line you can read unambiguously in frame 3376. Rotate the display if needed. The passage containing “History is no longer a collection of dry facts” is a starting candidate. Confirm the exact words and punctuation against the native photo.
- [ ] Mark a tight polygon around the chosen line. Record its vertices in the original **1920 × 1440 image coordinates**. The PNGs retain native raster orientation, even when the contact sheet is upright. Store the transcription, polygon, frame ID and source hash together.
- [ ] Mask the changed display-case area. The laptop and papers appear in Newscan but are absent in the other recording. Mark reflections, clipping and transient objects where they affect the supplemental views. Use the same rule for valid supplemental RGB pixels in C, D and E.
- [ ] Make a list of Newscan wide fit frame IDs using the [archived camera split](results/iphone_rescan_v2/splits/frame_split.json) as the candidate list. Screen the poster-visible views for subject size, distance and sharpness. Fix the wide selection rule and inspect the result before fitting. Newscan contains readable close-up footage of the poster.
- [ ] Record four data roles. Use initial observations for fitting, fusion, landmark mapping and intervention inputs. Use development observations for registration checks and tuning. Use supplemental observations only for their assigned intervention. Seal independent test observations for final scoring on new artifacts. Frame 3376 and previously examined frame 2277 belong to development. Keep the late-return frame pixels, scoring polygon and answer out of fitting, target allocation and policy features.
- [ ] Create the run folder and save the initial protocol.

Create a fresh run folder once you have a target. Keep the input archives and their preparation receipts in place.

```powershell
$runId = 'booth-poster-pilot-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$pilotRun = Join-Path 'results\split_or_rescan' $runId
New-Item -ItemType Directory -Path $pilotRun
```

Save a `protocol.json` in the run folder. The values below are a scaffold. Fill in the target, masks, selected wide IDs and accepted views as you qualify them.

```json
{
  "target": "AN INTERACTIVE JOURNEY poster",
  "study_role": "retrospective_development_pilot",
  "pre_action_target_masks": [],
  "reference_frame": 3376,
  "verified_text": null,
  "reference_polygon_native_xy": null,
  "initial_capture": "e1cfcfffe4",
  "initial_wide_fit_ids": [],
  "initial_development_ids": [2277],
  "secondary_capture": "710d9d02a3",
  "candidate_extra_wide_ids": [0, 48, 80, 112],
  "candidate_targeted_ids": [864, 912, 944, 976],
  "candidate_scoring_ids": [3248, 3296, 3376, 3440],
  "accepted_extra_wide_ids": [],
  "accepted_targeted_ids": [],
  "accepted_scoring_ids": [],
  "independent_test_observations": []
}
```

**Expected outcome.** A `protocol.json`, a fixed Newscan wide-fit list, initial-only target masks, supplemental validity masks and an annotated development crop with its exact transcription. Continue when the initial data alone can reproduce the target selection and the separate crop can reproduce scoring.

## Stage 3 · Qualify the photo poses

Inspect the preliminary pose results from the files you opened in Stage 1.

```powershell
$poseCandidates.matches |
    Select-Object frame, role, pnp_inliers, fit_median_px,
        @{Name = 'check_median_px'; Expression = { $_.check.median_px }} |
    Format-Table -AutoSize
```

The supplemental views had **3.80–7.01 pixels** of median error on disjoint features at **960 × 720**. Frame 3376 had **4.38 pixels** and frame 3440 had **21.39 pixels**. Doubling these residuals gives **7.60–14.02**, **8.76** and **42.78** pixels, respectively, in native coordinates. These are scaled whole-image residuals. Measure the actual error near the lettering for acceptance.

- [x] Generate preliminary pose estimates from Newscan RGB-D fit anchors.
- [ ] Build the registration map from the frozen Newscan wide fit frames. Use their RGB-D calibration and reliable depth around the board. The existing [alignment utilities](scripts/iphone_rescan_alignment.py) provide a starting point for RGB and depth association. Update the anchor list in the [archived pose-screen script](results/split_or_rescan/archive_revisit_20261130/screen_booth_poses.py) to use your wide fit subset.
- [ ] Estimate poses for the supplemental RGB using the shared board and stable background. Use the native intrinsics with native images, or rescale the intrinsics if you resize. Export the same world-to-camera convention for training and evaluation.
- [ ] Measure median character stroke width from several cross-stroke samples in sharp images. Use the training or scoring pixel scale of each view. Where direct measurement is unreliable, project the measured board-plane width into that view and record its uncertainty. Keep the samples and overlay.
- [ ] Overlay projected 3D points on local landmark correspondences held out from pose fitting. Save match count, spatial spread, median and 90th-percentile Euclidean error, and signed horizontal and vertical bias. Compute median and p90 error divided by median stroke width. Apply the same calculation to the training and scoring poses.
- [ ] Calibrate the acceptance rule before releasing the arms. Inject known pose offsets in development, measure their local displacement and effect on the rendered line, and freeze the maximum median, p90 and bias ratios plus minimum landmark support. For triage, median ratios below 0.25 are promising, 0.25 to below 0.5 need inspection, 0.5 to below 1 are high risk, and 1 or more calls for refinement or rejection. The bands are pilot proposals. If the stroke width or local error cannot be measured reliably, leave that pose unqualified.
- [ ] Accept the same number of targeted and extra-wide photos, starting at four per group. If one group has fewer usable frames, reduce both in the frozen selection order, provided each meets the minimum usable pass defined during development. Use 3376 for scoring after its local alignment passes. Record every rejected view and preserve the reference and valid-pixel mask before training.

**Expected outcome.** Pose overlays, an error report near the poster text, pose files for accepted images, and a reason for each rejection. Continue when you have at least one readable, aligned scoring view and equal usable photo counts in the two groups. If the letters drift across views, refine the poses or replace the affected frames.

## Stage 4 · Build the A05-Abs-Capped baseline

The existing [Newscan preparation script](scripts/prepare_newscan.py) shows how to decode and prepare the scan. The existing [iPhone A05-Abs trainer](scripts/iphone_rescan_a05.py) sets `cap_max=None` and its resume path expects the original training protocol. For this pilot, adapt those components in a dedicated experiment runner. The archived 48k render is an inspection baseline.

- [ ] **Wide-only data.** Build a prepared camera split, cache, TSDF and seed cloud from the frozen wide fit inputs. Record the frame IDs used for each stage. Use the same prepared data in every arm.
- [ ] **Capped configuration.** Use the existing scheduled cap in the [budget strategy](gsplat/strategy/budget.py). With the cap enabled, native selection uses its configured gradient, error and edge ranking weights. Record them, the initial population, the scheduled target and the hard cap. Record allocated and reserved peak VRAM. If memory forces a smaller resolution, rescale intrinsics and use that resolution for every arm.
- [ ] **Binding event.** Find a refinement event where the available split slots are positive and fewer than the eligible parents. Check that some eligible contributors to the target lie outside the native selection. If the cap never binds or native ranking already selects every eligible target parent, adjust the development setup and record the change.
- [ ] **Population ledger.** At the fork record before, duplicate, split, child, prune and after counts. Each binary split replaces a parent by two children, so `after = before + duplicates + splits - pruned`. Check conservation, event targets and the hard cap. Freeze the common fork pruning/reset policy. The simple pilot can skip fork pruning and resets and freeze subsequent topology, with that policy applied to A–E and documented in the replay.
- [ ] **Full checkpoint.** Save the native parameters, optimizer moments and buffers, strategy and visibility statistics, learning rates, step, camera order and cursor, and all active random number generator states. Use the same pre-event boundary in every arm and verify that the fork step happens exactly once. The [native replay experiment](scripts/run_a05_refinement_recovery.py) is a reference for capture and readback.
- [ ] **Replay.** Compare uninterrupted pilot continuation against a restored Arm A and repeat the restored run. Check event IDs, eligible and selected parents, operation and population counts, camera order, same-view renders and scores. Freeze a tolerance for kernel variation. These replays measure restoration and repeatability.

**Expected outcome.** One wide-only baseline with a binding split event, a hashed full pre-event checkpoint, a growth ledger and two matching standard replays. Continue when the replay has passed and all branches can start from that same snapshot.

## Stage 5 · Run the five matched branches

| Arm | Split allocation | Training RGB after the fork |
|---|---|---|
| A · Standard | Native A05-Abs-Capped ranking | Initial wide fit RGB |
| B · Split | Redirect some existing slots to eligible poster contributors | The same initial fit RGB as A |
| C · Close-ups | Native ranking | Initial fit RGB plus the accepted target close-ups |
| D · Both | Same redirection as B | The same RGB and schedule as C |
| E · Extra wide | Native ranking | Initial fit RGB plus an equal number of accepted extra-wide photos |

- [ ] Measure target responsibility `R_i` as Gaussian `i`'s visible compositing weight `T × alpha` inside the initial-view target masks divided by its weight across all valid pixels in those views. Use the same fixed views and contributor truncation for both sums and record the approximation. Rank previously unselected eligible parents by `R_i × g_i^Abs` using the saved absolute-gradient statistic. Freeze minimum contribution and responsibility, plus a deterministic tie-break. Record eligible and ineligible contributors and the native parents displaced by B and D.
- [ ] Set the pilot dose before opening the results. Use up to **25% of available split slots** and **1,000 continuation updates** as development starting values. Keep split mechanics, realized operation counts and population matched. Save renders just before and after the event and at shared intermediate and final steps.
- [ ] Use **fixed-compute substitution**. In supplemental slots, C and D replay accepted close-ups, E replays accepted wide photos, and A and B use predeclared initial-fit replacements. Match total updates, shared initial slots, supplemental update exposures and accepted supplemental counts. Log original-image exposures separately. A follow-up with fixed original-image exposure would add optimization work.
- [ ] Freeze Stage 6 before launching the branches. For each fixed photo package, record viewing angles and redundancy, focus and illumination, attempted and accepted images, valid pixels and target pixels. Record realized operations, population, time, peak VRAM and failures. Equal accepted image counts establish a photo-count control for the archived pilot.

**Expected outcome.** Five comparable branches with their schedules, intermediate renders and budget records. Continue when the records confirm the shared checkpoint, matched realized topology and updates, and matched photo counts and exposures in C/D/E. Keep failures in the ledger.

## Stage 6 · Freeze scoring and finish the pilot

- [ ] Freeze one camera and crop per view, output resolution, valid-pixel mask and any shared rectification using the source image and calibration. Render the pre-event model and all five arms with these settings and use their original projected locations for primary scoring.
- [ ] Freeze the OCR engine, version, language, preprocessing, crop dimensions and normalization. Save the raw OCR output, whole-line exact match and CER against the verified answer. Score the source crop as a readability check. If using human transcription, hide arm labels and the answer from the scorers and report it separately.
- [ ] Record local masked PSNR/SSIM and a stroke-edge error with fixed settings, alongside room and off-target quality on identical development views.
- [ ] Use higher-is-better `Q` for each contrast. On the CER scale, set `Q = −CER` and report gains in percentage points. Report split gains `B − A` and `D − C`, rescan gains `C − A` and `D − B`, targeting `C − E`, and interaction `D − B − C + A`. Interaction measures nonadditivity on that score scale. Note floor or ceiling effects.
- [ ] Save the crops, table, manifests, pose overlays, checkpoint hash and growth ledger together in the pilot run folder.

Use one row per arm and reference view. Repeat the rows for each seed.

| Arm | View | Exact transcription | CER | Masked error | Accepted supplemental photos | Split count | Final Gaussians | Seconds | Peak VRAM |
|---|---|---|---|---|---|---|---|---|---|
| A · Standard | 3376 if qualified | | | | 0 | | | | |
| B · Split | Same view | | | | 0 | | | | |
| C · Close-ups | Same view | | | | | | | | |
| D · Both | Same view | | | | | | | | |
| E · Extra wide | Same view | | | | | | | | |

**Expected outcome.** One side-by-side poster image and one five-arm score table with all six contrasts and a record of replay variation. A tie or unresolved difference is a valid feasibility result. The booth result describes intervention response on one selected development line. Replication across seeds and artifacts supplies scientific uncertainty in Stage 7.

## Stage 7 · Test mechanisms, repeat and decide whether prediction is worthwhile

- [ ] Build a small synthetic room with a planar board, known texture, geometry and camera poses. Include random character strings and fine lines or patterns. Run A–E across the four combinations below. Hold camera paths, scoring images, close-ups and global allowance fixed. Change initial observation sampling and local allocation independently and record achieved stroke width and Gaussian support.

| Condition | Initial observation quality | Initial target allocation |
|---|---|---|
| S1 | High | Restricted |
| S2 | Low | Generous |
| S3 | Low | Restricted |
| S4 | High | Generous |

- [ ] Add diagnostic Arm F, ordinary fixed-topology continuation, and Arm G, the same continuation with extra weight on the initial-view target loss. Both keep topology fixed at the fork. Match their updates and report their smaller populations. Add Arm H, random draws from B's eligible target pool with the same realized swap dose and displaced parents, to test the ranking against random selection.
- [ ] Vary pose error, blur and checkpoint age separately from the four conditions. Sweep a small set of split doses, continuation lengths and budget levels one factor at a time. Use the [full protocol](plan-splitorrescan.md) for the comparison settings.
- [ ] Repeat on distinct development artifacts with readable initial evidence and weak reconstructions, and with undersampled initial evidence. Start with three paired training seeds per condition. Summarize repeated views within each artifact, report paired effect sizes and use artifact-level variation to plan the final sample size and intervals.
- [ ] Use the measured arm gains per detail to estimate the best feasible action allocation under shared photo and Gaussian budgets.
- [ ] Compare that estimate against a coverage-first policy. Count ties, failed registrations and cases where actions hurt quality.
- [ ] Record whether the preferred action varies meaningfully across artifacts and whether the best measured allocation outperforms the simple rule by enough to matter.

**Expected outcome.** A synthetic response matrix, fixed-topology and ranking controls, and a replicated per-artifact gain table. Advance if useful action differences repeat, controlled evidence supports testing a diagnostic, and the constrained oracle shows meaningful headroom over the best simple development rule. Otherwise, complete the paired intervention study and write-up.

## Stage 8 · Train and freeze a decision rule

- [ ] Make one development record per detail and paired seed with signed gains for split, rescan and both over A.
- [ ] Predict gains with a simple rule or linear model. Test projected stroke width and Gaussian footprint across visible views, sharpness, coverage, residual history and pose confidence. Estimate every feature from pre-acquisition data, with an explicit fallback when stroke width is unknown.
- [ ] Choose the feasible action with the best predicted benefit under the shared Gaussian, capture and compute budgets. Include native continuation with zero incremental gain and intervention cost. Fit a distinct combined-action estimate only where paired data support it.
- [ ] Validate with artifact-grouped folds against simple allocation rules at matched budgets. Freeze the features, gain model, cost accounting, fallback and scoring rules before final evaluation.

**Expected outcome.** A versioned decision rule that takes the initial scan and checkpoint and recommends an action for each eligible detail. Its held-out development results and fallback behavior are documented.

## Stage 9 · Test on unseen artifacts and the whole room

- [ ] Capture new artifacts with an initial RGB-D walkthrough, timed targeted and wide RGB passes, and separate scoring photos. Record attempts, accepted images, retries, time and verified answers. Reserve whole artifacts for the final evaluation.
- [ ] Compare the frozen policy with coverage-first, residual-first, split-only, rescan-only and a feasible uncertainty-based comparator with the same inputs and budgets. Check STRinGS as a text-refinement comparator and STRinGS-360 as a retrospective external text benchmark if their inputs and budgets can be aligned. [STRinGS project and dataset](https://strings-official.github.io/)
- [ ] Score recognition on unseen artifacts, room-wide and off-target quality, runtime and failures. Include non-text details in the evaluation. Run the chosen updates jointly to measure displacement of split slots and harm to other details. Report paired artifact-level effects and intervals, with room grouping where the sample supports it.
- [ ] If claiming live operator guidance, run a prospective capture in which the frozen rule chooses before the operator takes the extra photos.

**Expected outcome.** An unseen-artifact results table with recognition, room preservation, costs and failure rates. Report a policy advantage only if the frozen rule beats the strongest matched baseline by the preset practical margin and meets the room-quality tolerance.

## Stage 10 · Deliver the museum demo and write-up

- [ ] Export comparable baseline and updated room models and verify that visitors can walk up to the exhibit and inspect it from several angles.
- [ ] Test the viewer on desktop and a physical phone. Record load time, navigation and rendering performance.
- [ ] Run a blinded recognition study if reporting what visitors can identify.
- [ ] Write up the matched experiments, decisions, strongest examples, failures and reproducibility details. Use the [full research protocol](plan-splitorrescan.md) for literature comparisons, synthetic controls and publication criteria.

**Expected outcome.** A viewable museum demo and a reproducible write-up. The paper can report a paired intervention study. Add a mechanism or policy claim when its corresponding controlled or independent evaluation supports it.

Record each completed step, failed check and decision in the [experiment log](docs/EXPERIMENT_LOG.md).
