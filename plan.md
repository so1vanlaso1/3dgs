# Split or Rescan? A research and implementation plan for a walkable 3D museum

**Research question.** Given a first walkthrough of a museum room, can we predict which artifact details need new close-up photographs and which can be recovered by assigning them more of an existing Gaussian budget? The practical test is whether a visitor can identify more verified details on previously unseen artifacts, for the same capture time and viewer model size.

**What we will build.** A scanner marks a detail in the first reconstruction, sees which objects to revisit, and takes a short guided close-up pass. A visitor opens the resulting room, walks to an exhibit, inspects the detail from different viewpoints, and returns to the room. Both views use the reconstructed scene. The initial prototype can use a desktop between capture passes. Measure that turnaround before claiming the advice is usable during a museum visit.

## 1. Establish the gap and reproduce the starting point

Make a comparison table from primary papers with columns for input available when making a decision, available actions, capture budget, model budget, evaluation unit and user outcome. Start with [STRinGS](https://openaccess.thecvf.com/content/WACV2026/papers/Raundhal_STRinGS_Selective_Text_Refinement_in_Gaussian_Splatting_WACV_2026_paper.pdf) for local refinement, [Bayesian 3DGS](https://arxiv.org/abs/2607.05522) for acquisition and adaptive complexity, and [museum artifact reconstruction](https://www.nature.com/articles/s40494-026-02330-z) for the application. Follow their citations and recent work on active reconstruction and multiscale capture. The candidate contribution is a feature-level choice between two interventions, validated by measuring both outcomes on the same feature. Establish which closest method can serve as a baseline before claiming novelty.

Open the archived tabletop bowl and booth using the [viewer setup notes](results/museum_9138b80cc3/README.md). Save a room view, an inspection view and the original photographs nearest that viewpoint. The prior bowl experiment changed depth initialization and the bowl stayed soft. Use it to validate navigation, marking and image export. It supplies no paired evidence for adding close-up RGB. The [experiment log](docs/EXPERIMENT_LOG.md) records the distinction.

**Deliverable:** a related-work table, a reproducible viewer walkthrough and one annotated example showing the same detail in source photos and renders.

## 2. Capture a pilot that can answer the question

Start with one display bay and two or three matte objects or replicas. Include a legible inscription and a non-text feature such as a painted motif. For each detail, record an independently verified answer and mark its region in several views. Keep lighting and object poses fixed.

| Capture | Purpose |
| --- | --- |
| Wide room walkthrough | Fit the first room model and compute all information available to the recommendation method. |
| Short close-up pass per object | Measure what targeted acquisition adds. Include overlapping approach views for registration. Record photos and seconds per pass. |
| Extra wide pass | Control for simply adding more photographs. Match the number of training images to the close-up treatment. |
| Independent room and inspection views | Score navigation views and artifact details. Reserve whole viewpoint sequences before training. |

Register each training pass against the wide capture. Inspect landmark alignment in the marked areas and report registration failures. Keep reference RGB out of initialization, training, feature extraction and recommendation. Use one frozen reference pose per scored image for all arms. Record image IDs, intrinsics, poses, artifact IDs, masks, capture times and split membership in a manifest. Treat neighboring video frames as repeated observations of an artifact.

**Exit criterion:** each pilot detail has a verified answer, registered training observations and usable independent inspection views. Record unresolved cases, including glare, blur and failed registration.

## 3. Measure which intervention works before building a predictor

Train the wide-only A05-Abs baseline and save a full checkpoint before a refinement event where eligible parents outnumber available split slots. Reuse the [A05 implementation](scripts/research_a05.py) and [budget strategy](gsplat/strategy/budget.py). Project marked regions into the fitting views, identify eligible Gaussians contributing to those pixels, and redirect a fixed share of the existing split slots to them. Log how many slots actually moved and whether any eligible Gaussian covered the feature.

| Arm | Training photographs | Allocation |
| --- | --- | --- |
| A | Wide | Ordinary A05-Abs |
| B | Wide | Prioritize the marked detail |
| C | Wide plus targeted close-ups | Ordinary A05-Abs |
| D | Wide plus targeted close-ups | Prioritize the marked detail |
| E | Wide plus extra wide images | Ordinary A05-Abs |

Fork all arms from the same checkpoint. Hold the continuation length, loss, Gaussian ceiling and export settings fixed. Match realized split counts for the allocation comparison. Reserve the same update slots for supplementary photographs in C and E. Repeat paired runs across seeds and record realized model bytes, training time and peak memory. Score identical held-out crops and room views for every arm. B versus A measures allocation, C versus E measures targeted capture, and D tests whether the two actions complement each other.

**Decision before expanding:** fix a practically meaningful detail gain and room-quality tolerance on development data before scoring held-out artifacts. At a fixed revisit quota, compute the best achievable allocation from measured outcomes and compare it with revisiting the objects with the fewest sharp views. Count ties, unresolved features and cases where both interventions help. If the best achievable choice offers little advantage over coverage alone, report that finding and stop predictor development. Two or three pilot objects establish feasibility only.

## 4. Build and test the recommendation

From the initial walkthrough alone, measure pixels across the feature, image sharpness, number of distinct sharp viewing directions, regional render error and eligible split support. Start with a simple rule or regularized regression predicting the improvement from a revisit over local refinement. Aggregate detail gains by object so one pass that covers several marks is charged once. Rank revisits by expected benefit per capture minute. Show the scanner an object thumbnail, marked region and requested approach.

Freeze the rule on development artifacts. Test on entirely separate artifacts and, where feasible, a separate display or room. Choose the final sample size from pilot variability across artifacts and the smallest worthwhile effect. Compare against coverage-only, residual-only, uniform revisit allocation and the closest reproducible acquisition method. Give every policy access to the same candidate passes, capture allowance and model budget. Run the selected passes together in the final room model to measure interactions between exhibits. Report decision latency as well as training and capture cost.

**Deliverable:** a plot of verified details recovered versus capture minutes for each policy, with uncertainty estimated across artifacts. The best choice computed after all outcomes are observed is an offline upper bound. Include failures and per-artifact differences alongside the average.

## 5. Build the visitor experience and evaluate the paper claim

Export each final room through the existing browser viewer pipeline. Add a saved room entrance pose, selectable exhibit locations, a close inspection pose with free orbit, and a return-to-room control. Use identical navigation and rendering settings across policies. Check real desktop and phone navigation, frame time near and far from exhibits, first-load time and compressed download size. Historical desktop touch emulation covers layout only.

Use the following endpoints and freeze the scoring rules before the final evaluation.

- **Primary visitor outcome:** blinded exact transcription or correct motif identification against the verified answer. Balance method assignment and viewing order so a participant cannot reuse an answer learned from another rendering of the same detail. Report uncertainty across artifacts and participants.
- **Image evidence:** masked inspection-view fidelity, side-by-side matched crops, and full-room held-out PSNR and LPIPS. Check the room regions that lost split slots. Treat legibility and visible appearance as the measured claims. A physical engraving-depth claim would require independent geometric measurements.
- **Cost:** capture minutes, added images, recommendation latency, training time, actual Gaussian count, export size and viewer performance on named hardware.

**Paper decision:** support the adaptive-method claim if the frozen policy improves detail recognition over simple alternatives on unseen artifacts at matched budgets and meets the declared room-quality tolerance. If a simple coverage rule performs equally well, report the paired intervention dataset, comparative result and conditions where a revisit helps. Assess publication strength against the literature and the breadth of the final evaluation.

## First work session

1. Open the archived bowl in the viewer and choose one visible feature with a verifiable reference.
2. Trace it back to the original photographs and check whether the archive contains genuinely distinct close-up, wide and evaluation sequences. List missing inputs.
3. Use those findings to prepare a one-bay capture sheet and freeze the split manifest. Capture missing passes on replicas if the museum is unavailable.
4. Produce the five-arm comparison for one feature before scaling to the pilot. The first milestone is one table of paired scores, one row of matched inspection crops and the associated room views.

Record commands, camera and artifact splits, checkpoints, budget decisions, failed runs, results and advancement decisions in [the experiment log](docs/EXPERIMENT_LOG.md). All experiments above are planned unless explicitly identified as archived work.
