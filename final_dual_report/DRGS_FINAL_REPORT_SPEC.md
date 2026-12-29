# DualRangeGS — Final report specification

**University project title**  
Improving 3D Gaussian Splatting with Polygon Mesh Extraction for Space Reconstruction and 3D Object Design

**Author** Nguyễn Vũ Long · **Supervisor** Nguyễn Tuấn Khôi · **Course** CO4029, HK261  
**Deliverable** An English university report of at most **65 physical PDF pages**, including the cover, preliminary pages, bibliography, appendices and any blanks. Aim for **62 pages**. This file plans the manuscript. Its supporting CSV files and image galleries belong in the electronic supplement.

## The central argument

Open with a practical question. From calibrated photographs of a room, can a designer obtain both convincing new views and a connected patch of surface that can be edited and reopened? Follow the Room coffee table from the opening illustration to the saved Blender edit. Answer the image and surface questions with separate measurements.

Present **DualRangeGS (DRGS)** as one method. Its contribution is the combination of early population formation, a fixed-count redistribution, and late full-image refinement guided by two feature input ranges. Attribute inherited techniques. Distinguish the proposed combination from established Gaussian rendering, perceptual features, TSDF fusion and Blender operations.

The benchmark supports a qualified result. DRGS improved the nine-scene mean of all four image metrics over base FastGS. FastGS trained faster, rendered faster and used smaller models. Against original Graphdeco 3DGS, DRGS needed much less charged time on the eligible subset and achieved mixed quality results. Both methods in the mesh study supported reproducible local edits. No reference surface was available to measure physical accuracy.

## Page plan

Use the existing [university report](../report/DualRangeGS/main.tex) and [sample template](../report/samplereport.tex) for formatting. Retain the cover details, institutional branding, A4 paper, 12 pt Times New Roman, 3 cm vertical and 2 cm horizontal margins, running elements and bibliography style. Confirm the submission date before printing. Use the template's numbered sections as chapters. Physical page numbers below include the cover regardless of printed numbering.

| Physical pages | Allocation | Pages | Purpose |
|---|---|---:|---|
| 1–6 | Front matter | 6 | Identify the project and summarize the measured answer |
| 7–10 | 1. Introduction | 4 | Define the problem, research questions and success criteria |
| 11–17 | 2. Background and related work | 7 | Explain how the representation, losses and surfaces work |
| 18–27 | 3. Proposed method — DualRangeGS | 10 | Specify the complete training and deployment procedure |
| 28–32 | 4. Experimental methodology | 5 | Establish comparability, clocks and evidence limits |
| 33–41 | 5. Reconstruction quality and computational cost | 9 | Compare the three trained methods and show failures |
| 42–45 | 6. Training behaviour and deployment analysis | 4 | Investigate observed mechanisms and the clipping decision |
| 46–54 | 7. Polygon mesh extraction and object design | 9 | Evaluate three scenes, two reconstruction methods and saved edits |
| 55–57 | 8. Conclusions and future work | 3 | Answer the questions, assess objectives and prioritize follow-up |
| 58–60 | References | 3 | Include all cited literature and software |
| 61–62 | Appendices A and B | 2 | Record the recipe and evidence map |
| 63–65 | Available only for overflow | 3 | Absorb required declarations, lists, references or float movement |

**Page arithmetic** — 6 preliminary + 51 chapter + 3 reference + 2 appendix pages = **62**. Leave the three spare pages unused unless required. Never create filler pages. If the PDF exceeds 65, remove duplicate plots, move secondary crops and long settings tables into the supplement, and combine short subsections. Keep all required university pages, primary results, losses and limitations. Avoid the old forced page break before every subsection.

## What the final return covers

Use [run_scope.json](evidence/run_scope.json), [task records](evidence/benchmark_runs.csv) and the [completion summary](evidence/benchmark_summary.json) to define what finished. The original registration describes a larger campaign. The reduced scope completed **33 of 33 tasks** at seed **42**, comprising **27 image endpoints** and **six mesh jobs**. Each mesh job has two clipping conditions. The twelve conditions are paired observations on six models. The three closeout parent models included for provenance do not expand the official comparison.

| Original item | Evidence in the final return | Placement and limit |
|---|---|---|
| B01 · Geometry and editing | DRGS and Graphdeco on Room, Kitchen and Bonsai. All 12 edit checks passed. | Chapter 7. Test consistency, topology and persistence. No FastGS mesh arm. |
| B02 · Base FastGS | Nine paired scenes for quality and five eligible for timing | Chapters 4–5. Use the actual local run. |
| B03 · Original 3DGS | Nine paired scenes for quality and five eligible for timing | Chapters 4–5. Label it Graphdeco 3DGS throughout. |
| B04 · Equal budgets and convergence | No scored common-budget trajectories or matched 21K control in scope | Replace with observed workload traces in Chapter 6. Reserve equal-budget tests for Chapter 8. |
| B05 · Perceptual metrics | LPIPS with VGG and AlexNet on the same RGB8 pairs | Chapters 4–5. Compare directions on each scene. |
| B06 · Component isolation | Nominal and deployed renderings of the same DRGS endpoint are available. No full component-removal series. | Chapter 6. Derive the clipping comparison from raw score records. Do not attribute the aggregate gain to a single component. |
| B07 · Repeated seeds | Zero new repeat pairs. The final official experiment uses seed 42 only. | Chapters 4 and 8. A new multi-seed conclusion is unavailable. |

**Replace these older manuscript claims.** Use 27.589880 dB for this run in place of the older 27.593039 dB. The earlier 1.89× speed ratio concerns a modified project baseline on development cameras. It has no place in the official timing table. The old statement that DRGS mesh integration is pending is obsolete. The new geometry experiment used separately fitted DRGS models with the frozen recipe. There is no nine-scene local FastGS-Big comparison in this return.

## Front matter · pp. 1–6

- **p. 1** — Preserve the institutional cover, project title, author, supervisor and course details. Retain any mandatory signed declaration in the prescribed position.
- **p. 2** — Write a 180–230 word abstract last, followed by keywords and brief acknowledgements if space permits. Cover the problem, 21K method, nine-scene quality, five-scene cost, mesh outcome and single-seed limitation. Name both baselines. Include one adverse result.
- **pp. 3–4** — Contents through second-level headings. Keep chapter names identical to the body.
- **pp. 5–6** — Lists of figures and tables, then a short notation key if space permits. Define other terms on first use.

Suggested abstract result sentence — “Across nine Mip-NeRF 360 scenes at seed 42, DualRangeGS improved mean PSNR by 0.103 dB over base FastGS and reduced both perceptual distances in every scene. On the five scenes with eligible timing measurements, it took 29.7% longer than FastGS and achieved a 5.47× speedup over Graphdeco 3DGS.” Follow with the geometry result and its limits.

## Chapter 1 — Introduction · pp. 7–10

### 1.1 Motivation and problem · p. 7

Show the first test photograph, a synthesized view and the Room mesh edit. Explain why view-dependent color is useful for navigation and why a modeling tool needs explicit vertices and faces. Distinguish fitting cost, image fidelity and editability. Label the mesh as coming from a separate fit of the same recipe.

### 1.2 Research questions and measurements · p. 8

| Question | Measurement | Answer in |
|---|---|---|
| RQ1. How does the complete method compare with both baselines for unseen camera views within each fit? | Scene means, paired differences and win counts for PSNR, SSIM and both LPIPS variants | §§5.1–5.3 |
| RQ2. What computation and storage does this quality require? | Matched charged time, worker time, FPS, Gaussian count, model bytes and peak memory | §§5.4–5.5 |
| RQ3. How does the population evolve, and what changes when the fitted deployment rule selects a different near plane? | Recorded counts and optimizer steps, decision scores and paired renders of identical weights | §§6.1–6.3 |
| RQ4. Can the learned scenes support local polygon edits that survive saving and reopening? | Depth agreement, topology, coverage and displacement checks on three scenes | §§7.4–7.8 |

### 1.3 Objectives and contributions · p. 9

State the original quality and efficiency ambitions before discussing outcomes. Keep the advisory 2× goal tied to its original project comparator. Define a higher score for PSNR and SSIM and a lower distance for LPIPS. Explain the three contributions in sequence — the unified schedule, the dual-range image-gradient intervention and the measured route from a fitted Gaussian scene to a saved edit. Avoid claims of priority or isolated causal benefit.

### 1.4 Scope and report organization · p. 10

Draw a single diagram from photographs, calibrated poses and sparse points to DRGS. Branch to official RGB evaluation and, separately, fitting-camera depth, surface fusion, cleanup and Blender. Label the two model sources. Define the limits of a static-scene, single-dataset, single-seed study. Mention historical exposure of the official cameras during development. End with a short reading guide.

## Chapter 2 — Background and related work · pp. 11–17

### 2.1 Calibrated multi-view reconstruction · p. 11

Explain structure from motion, sparse observations, intrinsics, extrinsics and the world-to-camera convention. Work through one projected point. Define camera-axis depth and explain why raw scene units differ from normalized coordinates. Use one camera-frustum diagram.

### 2.2 Gaussian representation and projection · pp. 12–13

Introduce center, rotation, positive scale, opacity and spherical harmonic coefficients. Derive the covariance from rotation and scale, then its first-order projection through the camera Jacobian. Illustrate a 3D ellipsoid and its 2D footprint. Explain depth sorting, transmittance, alpha compositing and gradients. Reuse the compositing weights in §7.2.

### 2.3 Optimization and capacity · p. 14

Explain initialization, photometric loss, structural loss, Adam, density control, splitting, pruning and opacity resets. Explain why newly changed rows need consistent optimizer history. Distinguish the work of adding rows from optimizing a fixed population.

### 2.4 Perceptual supervision and evaluation · p. 15

Contrast pixel fidelity, local structural similarity and learned feature distance. Separate the shallow frozen VGG16 network used for training from the two calibrated LPIPS evaluators. Explain why two perceptual backbones may rank the same images differently.

### 2.5 From depth to editable surfaces · p. 16

Explain why expected depth can mix surfaces. Introduce signed distance, truncation, integration, zero-level extraction, simplification and boundary edges. Show why successful ray hits, closed topology and physical accuracy are different properties.

### 2.6 Related work and design choice · p. 17

Use a compact literature matrix with source, problem, mechanism, remaining limitation and DRGS response. Cover original 3DGS, absolute-gradient or long-axis density control, accelerated training including FastGS, feature-space supervision and Gaussian-to-surface reconstruction. Compare at least three alternatives — reducing population, shortening optimization and reallocating capacity before refinement. Explain why DRGS combines the latter two while retaining full-image supervision. Verify references against primary papers and the [existing bibliography](../report/DualRangeGS/sources.tex). Cite the dataset, evaluation tools and geometry algorithms. Keep published results outside the local benchmark table.

## Chapter 3 — Proposed method — DualRangeGS · pp. 18–27

Describe one execution path. Introduce each design choice with its motivation, equation or pseudocode, actual setting and expected trade-off. Put measurements in Chapters 5–7. A07 and internal experiment names belong only in the source map.

### 3.1 Schedule overview · p. 18

Use zero-based training indices throughout the timeline. The exported state follows 21,000 completed updates. Mark events on separate tracks for density, visibility, optimizer, supervision and parameter averaging.

| Indices or event | Operation |
|---|---|
| 0–11,999 | Full-frame formation. Regular density events at 600, 700, …, 11,900. Opacity resets at 3,000 and 6,000. |
| 601 onward | Triton Adam follows ordinary initialization. Check selected updates against the fused reference. |
| 9,000 | Switch from near 0.01 to the fitted cutoff. Skip the 9,000 reset. |
| 12,000 | Redistribute once at fixed count, then pair higher-order appearance updates. |
| 12,000–13,999 | Refine under the revised full-image objective. |
| 14,000–14,999 | Add standard-range feature guidance every second update. |
| 15,000–20,999 | Alternate feature ranges on successive feature calls and add the smoothed RMS term. |
| Last 1,800 updates | Taper learning rates. Export the averaged state and calibrate its deployment cutoff. |

### 3.2 Population formation · pp. 19–20

Explain sparse initialization, full-frame residual observations, absolute projected gradients, eligibility, contribution-aware ranking, population targets, recycling and pruning. Report the absolute-gradient threshold 0.0008. Use the actual growth log to distinguish rows created, recycled, pruned and retained. Do not imply continuous late growth.

Draw one long-axis split. For the configured distance parameter d = 0.45, offset each child by ±3d times the largest standard deviation along the rotated principal axis. Multiply that axis by 1−d and the remaining scales by √(1−d²). Multiply activated opacity by 0.6. Explain which attributes are copied and how replaced rows receive fresh moment entries. Attribute the inherited split.

### 3.3 Fixed-count redistribution · p. 21

Show the final evidence window after the 11,900 event. Rank supported parents by mean gradient times the square root of mean error. Require maturity of at least 500 steps and evidence from at least two score observations. Select mature, low-coverage donors with enough views, weak gradients and no high-error flags. Limit moves to the minimum of eligible parents, donors and ⌊0.004N⌋. Illustrate how replacing one parent and one donor with two children preserves N, survivor identities and global optimizer clocks.

### 3.4 Computational choices · p. 22

Explain caching fitting images and cameras, optimizer initialization and Triton updates. After 12K, accumulate and average higher-order spherical harmonic gradients in pairs, multiplying their learning rate by √2. Other groups continue every update. Describe the 1.6 multiplier for scale, quaternion and opacity rates. Explain the expected savings and memory cost. Keep benchmark speed claims at the whole-method level.

### 3.5 Full-image objective · p. 23

Let A denote mean absolute RGB error, S the implemented structural loss and M mean squared RGB error, with target RGB in [0,1]. Write the three scalar objectives separately.

| Training indices | Scalar loss |
|---|---|
| 0–11,999 | 0.80 A + 0.20 S |
| 12,000–14,999 | 0.65 A + 0.35 S + 1.125 M |
| 15,000–20,999 | 0.65 A + 0.35 S + 1.125 M + 0.20 √(M + (4/255)²) |

Specify the SSIM reduction and the role of the smoothing constant. The next two sections describe a separate addition to the image gradient.

### 3.6 Dual-range feature guidance · p. 24

Diagram a deterministic patch of up to 384 × 384 pixels aligned to eight. Compare the identity range with the compressed range 0.5 + 0.5 clip(x, 0, 1). Apply the corresponding transform to both prediction and target, then ImageNet normalization. Use frozen VGG16 convolutions at indices 0, 2, 5 and 7, ReLU, pooling before the third convolution and the summed mean absolute differences after convolutions two and four. Describe BF16 convolutions and FP32 reductions. Differentiate with respect to the detached feature input. Explain how this differs from differentiating a weighted feature loss through every transform.

### 3.7 Gradient conflict and normalization · p. 25

For each 8 × 8 RGB block let r be the original prediction minus the target and g the feature gradient. Use angle brackets for the mean over all block entries.

$$
q=g-\frac{\min(0,\langle gr\rangle)}{\max(\langle r^2\rangle,10^{-16})}r,
\qquad
\Delta=\frac{9}{N_{RGB}}\frac{q}{\sqrt{\max(\langle q^2\rangle,10^{-20})}}.
$$

Add Δ only to the patch in the full-image gradient. Here N counts all frame RGB scalars. Distinguish block normalization from the scalar RMS penalty. Show a two-dimensional example with r = (1,0) and g = (−2,1). Explain why the first-order image-space calculation cannot guarantee improvement after a finite parameter update.

### 3.8 Visibility and deployment calibration · p. 26

Distinguish the initial cutoff, the fitted training cutoff and the deployment choice. Take half the median of the per-fitting-camera first percentiles of positive finite sparse depths, using cameras with at least 64 valid observations. Explain the track-count and validity guards. Compare the fitted cutoff and 0.75 times that value on the designated fitting views using MSE and an 8 × 8 local residual-variance criterion. For each criterion compute the per-view log gain in dB and drop its most favorable view. Select the shorter cutoff only when both remaining means are positive. Keep the test-time effects in §6.3.

### 3.9 Export and complete algorithm · p. 27

Give one pseudocode block covering camera selection, rendering, objective, optional feature correction, update, scheduled row changes, averaging, export and calibration. Explain averaging from the later formation period, refreshes at density events, survivor handling at redistribution, eight-update cadence and 64-update refinement half-life. Include the late cosine taper. Identify the 21K exponential moving average (EMA) as the evaluated state. Link Appendix A for the exact source paths.

## Chapter 4 — Experimental methodology · pp. 28–32

### 4.1 Experimental design · p. 28

Show the evidence flow from nine scenes to three image endpoints per scene, then a separate path from three scenes and two methods to six mesh jobs and twelve clipping conditions. The unit of analysis is the scene. A scored image, a model and a seed are different units. Specify the four research questions and the relevant comparisons once.

### 4.2 Dataset, cameras and partitions · p. 29

Describe the prepared Mip-NeRF 360 images and calibrated sparse reconstructions. Use every eighth image in the ordered manifest starting at index zero for the official test set. Fit on all remaining cameras. State explicitly that official views had been seen in earlier project development. They were excluded from these fits and their deployment calibration. The experiment is descriptive.

| Scene | Setting | Fit | Test | Eligible paired timing |
|---|---|---:|---:|---|
| Room | Indoor | 272 | 39 | No |
| Kitchen | Indoor | 244 | 35 | Yes |
| Bonsai | Indoor | 255 | 37 | Yes |
| Counter | Indoor | 210 | 30 | Yes |
| Bicycle | Outdoor | 169 | 25 | No |
| Flowers | Outdoor | 151 | 22 | Yes |
| Garden | Outdoor | 161 | 24 | Yes |
| Stump | Outdoor | 109 | 16 | No |
| Treehill | Outdoor | 123 | 18 | No |
| **Total** | **9 scenes** | **1,694** | **246** | **5 scenes** |

Use [official_split.csv](evidence/official_split.csv) derived from the actual official manifests. The ZIP's prebuilt scene table separates a development subset out of training. For example, the official Room fit used 272 cameras, including the 34 previously set aside for development.

### 4.3 Methods and hardware · p. 30

Compare DRGS 21K calibrated EMA, base FastGS using its scene-specific recipe, and original Graphdeco 3DGS using the default optimizer. Both upstream trainers used their native 30,000-iteration schedules, including the final iteration without an optimizer step. Keep method-specific camera order, initialization, optimizer and renderer differences explicit. Common targets and GPU assignments allow end-to-end method comparisons. They do not isolate the effect of update count.

Record Linux, Python 3.13.13, PyTorch 2.9.1+cu128 and two NVIDIA RTX A6000 devices. Explain that two independent workers handled different scenes. All methods for one scene used the same assigned GPU. Include source pins and the renderer build compatibility changes in Appendix B.

### 4.4 Image evaluation and aggregation · p. 31

Use the stored reference-left, prediction-right RGB8 PNG pairs at the prepared view dimensions. Match scene, filename, dimensions and decoded target hash across methods. Divide RGB8 by 255 for the common evaluator. Define PSNR with peak value 1, SSIM and LPIPS v0.1 with VGG and AlexNet. Use the four common score columns. Keep any floating-point trainer metrics separate.

Calculate each metric per view, take the arithmetic mean within each scene, then average the nine scene means equally. There are 246 common target views and 738 method-view records. Define Δ = DRGS − comparator. Positive PSNR and SSIM and negative LPIPS favor DRGS. Report scene-level win counts and losses. Avoid significance claims, seed uncertainty estimates, or treating the 738 records as independent replications.

### 4.5 Timing, resources and validity · p. 32

Define the clocks before the results. The recorded DRGS training clock includes fitted-band setup and the initial cache transfer. Add measured deployment calibration to obtain charged seconds. The upstream methods use their recorded native loop times. Explain decode, preparation, initialization, checkpoint and warm-up differences. Report fit-plus-score worker wall time separately. DRGS scoring also includes the nominal condition. Worker time does not measure time to a single rendered frame.

A valid pair requires the same scene, device, seed, protocol, dataset and targets plus fit telemetry showing the worker as the sole visible compute process for both methods at every sample. Restrict comparative timing and FPS to the five eligible scenes. Room, Bicycle, Stump and Treehill had concurrent work in at least one fit. All five eligible scenes ran on the same physical A6000, UUID prefix 5183d181. Describe the sampling limitation and the unbalanced scene mix. No claims about the full nine-scene speed ratio.

## Chapter 5 — Reconstruction quality and computational cost · pp. 33–41

### 5.1 Main image results · p. 33

Lead with the following table. Values are equal-weight scene means at seed 42, computed from [per-view scores](evidence/benchmark_per_view.csv) and reconciled with [per-scene](evidence/benchmark_per_scene.csv) and [aggregate](evidence/benchmark_aggregate.csv) records. Round only after aggregation.

| Method | Endpoint | PSNR ↑ dB | SSIM ↑ | LPIPS VGG ↓ | LPIPS Alex ↓ |
|---|---|---:|---:|---:|---:|
| Graphdeco 3DGS | 30K | 27.52687 | 0.816354 | **0.214691** | 0.134045 |
| FastGS base | 30K | 27.48699 | 0.797589 | 0.260903 | 0.173564 |
| DualRangeGS | 21K | **27.58988** | **0.816765** | 0.221363 | **0.133309** |

DRGS has the highest mean PSNR and SSIM and lowest AlexNet distance. Graphdeco has the lowest VGG distance. Give the small margins over Graphdeco in absolute units. Avoid inferring statistical significance from the ranking.

### 5.2 Scene differences and indoor performance · pp. 34–35

Use a nine-row table of per-method PSNR and a zero-centered plot of paired changes with clear metric directions. Draw from [paired results](evidence/benchmark_paired.csv) and [statistics](evidence/benchmark_statistics.csv). Keep all losses visible.

| Comparator | Δ PSNR | Δ SSIM | Δ VGG | Δ Alex | Favorable scene counts in metric order |
|---|---:|---:|---:|---:|---|
| FastGS | +0.102886 | +0.019176 | −0.039541 | −0.040255 | 5, 9, 9, 9 of 9 |
| Graphdeco | +0.063008 | +0.000411 | +0.006671 | −0.000736 | 5, 4, 2, 4 of 9 |

Explain where the FastGS mean comes from. DRGS gained **0.23356 dB outdoors** across five scenes and lost **0.06046 dB indoors** across four. Room was the sole indoor PSNR gain (+0.24476 dB). Kitchen (−0.20817), Bonsai (−0.17844) and Counter (−0.09998) remain priorities. Bicycle gained 0.62627 dB. Treehill lost 0.29541 dB while improving both LPIPS scores. Label the indoor/outdoor analysis descriptive.

### 5.3 Agreement across perceptual backbones · p. 36

Use a scatter plot with Δ VGG and Δ Alex axes, zero lines and one symbol per scene per comparator. DRGS reduced both distances in all nine scenes against FastGS. Against Graphdeco, both improved only in Room and Flowers. On Bicycle and Treehill, AlexNet favored DRGS and VGG favored Graphdeco. Discuss the very small VGG margin in Room. Distinguish these numeric rankings from a human preference study.

### 5.4 Matched cost and rendering speed · pp. 37–38

Use [timing_five.csv](evidence/timing_five.csv) and [timing records](evidence/benchmark_timing.csv). List Bonsai, Counter, Flowers, Garden and Kitchen in the caption. Plot the five per-scene charged times beside the summary. Keep raw nine-scene values in the supplement.

| Method | Training s | Calibration s | Charged s | Fit + score wall s | Native-view FPS | Time ÷ DRGS time |
|---|---:|---:|---:|---:|---:|---:|
| Graphdeco 3DGS | 1,662.19 | — | 1,662.19 | 1,701.25 | 115.34 | 5.468× |
| FastGS | 234.34 | — | 234.34 | 263.66 | 717.15 | 0.771× |
| DRGS | 303.33 | 0.65 | 303.98 | 343.85 | 371.14 | 1.000× |

The final column divides summed charged seconds for each method by summed DRGS seconds over the identical subset. DRGS took **69.64 s more per scene** than FastGS, or **29.7% longer** relative to FastGS. It saved **1,358.20 s per scene** against Graphdeco, a **5.47×** speedup. Report the direction in words. A ratio below one in the FastGS row means FastGS was quicker.

Define FPS as three timed passes of the ordered native-size cameras after warm-up. Keep FPS distinct from fitting throughput. If plotting quality versus charged time, recompute quality over exactly these five scenes. Avoid pairing nine-scene quality with five-scene time in one point.

### 5.5 Population, storage and memory · p. 39

Show nine-scene arithmetic means from the [resource records](evidence/benchmark_resources.csv). Define MiB as bytes divided by 2²⁰ and GiB as bytes divided by 2³⁰. Report measured serialized checkpoint size and distinguish allocator counters from system memory.

| Method | Gaussians, M | Model, MiB | Peak allocated, GiB | Peak reserved, GiB |
|---|---:|---:|---:|---:|
| Graphdeco 3DGS | 2.733 | 615.15 | 8.84 | 12.10 |
| FastGS | 0.382 | 86.01 | 4.27 | 6.15 |
| DRGS | 1.064 | 239.44 | 3.14 | 20.98 |

DRGS used about 2.78 times the Gaussian count of FastGS and 39% of Graphdeco's count. Its lower average peak allocation coexisted with the highest reserved memory. Report Bicycle's approximately 44.6 GiB reserved peak as a practical deployment constraint for training. Do not infer minimum required VRAM or general memory superiority.

### 5.6 Visual evidence and adverse cases · pp. 40–41

Use a fixed camera rule for the representative gallery and a separately labeled rule for a difficult case. Each panel should show reference, Graphdeco, FastGS and DRGS in the same order and crop. Use the [view differences](evidence/benchmark_view_differences.csv) for the displayed camera's numbers.

- **p. 40** — Show the middle ordered cameras for [Room, DSCF4819.JPG](figures/14_15_room.png) and [Bicycle, _DSC8776.JPG](figures/14_15_bicycle.png). Inspect edges and small textures at identical magnification. Include the [Bicycle center crop](figures/14_15_bicycle_crop.png) if legible.
- **p. 41** — Pair [Bonsai, DSCF5709.JPG](figures/14_15_bonsai_crop.png) with the [Treehill stress case, _DSC8954.JPG](figures/16_min_psnr_delta_treehill_crop.png). The Treehill camera was selected by the lowest DRGS minus FastGS full-view PSNR in that scene, **−1.06407 dB**. The score refers to the entire view. Do not present a worst-case crop as typical.

Close with the practical choice. FastGS offers speed and compactness. DRGS offers higher average image scores than FastGS at additional cost. Graphdeco retains the strongest mean VGG score.

## Chapter 6 — Training behaviour and deployment analysis · pp. 42–45

This chapter replaces the planned ablation chapter. Separate observations of the training process from comparisons that hold model weights fixed.

### 6.1 Population and work over time · p. 42

Plot Gaussian count against completed updates using [189 recorded blocks](evidence/drgs_blocks.csv), 21 per scene. Label 12K. All nine counts are unchanged at the recorded boundaries from 12K through 21K. Contrast Room's 575,554 with Bicycle's 1,907,220. Include the number redistributed in each example, 2,302 and 7,628 respectively. Block duration or count cannot stand in for an intermediate PSNR curve.

### 6.2 Optimizer and guidance activity · p. 43

Use [training diagnostics](evidence/drgs_diagnostics.csv) and the official fit logs. Each scene recorded 3,500 feature calls. Higher-order SH recorded 16,500 optimizer steps versus 21,000 for other groups. The mean recorded fraction of conflicting blocks across scenes was about 0.754%. Define the denominator as sampled feature blocks before projection. Avoid estimating the quality gain from that fraction. External optimizer samples are unavailable for a paired kernel-level comparison.

### 6.3 Same-checkpoint clipping analysis · p. 44

Use the official DRGS score records for both nominal and deployment conditions. The primary summary omits nominal rows. Match EMA hash, camera order and target hashes within each scene. Label this a secondary rendering analysis. Only **Room** selected 0.75 times its nominal cutoff. Its normalized near plane moved from 0.423429 to 0.317572. All other scenes retained their nominal cutoffs and recorded zero score differences.

| Room, deployed minus nominal | PSNR dB | SSIM | LPIPS VGG | LPIPS Alex |
|---|---:|---:|---:|---:|
| Same EMA, 39 views | +0.076219 | +0.000217 | −0.000496 | −0.000516 |

Explain the fitting-view decision before showing the test outcomes. The eight unchanged cases do not establish how the unselected alternative would have performed. No conclusion about removing training-time calibration follows from this comparison.

### 6.4 What the evidence leaves unresolved · p. 45

Summarize three competing explanations for quality differences — final population, schedule and perceptual guidance. The external methods differ on several dimensions. Isolating their effects requires controlled forks. No equal-update winner, equal-time convergence advantage, independent VGG/RMS contribution or multi-seed robustness claim follows from this return.

If the project rubric requires development history, use one short, clearly separated paragraph. The historical summary records 14 of 15 quality passes with a Bicycle seed-44 exception and a 1.8907× ratio against the modified project baseline. Keep those figures out of the official aggregate. Preserve the earlier failed criterion. Do not turn that history into a new seed analysis.

## Chapter 7 — Polygon mesh extraction and object design · pp. 46–54

### 7.1 Application and checkpoint provenance · p. 46

Return to the Room coffee table. Show two parallel rows for DRGS and Graphdeco, each leading from a trained model to expected depth, TSDF, a cleaned mesh and a local edit. Use [mesh_sources.csv](evidence/mesh_sources.csv) to identify each parent. No additional training occurred within a mesh job.

| Scene | DRGS image model, rows | DRGS mesh parent, rows | Edit region |
|---|---:|---:|---|
| Room | 575,554 | 576,207 | Coffee table |
| Kitchen | 597,572 | 596,317 | Toy bulldozer |
| Bonsai | 479,414 | 467,530 | Planter |

The DRGS mesh inputs came from the separate **closeout** fits. Their checkpoint hashes differ from the official image endpoints even though the fitting partitions, seed and method agree. Graphdeco used its official image endpoints directly. Describe this as a demonstration of the frozen DRGS workflow. Avoid linking an official image score to a particular mesh as if both came from identical weights.

### 7.2 Expected depth and coordinate alignment · p. 47

Define expected camera-axis depth as the alpha-compositing-weighted depth sum divided by accumulated weight, with a guard for empty pixels. Explain mixture bias at occlusions, semi-transparent features and thin surfaces. Use the same 64 evenly spaced fitting cameras per scene, one quarter width and height, rescaled intrinsics, opacity above 0.7 and finite positive depth below eight scene scales. Transform Graphdeco poses and depth into the common frame.

Distinguish **matched** clipping at 0.01 in normalized coordinates from **deployed** clipping using each model's operating cutoff converted into that frame. The Chapter 6 nominal-versus-deployed image comparison uses a different reference cutoff. Keep these labels distinct.

### 7.3 Surface fusion and cleanup · p. 48

Explain the 1st–99th percentile sparse-point box and the enclosing cube of side 1.2 times the longest span. Use the actual grid resolutions of 192 for Room, 153 for Kitchen and 192 for Bonsai. Set the truncation distance to four voxel widths. Give a short TSDF integration equation and show the zero crossing. Describe duplicate and degenerate removal, removal of components with fewer than eight triangles **and** area below 0.25 voxel widths squared, quadric decimation toward 65% of retained triangles, boundary weighting and orientation checks.

### 7.4 Matched geometry comparison · pp. 49–50

Build two small tables from [benchmark_mesh.csv](evidence/benchmark_mesh.csv). Use the common 0.01 condition for the principal comparison. Report raw and cleaned triangle counts, connected components, boundary edges and coverage. Use the following values as cross-checks.

| Scene | Method | Raw → clean triangles | Clean components | Clean hit % | Median self error | Median cross-view error |
|---|---|---:|---:|---:|---:|---:|
| Room | DRGS | 122,764 → 79,253 | 952 | 97.85 | 0.010228 | 0.005719 |
| Room | Graphdeco | 106,231 → 68,653 | 612 | 97.99 | 0.010750 | 0.006604 |
| Kitchen | DRGS | 87,159 → 56,127 | 465 | 84.57 | 0.005511 | 0.003276 |
| Kitchen | Graphdeco | 70,847 → 45,716 | 300 | 85.61 | 0.007757 | 0.004317 |
| Bonsai | DRGS | 307,699 → 197,572 | 3,961 | 94.89 | 0.036002 | 0.041592 |
| Bonsai | Graphdeco | 281,326 → 180,890 | 3,370 | 95.72 | 0.037990 | 0.039996 |

Define hit rate as the mean per-camera fraction of valid depth pixels with a mesh intersection. Self error compares ray-cast mesh depth with the model's own rendered depth over jointly valid pixels. Cross-view error uses consecutive sampled depth maps and reprojection. These are absolute discrepancies in normalized scene units. Compare within each scene. Report valid coverage alongside discrepancies because missing intersections can change the evaluated sample.

DRGS had lower median mesh-to-own-depth error in all three matched scenes. It also had more components, more boundary edges and lower hit rates in all three. Cross-view error favored Graphdeco on Bonsai. Explain how a fragmented surface can fit its own depths closely. Refrain from claims of superior geometric accuracy.

### 7.5 Clipping sensitivity and visual inspection · p. 51

Show one [Room reconstruction sequence](figures/23_25_room_deployed_DRGS.png), a [matched Kitchen comparison](figures/24_kitchen_matched.png) and a selected [Bonsai detail](figures/27_30_23_25_bonsai_deployed_DRGS0.png) if readable. Split wide strips into aligned rows. Use the first test camera for inspection, distinct from the 64 fitting cameras used in fusion. Label reference, prediction, expected depth, raw mesh, cleaned mesh and wireframe. Compare deployed and matched results within the same parent. For example, the DRGS Bonsai cross-view median changed from 0.041592 to 0.027618, while the cleaned mesh still had 3,588 components. Discuss holes, fragmented surfaces and thin structures only where the panels support them.

### 7.6 Local edit design · p. 52

Explain the preselected normalized rays in the first test camera — Room (0.38, 0.765), Kitchen (0.57, 0.39) and Bonsai (0.60, 0.49). Describe the bounded nearest hit, connected vertex selection within 0.052 scene scales, minimum eight vertices and cosine-weighted displacement of up to 0.016 scene scales in the negative camera-y direction. Show the selected patch and displacement vector. A ray identifies a local patch without segmenting the entire object.

### 7.7 Save, reopen and verify · p. 53

Use the [Room](figures/27_30_28_29_room_deployed_DRGS0.png), [Kitchen](figures/27_30_28_29_kitchen_deployed_DRGS0.png) and [Bonsai](figures/27_30_28_29_bonsai_deployed_DRGS0.png) before/create/reopen panels. Explain the independent Blender 4.3.2 processes and the checks on selected indices, topology hashes, vertex displacement, coordinates after reopening and unchanged vertices outside the selection. Use the tolerance of 2 × 10⁻⁶ times scene scale.

| Scene | DRGS modified, matched / deployed | Graphdeco modified, matched / deployed | Checks passed |
|---|---:|---:|---:|
| Room | 50 / 48 | 55 / 55 | 4/4 |
| Kitchen | 171 / 172 | 184 / 184 | 4/4 |
| Bonsai | 15 / 15 | 14 / 14 | 4/4 |

All twelve conditions passed, with zero vertices moved beyond tolerance outside the selection. Report modified vertices separately from selected vertices. Both methods passed. The result demonstrates local edit persistence under this test. It provides no ranking of artistic utility or shape accuracy.

### 7.8 Cost and limitations · p. 54

Report one wall time per mesh job covering both conditions. DRGS took 21.2, 22.1 and 27.8 seconds for Room, Kitchen and Bonsai. Graphdeco took 21.4, 22.7 and 27.5 seconds. Never sum the duplicated job time across condition rows. Keep extraction, cleanup and Blender checks separate from training. Explain the absence of reference geometry, residual boundaries, disconnected patches, fixed viewpoints and limited object coverage. Explicitly exclude CAD readiness, automatic object isolation, watertightness and editing the original Gaussian model from the demonstrated outcomes.

## Chapter 8 — Conclusions and future work · pp. 55–57

### 8.1 Answers to the research questions · p. 55

Answer RQ1–RQ4 in order, one short paragraph each. Give a comparison, denominator and qualification in every answer. Connect the practical result to the Room example. A designer can use a DRGS-derived surface for the tested local edit. The faster or more compact choice depends on the task.

### 8.2 Objectives and limitations · p. 56

Retain the thresholds from the [prior project assessment](../report/DualRangeGS/benchmark.tex) and distinguish them from the earlier proposal in the [experiment log](../docs/EXPERIMENT_LOG.md). Judge against unrounded values. Completing all 33 jobs is an execution outcome.

| Objective | Assessment to report |
|---|---|
| Improve base FastGS mean PSNR, SSIM and VGG LPIPS | Met on this nine-scene run. AlexNet also improved. PSNR fell on four scenes. |
| Earlier proposal of ≥27.60 dB, ≥0.816 SSIM, ≤0.225 VGG LPIPS | Missed PSNR by 0.01012 dB. SSIM and VGG met their thresholds. |
| Earlier time target of ≤1.25 times FastGS | Observed 1.297× on five eligible scenes, above the target. A full nine-scene timing judgment is unavailable. |
| Registered initial tier of 27.65 / 0.820 / 0.218 | Missed by 0.06012 dB, 0.003235 SSIM and 0.003363 VGG LPIPS. |
| Competitive 27.90 / 0.825 / 0.210 and stretch 28.00 / 0.830 / 0.200 | Neither tier was reached. |
| Advisory 2× against the modified project baseline | No new matched project-control pair. Preserve the historical result separately. The 5.47× ratio uses Graphdeco. |
| Repeated-seed reliability and isolated component benefits | Unresolved in the final campaign. |
| Local edits from the DRGS workflow | Verified in six DRGS conditions and six Graphdeco conditions. Exact official DRGS checkpoint reuse and physical accuracy remain open. |

### 8.3 Prioritized follow-up · p. 57

Present a proposed work plan with owner, order, cost and decision. Keep it explicitly prospective.

1. **Week 1, project author, no training** — Reuse the three official DRGS image checkpoints for the same mesh checks. Compare hashes and topology with the closeout parents. This would close the exact-weight provenance gap.
2. **Week 2, project author, targeted profiling** — Inspect Kitchen, Bonsai and Counter errors alongside GPU memory and per-block costs. Measure the largest bottleneck under isolated GPU conditions. Freeze a development split and a quality/cost criterion before changing the method.
3. **Weeks 3–4, project author with supervisor review, conditional compute** — Test a single mechanism at a time from the appropriate shared checkpoints, include a matched equal-budget control, and repeat promising results across seeds. Use fresh evaluation data for confirmatory claims. Seek reference scans before asserting geometric accuracy.

## References and appendices · pp. 58–62

**References, pp. 58–60.** Keep the university citation style and cite sources at first technical use. Verify author, title, year, venue and implementation version. Prefer original method and dataset papers. Include citations for external diagrams or redraw them with attribution. Avoid using historical logs as literature citations.

**Appendix A, p. 61 — Reproduction settings.** Use one table with group learning rates, optimizer coefficients, growth settings, phase boundaries, SH cadence, feature settings, clipping rule and TSDF settings. Source the training path from [internal.py](../scripts/drgs_final/internal.py), [frozen.json](../scripts/drgs_final/frozen.json), [population configuration](../scripts/a07_quality_config.json), [split implementation](../gsplat/strategy/ops.py), [formation](../scripts/quality_4o_engine.py), [optimizer and projection](../scripts/quality_4p_engine.py), [redistribution](../scripts/quality_4r_engine.py), [feature ranges](../scripts/quality_4aa_engine.py) and [calibration](../scripts/run_quality_4x.py). Match the archived source and upgrade patches before reproducing a setting.

**Appendix B, p. 62 — Provenance and evidence index.** Include the original registration 673aa8fe, DRGS image fit revision ebc048fd, resumed external fit revision 8435587b, FastGS source 44e02a5c and Graphdeco source 54c035f7. Preserve full identifiers in the electronic evidence. Reference [scoring](../scripts/drgs_final/scoring.py), [external instrumentation](../scripts/drgs_final/external.py), [aggregation](../scripts/drgs_final/report.py), [extraction](../scripts/drgs_final/geometry.py) and [edit validation](../scripts/drgs_final/edit.py). Provide compact paths to the primary CSV files, camera manifests, mesh parents and Blender receipts. Leave exhaustive records outside the PDF.

## Electronic supplement and writing instructions

The material below guides preparation and stays outside the printed report.

- [Evidence directory](evidence/) contains the returned benchmark tables with normalized CSV line endings, the final scope and summary, and five derived tables. Use the primary aggregate block of the summary for this run. Its history block describes older measurements.
- [Figure directory](figures/) contains the 146 archived PNG panels and crops. They are a selection library. Use only those needed to support the text. For publication-quality enlargements, use the source image paths in the view CSV and the original ZIP. Retain identical crop coordinates and display ranges across methods. Do not invent missing views.
- Keep the original **drgs_final_review.zip** as the master archive. It contains model checkpoints, per-task receipts, source snapshot and patches, full-resolution image pairs, raw and cleaned PLY files, depth arrays and Blender projects. The compact writing folder does not duplicate these large binaries.
- The archive audit checked the registration digest, the source snapshot digest and the sizes and SHA-256 hashes of all 2,166 files listed by 66 completion receipts. These receipts include separate fit and scoring steps and three additional mesh-parent fits and scores. Receipt count differs from scoped task count.
- [prepare_evidence.py](prepare_evidence.py) rebuilds the compact writing data and galleries using Python's standard library. It checks the scope, camera and score correspondence, aggregate scores, endpoint links, clipping comparisons, timing eligibility and edit records. It does not train models, recompute perceptual networks, or repeat the separate full binary hash audit.

From the repository root, the optional refresh command is

~~~powershell
.\.venv\Scripts\python.exe .\final_dual_report\prepare_evidence.py "D:\gsplat\drgs_final_review.zip"
~~~

### Visual and editorial checks

- Build one consistent schedule diagram, one Gaussian split drawing, one feature-gradient diagram and one depth-to-edit workflow. Use vector artwork for diagrams and plots. Reserve photographs and measured outputs for evidence.
- Align methods and colors throughout. Label methods directly and vary markers for grayscale. Show units, favorable directions, scene count, seed, timing eligibility and selection rule in captions where relevant.
- Keep the figures near their first interpretation. Use short descriptive titles, aligned decimals and restrained horizontal rules. Split wide tables instead of reducing type to an unreadable size.
- Write Chapters 4, 5 and 7 from the evidence first, then Chapters 3 and 6. Complete the background, introduction, conclusions and abstract last. Preserve the eight-chapter reading order.
- Before delivery, check every numerical claim against its named scope. Check all figure and equation references, bibliography entries, margins, captions and blank pages. Count **physical PDF pages** after compilation. The maximum is **65** including every preliminary and appendix page.
