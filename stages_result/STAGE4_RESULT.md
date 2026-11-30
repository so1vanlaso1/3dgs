# Stage 4 · Local counterfactual optimization

**Closeout, 2026-11-29. Evaluation complete. The advancement gate remains unmet.** In the exploratory pilot, L2 retained **68.7%** of eligible full-oracle utility at **2.43×** end-to-end speedup on the GTX 1660 SUPER. The registered targets were 80% and 5×. Both local selectors introduced one material harmful choice. Their decisions matched each other on all 80 region, fold and horizon combinations. The measured decision loss was already present when full-frame rendering was used with local updates.

## Primary results at 100 updates

| Evaluator | Retained utility | Agreement with L0 | Material harms vs KEEP | Total time | Speedup | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 full scene | 100% reference | 16/16 | 1/16 | 103.25 s | 1.00× | 704.6 / 1,504 |
| L1 local Adam, full render | 68.7% | 12/16 | 1/16 | 78.27 s | 1.32× | 704.6 / 1,504 |
| L2 local Adam, tile rectangle | 68.7% | 12/16 | 1/16 | 42.42 s | 2.43× | 704.6 / 816 |
| L3 cache | Unmeasured | — | — | — | — | — |

Of 16 held-out fold directions, **two qualified for retention**, both from the same Bonsai seed-43 region, g5. For choices scored on fold B, the full and local selectors chose RELOCATE and gained 0.00013050 RGB MSE over KEEP, giving 100% retention. For choices scored on fold A, the locals chose SPLIT and gained 0.00012682 versus 0.00024388 for the full oracle's RELOCATE, giving 52.0%. Summing the two local gains and dividing by the sum of the two material oracle gaps gives 68.7%. These two directions do not establish scene-level generalization.

**Harm changed location and severity.** The full oracle's one material harm was a 0.00003707 MSE increase over KEEP. Both local selectors avoided that decision and introduced a 0.00024465 increase on fold A of Bonsai seed-43 region g3. On that fold L0 chose PRUNE and the locals chose RELOCATE. All three selectors had two negative regional gains in total and zero full-frame losses beyond the registered full-frame margin. Across all 16 directions the locals' mean signed regret was +0.00002018 MSE, ranging from −0.00003707 to +0.00024212. Positive regret favors L0. Median four-action Spearman correlation with L0 was 1.00 for each local selector.

## Where the time and memory went

| Synchronized seconds for eight decision pools | L0 | L1 | L2 |
| --- | ---: | ---: | ---: |
| Common proposal and mask setup, including its fork restores | 6.62 | 6.62 | 6.62 |
| Candidate restores | 3.62 | 3.67 | 4.06 |
| Apply edits and construct neighborhoods | 0.24 | 2.49 | 2.60 |
| 100 optimizer updates, including projection, per-camera tile setup, rendering and backward | 86.40 | 59.26 | 22.92 |
| Validation rendering and selection at all five horizons | 6.38 | 6.24 | 6.22 |

The run evaluated four actions independently per region, giving 32 trajectories per level and 96 total. Common proposal reconstruction took 1.68 s and mask building took 3.01 s within the shared 6.62 s charge. The shared builder also constructs other Stage 3 proposal families. All three levels paid that same cost once per fork. Validation rendered the full scene on cameras with registered target pixels. The totals include both fold directions, candidate restores and the per-fold ranking. They exclude initial dataset decoding, CUDA compilation, evidence exports and diagnostic-only gradient comparisons. Timing used one synchronized pass per trajectory on a desktop GPU. The archived Stage 3 wall times used different accounting.

Peak allocation including common setup was 704.6 MiB for every level. During the candidate branches alone, peak allocation fell from 687.8 to 674.0 to 556.7 MiB. Reserved memory is the PyTorch allocator's high-water mark and can include cached audit allocations. These measurements cover process allocator memory. [Measured phase costs](../results/stage4_local_20261129/summary.json)

## Numerical and dependency checks

All **32 L0 trajectories** reproduced archived pooled MSE exactly on both folds at every horizon. For **64 local trajectories**, frozen parameter rows, Adam moments and original optimizer clocks matched their post-edit hashes at the end. Active Adam clocks advanced by 100. The neighborhoods covered 78–201 live rows.

All **64 same-state RGB and gradient probes passed** at updates 0 and 100 on the development camera with the largest registered mask for each region. Maximum RGB error was 1.19e−7. Maximum relative active-gradient L2 error among parameter blocks with reference norm at least 1e−5 was 9.50e−6 or less. Smaller gradients were checked with the preregistered absolute tolerance. The same-camera active tile set changed in 27/32 trajectories, with up to three newly entered tiles. L2 reprojected at every update, skipped rasterization on 1,912/3,200 camera steps with empty support, and rendered an average 3.32% of the frame over all steps.

Even eliminating the entire 22.92 s L2 update phase would leave about 19.50 s of other charged work, close to the full 5× budget of 20.65 s. A cache confined to that phase would have to remove about 95% of its time to meet the speed target, and the measured decision-quality and harm failures remain. L3 stopped at dependency review. The experiment establishes a faithful, faster local renderer for these tested edits. The local continuation still misses material full-scene decisions. [All 240 fold-level records and signed regrets](../results/stage4_local_20261129/crossfit.csv) · [Measurement directory](../results/stage4_local_20261129)

## Decision under study

Stage 3 supplied an exploratory target in CF-001B. On the first Bonsai fork with seed 43, both independent fold directions chose RELOCATE for one 16-parent region. The full-scene advantage over KEEP was 0.000130 and 0.000244 affected-region RGB MSE. Across the registered decision families, both-fold passes were 0/16 for split ranking, 1/16 for choice of edit, and 0/12 for fixed-count redistribution. The Stage 3 replication gate remains binding. The pilot includes both size-16 regions in all four forks. Its two fold directions share the same scene state. [Stage 3 report](../results/stage3_local_20261129/stage3_report.md) · [Stage 4 preregistration](STAGE4_PROTOCOL.md)

## What prior work establishes

CL-Splats uses local Gaussian updates and dynamically projects the trainable set to select rendering tiles for continual scene reconstruction. Local optimization and tile masking already have a direct precedent. The research question here is whether a cheap continuation preserves *which structural action to commit*, when every choice is scored by the same independent full-scene evaluator. That requires measuring decision utility and harm in addition to sparse-render fidelity. [Ackermann et al., ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Ackermann_CL-Splats_Continual_Learning_of_Gaussian_Splatting_with_Local_Optimization_ICCV_2025_paper.pdf)

The original renderer sorts overlapping splats by tile and depth before alpha compositing. A frozen foreground splat can hide an edited one, and a frozen background splat can become visible as an edited one loses opacity. This implementation projects the original camera frustum, crops in projected coordinates, keeps overlapping scene contributors and sorts them again. It recalculates visible support after each update. The 11×11 valid SSIM window needs five pixels around each affected loss center. A changed RGB pixel influences centers five pixels away, so rendering ten pixels beyond the active footprint supplies the required context. The patch loss uses the full-image denominators. [Kerbl et al., SIGGRAPH 2023](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_low.pdf) · [gsplat rasterizer](https://docs.gsplat.studio/main/apis/rasterization.html) · [Fused SSIM](https://github.com/rahul-goel/fused-ssim)

Recent work on progressive freezing caches cumulative contributions of frozen Gaussians and proposes dedicated hardware. For L3, a frozen projection is reusable only under the same camera, geometry and projection settings. Cached color also depends on view and SH degree. A compositing cache needs the sorted insertion positions of active splats and the correct incoming transmittance. An active depth crossing, changed footprint or opacity can alter the downstream result. A timing estimate transferred from a different renderer or hardware would leave the decision-quality question open. [Accelerating 3D Gaussian Splatting Training through Selective Freezing and Computation Caching](https://arxiv.org/abs/2611.22059)

## Evaluators

| Level | Optimization | Selection |
| --- | --- | --- |
| L0 | Replay Stage 3 full-scene updates with topology held fixed after the edit. All Gaussian parameters can update. | Full-scene render, registered affected pixels, selection on one development fold. Archived L0 supplies independent scores for every level. |
| L1 | Full-scene RGB and loss. Compact Adam updates the edited lineage and a common neighborhood around the original donors and recipients. All frozen row parameters and Adam buffers are hashed before and after each trajectory. | The same fixed masks, views and fold rule as L0. |
| L2 | Reproject current geometry and restrict rasterization to a tile-aligned rectangle enclosing visible active support and the loss halo. Use the full contributor set overlapping that rectangle. An empty camera still advances Adam with zero active gradients. | Dense validation on cameras with registered target pixels, matching L0 and L1. |
| L3 | Dependency review for caching frozen projections, visibility or compositing state. | No measured branch costs or utilities. |

L0, L1 and L2 use the same four-action pool, optimizer camera order and 0/10/25/50/100 horizons. Stage 3 compares KEEP, SPLIT, PRUNE and RELOCATE at a fixed region, with different count changes for different operations. L1 and L2 omit strategy statistics used only by future topology decisions, since branch topology is frozen. The local implementations still backpropagate through full parameter tensors and then gather gradients into compact Adam state. The prototype uses a rectangle that can include empty intervening tiles. [Local evaluator](../scripts/stage4_local.py) · [Benchmark](../scripts/run_stage4_local.py) · [Cross-fold analysis](../scripts/analyze_stage4.py)

Across each 100-update branch, 88, 100, 90 and 100 distinct training cameras occurred at the Bonsai 42 first, Bonsai 42 later, Bonsai 43 first and Garden 42 forks respectively. That leaves 22 repeated camera visits across 400 updates within a branch schedule (5.5%). Sharing frozen projections across competing branches at the same step is a stronger reuse opportunity than waiting for a camera to recur within one branch. The later Bonsai fork crosses from SH degree 0 to 1 on its last update, which also invalidates a color cache keyed only by camera. These counts come from the registered optimization orders. [Stage 3 inputs and schedules](../results/stage3_local_20261129)

## Reproduce the pilot

From the checkout root in Windows PowerShell, use the matching CUDA toolkit, extension cache and compile flags. The benchmark accepts a new output directory and reads the Stage 3 archive. The analysis requires all eight regions.

```powershell
$env:CUDA_HOME = "$PWD\.tools\cuda-12.8"
$env:CUDA_PATH = $env:CUDA_HOME
$env:TORCH_EXTENSIONS_DIR = "$PWD\.cache\torch_extensions"
$env:TORCH_CUDA_ARCH_LIST = "7.5"
$env:NUM_CHANNELS = "3,4"
$env:MAX_JOBS = "2"
$env:PATH = "$PWD\.venv\Scripts;$env:CUDA_HOME\bin;$env:PATH"
cmd /d /c 'call .tools\msvc\setup_x64.bat && .venv\Scripts\python.exe -u scripts\run_stage4_local.py --output results/stage4_replay'
.venv\Scripts\python.exe scripts\analyze_stage4.py results/stage4_replay
```

## Event-scale short-continuation follow-up

The four configurations used the native split parents, common prune IDs and matched Gaussian count. The full-scene oracle performed 100 updates. The alternative evaluator ranked candidates after 10 full-scene updates and selected native when its source-fold improvement was within the practical margin. Both selections were scored using the archived 100-update full-scene results on the opposite fold. The decision pool differs from the sparse local pilot's regional KEEP, SPLIT, PRUNE and RELOCATE pool. [Protocol](../results/split_event_fixed_prune_20261129/protocol.json)

| Metric | Result |
| --- | ---: |
| Total candidate-pool time, full scene at 100 updates | 45.575 s |
| Total candidate-pool time, full scene at 10 updates | 7.995 s |
| Speedup | 5.70× |
| Peak allocated / reserved, full scene at 100 updates | 681.1 / 1,144 MiB |
| Peak allocated / reserved, full scene at 10 updates | 679.5 / 1,144 MiB |
| Eligible scoring directions | 1/8 |
| Retention on the eligible direction | 92.65% |
| Additional material harmful choices | 0 |

The single eligible scoring direction came from Garden seed 45. Neither split configuration nor timing delivered a repeatable material advantage over native A05-Abs. Per-fork speedups ranged from 5.30× to 5.99×. Reported memory covers PyTorch's allocator during candidate evaluation. The available utility evidence is insufficient for formal Stage 4 advancement. Official benchmark views stayed sealed. [Split-configuration report](../results/split_event_fixed_prune_20261129/report.md) · [Refinement timing report](../results/refinement_timing_screen_20261129/report.md)

All 40 existing sparse rasterization and tile-layout regression cases passed after enabling 32-channel support in the dense and sparse 3DGS kernels in an isolated test build. The research timings used the original build. [Pytest results](../results/split_event_fixed_prune_20261129/sparse-regression.xml)
