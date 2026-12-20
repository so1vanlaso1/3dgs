# DualRangeGS | official comparison

Official seed 42, full DualRangeGS, base FastGS and Graphdeco 3DGS across nine scenes, plus DualRangeGS and Graphdeco meshes for Room, Kitchen and Bonsai

Completion counts by task are {'complete': 33}. See benchmark_runs.csv for missing and failed tasks.

The comparison uses a single seed. Earlier work exposed these official views during development. Results are descriptive.

## Measured contrasts
Positive PSNR and SSIM differences and negative LPIPS differences favor DualRangeGS. See benchmark_paired.csv and benchmark_per_scene.csv.

- FastGS — joint mean quality advantage supported for these pairs. Across 9 pairs the differences in PSNR, SSIM, VGG and Alex are +0.102886, +0.019176, -0.039541, -0.040255. Comparator/DRGS time 0.771× across 5 eligible pairs.
- Graphdeco — joint mean quality advantage partially supported or mixed. Across 9 pairs the differences in PSNR, SSIM, VGG and Alex are +0.063008, +0.000411, +0.006671, -0.000736. Comparator/DRGS time 5.468× across 5 eligible pairs.

## Efficiency and cross-backbone evidence
- FastGS — both LPIPS scores decreased on 9/9 pairs. Mean Alex change -0.040255.
  Mean charged-time change +69.643 s across 5 pairs. No paired optimizer sample. See benchmark_timing.csv.
- Graphdeco — both LPIPS scores decreased on 2/9 pairs. Mean Alex change -0.000736.
  Mean charged-time change -1358.205 s across 5 pairs. No paired optimizer sample. See benchmark_timing.csv.

## Mesh extraction and Blender editing

The common TSDF extraction uses fitting cameras. The matched and deployed clipping conditions can share a single extraction. The checks measure consistency and edit persistence. See benchmark_mesh.csv for the parent checkpoint, condition and whole-job time.
- room, DRGS with 2/2 conditions passed edit verification. Total mesh time was 21.2 seconds.
- kitchen, DRGS with 2/2 conditions passed edit verification. Total mesh time was 22.1 seconds.
- bonsai, DRGS with 2/2 conditions passed edit verification. Total mesh time was 27.8 seconds.
- room, Graphdeco with 2/2 conditions passed edit verification. Total mesh time was 21.4 seconds.
- kitchen, Graphdeco with 2/2 conditions passed edit verification. Total mesh time was 22.7 seconds.
- bonsai, Graphdeco with 2/2 conditions passed edit verification. Total mesh time was 27.5 seconds.

## Interpretation limits
Each method uses its own training schedule and sampling. Raw duration and FPS can reflect contention. Matched timing excludes concurrent GPU compute processes and unavailable telemetry. A single run gives limited evidence about variability.
