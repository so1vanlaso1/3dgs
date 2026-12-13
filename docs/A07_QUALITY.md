# A07 quality comparison

Run from the audit checkout on a two-GPU NVIDIA machine. In an existing checkout with prepared scenes under `data/`, use

```bash
git pull --ff-only origin audit &&
python3 -u scripts/a07_quality.py --run
```

Pass `--data /path/to/mipnerf360` if the scene directories live elsewhere. Only the dataset is needed as experimental input. The runner includes a portable A06 configuration, recreates the development splits, trains a fresh A0 and shares one fresh prefix per scene. No previous runs, hand-built JSON, manual symlinks or checkpoint transfers are needed.

## Inputs and setup

Use an extracted dataset with `<scene>/sparse/0/*.bin` and `<scene>/images_2` indoors or `<scene>/images_4` outdoors. The runner rescales intrinsics to actual pixel dimensions and matches filenames by stem. Previously prepared `<scene>_factor2` or `<scene>_factor4` directories containing `images` and a matching rescaled `sparse/0` work directly and take precedence. Preparation writes to the run directory. Image files are hard-linked when possible, otherwise copied. Leave the source data unchanged.

All available scenes run by default. An eight-scene directory without Bonsai works, and a complete dataset adds Bonsai. Missing scenes are printed. To require a specific set, pass their names after `--scenes`. To run a small comparison first, add `--scenes bicycle garden --output results/a07_quality_pair`.

Use Python 3.11–3.13, a CUDA 12.8 toolkit with nvcc and a compatible NVIDIA driver, Git and a C++ toolchain. First setup may require network access for GLM, Python dependencies and LPIPS weights. The launcher reuses an existing environment with the training dependencies, otherwise it creates the repository's managed environment with CUDA PyTorch. Use `--managed` to force this setup. Set `CUDA_HOME` for a nonstandard toolkit path. Allow roughly 70–100 GB of free space for a full campaign including forks, raw and averaged weights, setup and caches. Actual space depends on population.

## Execution

The first two visible GPUs each process one independent job at a time. Reduce visibility with `CUDA_VISIBLE_DEVICES` to select a pair. Each scene stays on its assigned physical GPU for A0, prefix and all suffixes. On 64 available CPU cores each lane receives 32 threads. The two frozen GPU checks run sequentially to warm shared caches. The training lanes then overlap. Logs are in `results/a07_quality/<scene>_<arm>.log`. Interrupted commands can be repeated with identical inputs and device order. Completed arms are skipped, saved trained arms can retry evaluation and incomplete training directories are preserved before restarting that arm.

Use `--check` instead of `--run` for data preparation and frozen forward/backward checks on up to two GPUs. In a provisioned Python environment, `--plan` prepares data on CPU and shows proposed assignments. `--score` verifies a completed campaign without training. Both commands use the same `--output` as the run. The CPU tests run with `python3 -m unittest discover -s scripts -p 'test_a07_quality.py'`.

## Registered comparisons

Seed 42. Hold out every eighth sorted camera for the official test. Use every eighth remaining camera for development and train on the remainder. A0 follows 30,000 updates with A06 edits. All candidates start at the same 9,000-update Fast fork, including parameters, Adam moments, scheduler, refinement buffers, camera order, lineage and random state. The shared cost is charged to each candidate. Time includes synchronized optimizer work and the fitting-derived cutoff calculation for the prefix. Loading, saving, model setup, image preloading and development evaluation are excluded.

| Candidate | Compare with | Change after the fork |
|---|---|---|
| Uniform | A0 | Reproduce the 19,178-update reference with fixed topology, interlaced samples, cooled learning rates and EMA |
| Dense | Uniform | Use every pixel of every suffix view |
| Patch | Uniform | Replace each interlaced sample with a contiguous native-resolution quadrant of identical pixel count and translated principal point |
| Hybrid | Uniform | Alternate groups of four sampled visits per camera between quadrants and interlaced phases |
| Scorefull | Uniform | Make every tenth view full resolution through step index 11,999 to match Growth's scoring inputs |
| Growth | Scorefull | Continue A06 edits every 100 steps from 9,000 through 11,900 without further opacity resets |
| Dense_growth | Dense | Apply the same extra edits under dense supervision |
| Native | Uniform | Train with the original near plane throughout |
| Uncool | Uniform | Keep non-position learning rates constant |
| Long | Uniform | Extend to 30,000 updates, stretching the cooling schedule and preserving the last three dense epochs |

The extra growth arms restart EMA at each topology change to avoid mixing unrelated Gaussian rows. Growth includes pruning, recycling and the extra statistics work. Long changes the duration and schedule together. These contrasts do not isolate every interaction.

## Decision rule

Score the clipped EMA endpoint against both native and clipped A0 for that scene. A pass requires at least 2× training speed, strictly higher PSNR and SSIM, and strictly lower LPIPS-VGG than both controls. Raw clipped and native EMA evaluations diagnose averaging and inference clipping. They cannot replace a failed primary result. Reports use unweighted scene means and the ratio of summed training times. Report counts are per scene. No best-of-arm composite is scored.

- If Dense improves perceptual quality, inspect Patch and Hybrid for recovery at a similar pixel budget to Uniform. Compare speed and quality separately.
- If Growth improves over Scorefull and Dense_growth improves over Dense, investigate later targeted capacity allocation.
- If only Long closes the gap, prioritize optimizer or rendering speed before shortening training again.
- Compare Native, Uncool and raw-vs-EMA differences before attributing the result to sampling alone.
- Choose one fixed candidate and verify it across fresh seeds before claiming generalization. This is a single-seed development screen.

`aggregate.csv`, `comparisons.csv`, `quality.csv` and `summary.json` update after each verified scene. `review.zip` contains these reports, the protocol, receipts, per-view metrics and sampling traces. It excludes images and model tensors. Keep the full output directory for hash verification and resumption. Check `summary.json` for `complete: true` before interpreting the full result.
