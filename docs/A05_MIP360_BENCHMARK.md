# A05-Abs Mip-NeRF 360 benchmark

From a clone of this branch, run the following command.

```sh
python scripts/run_a05_mip360.py
```

The managed setup uses Python 3.11–3.13. On Windows the Python launcher can be used
with `py -3.12 scripts/run_a05_mip360.py`. The host needs Git, a CUDA-capable NVIDIA
GPU and driver, the CUDA 12.8 toolkit, and a compatible C++ compiler. On Windows
the script can locate Visual Studio C++ Build Tools. Set `CUDA_HOME` when the CUDA
toolkit is in a nonstandard location.

The launcher creates a Python environment, installs CUDA PyTorch and the example
dependencies, initializes the GLM submodule, loads or builds the gsplat CUDA
extension, and fetches the LPIPS weights. It downloads only the selected image
folders and COLMAP models from the two official Mip-NeRF 360 archives. The first
launch includes dependency downloads and CUDA compilation. The dataset cache is
`data/a05_mip360`.

## Two RTX A6000s on Linux

From this checkout on the GPU machine, select both cards for the smoke test.

```sh
python3.12 scripts/run_a05_mip360.py --gpus 0 1 --smoke
```

This compiles for the connected devices and verifies CUDA, AbsGrad and LPIPS on
both cards before running Room and Garden in parallel. The RTX A6000 uses compute
capability 8.6. Set `CUDA_HOME` to the complete toolkit root if Linux does not
find the intended `nvcc`. This launcher probes through PyTorch CUDA, so it can
perform the check even if `nvidia-smi` has an NVML error. Read
`results/a05_mip360_smoke/preflight-0.log` and `preflight-1.log` if a device
check fails.

Launch the full queue after the smoke test finishes.

```sh
python3.12 scripts/run_a05_mip360.py --gpus 0 1
```

Each GPU trains one scene job at a time and takes the next job as soon as it
becomes free. Both workers share the dataset and CUDA build caches. The launcher
splits the CPU threads available to the process between the workers. Use
`--cpu-workers N` to limit the combined budget if the host is shared. The first
CUDA build uses up to eight compiler jobs by default and honors `MAX_JOBS`.
Timings from a two-GPU campaign include shared-host contention. Per-run CSV
rows record the assigned GPU and CPU thread budget.

## Queue

The default is **108 A05-Abs runs**. Each of the nine scenes runs at 500k,
1M, 2M and uncapped with seeds 42, 43 and 44. All runs train from the official SfM
points for 30,000 updates. Images use `images_2` indoors and `images_4` outdoors.
The split holds out zero-based indices divisible by eight after sorting COLMAP
filenames. Refinement is scheduled every 100 steps, with strict start and stop
boundaries at step indices 500 and 15,000. The training loop evaluates after
1k, 3k, 7k, 15k and 30k optimizer updates. The published configuration uses no
additional locally trained methods.

| Command suffix | Runs |
|---|---|
| `--plan` | Print the queue and exit before setup |
| `--smoke` | One seven-update Room integration run in a separate output directory |
| `--scenes room garden --caps 700000 --seeds 42 --out results/a05_pilot` | Two 30k A05-Abs runs |
| `--seeds 42 --out results/a05_seed42` | All four configurations on nine scenes, 36 runs |
| `--caps 700000 --seeds 42 --out results/a05_primary` | The historical cap on all nine scenes, nine runs |

You can use an already configured environment with `--use-current-python` or
select a GPU with `--gpu 0`. The default queue can need substantial disk space for
the 108 final checkpoints, PLY files and render sets. High-count runs may exceed
the memory of smaller GPUs. Failed runs are listed in `status.csv`, and the queue
continues with independent jobs.

## Results and recovery

The full queue writes to `results/a05_mip360_30k` by default. Start with
`summary.md` and `status.csv`. Use `per_scene.csv`, `milestones.csv` and
`aggregates.csv` for tables and plots. Published scores have sources in
`published_references.csv`. The benchmark records both LPIPS backbones and keeps
published comparisons descriptive until test views, image sizes and evaluators
are confirmed compatible.

Each run has per-view scores and decoded-target hashes, final render pairs,
`training_curve.csv`, `growth.json`, a post-update checkpoint, a matching PLY
export, and its training log. GPU timing records 1080p inference using CUDA
events. Training measures elapsed time between optimization-loop milestones,
excluding evaluation. Allocated and reserved VRAM are PyTorch allocator peaks,
and process wall time includes initialization, all evaluation and export.

Rerun the exact command to reuse verified runs. The launcher preserves failed
attempts in timestamped sibling directories and restarts those jobs from SfM.
Use a distinct `--out` when changing the run selection, code revision, or hardware
environment. A complete paper comparison requires completed full runs. Smoke
metrics only verify that the workflow runs.
