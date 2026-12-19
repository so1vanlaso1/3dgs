# Final DRGS verification on Calypso

Run from the existing closeout checkout. Launching this command authorizes the costly jobs. The launcher detaches so that loss of an SSH connection does not stop the benchmark. It does not extend a scheduler reservation or prevent the machine from shutting down.

```bash
cd ~/3dgs-a07 && git pull --ff-only origin audit && bash scripts/drgs_final/launch.sh
```

The console log is `~/3dgs-a07/results/drgs_final_console.log`. Wait for `RETURN THIS FILE` and the final status. Send `~/3dgs-a07/results/drgs_final_review.zip`. The adjacent `.zip.sha256` is a transfer checksum. This is private research material containing target images and full model weights. A partial ZIP is useful for diagnosing failures. A successful launch is distinct from scientific success. Negative comparisons and failed object edits stay in the report.

## Shared GPU upgrade from 673aa8fe

If the original launcher is still running, use this once from Bash before updating the checkout.

```bash
( set -eo pipefail
  cd ~/3dgs-a07
  git fetch origin audit
  git show FETCH_HEAD:scripts/drgs_final/resume_shared.py | /home/calypso/miniconda3/bin/python -u -
  git merge --ff-only FETCH_HEAD
  bash scripts/drgs_final/launch.sh
)
```

The helper waits for active workers to exit and only retires the old supervisor during a pending fit with no worker. It checks the user, checkout, launcher lock, command and Linux process handle. If the launcher has already exited it proceeds directly. Leave this terminal open until the new launcher prints its PID.

Other GPU compute processes no longer delay training. Existing campaign locks still prevent duplicate launches. Sharing can affect available memory and elapsed time. See peak_compute_processes, isolated and timing_eligible for timing limitations. The original registration and source snapshot remain intact. On upgrade, shared.patch records the script changes and shared_upgrade.json records the revision. Newly completed stages include execution.json. Sealed stages are reused and incomplete attempts are preserved separately.

## Requirements and cost

The launcher uses the same existing Calypso environment as the closeout, including the two assigned RTX A6000s, CUDA toolkit, C++ compiler, Python at /home/calypso/miniconda3/bin/python, Torch 2.9.1+cu128, pycolmap 4.2.1, gsplat training dependencies and fused SSIM. Keep `results/a07_quality/inputs`, `results/a07_4y/inputs` and the prior campaign folders in place. The runner never replaces prepared scenes. Access to GitHub, the upstream repositories and dependencies, Blender, PyPI and PyTorch weight servers may be necessary. The setup uses a system-site-packages virtual environment under .cache/drgs_final. It installs missing utilities and Open3D, checks Blender or downloads a checksum-pinned Linux build, builds external CUDA extensions in separate directories and checks network weights. The existing caller's conda installation stays unchanged. Each job owns one device. Both lanes can run after the initial checks.

Before remote recovery the maximum is 111 training jobs including continuations and 2,454,000 loop iterations. With all eligible development archives it is 95 jobs and 2,124,000 iterations. Estimate 10.3–11.9 GPU-hours for fitting alone using the historical control as a proxy for external trainers. Exports, CPU processing, GPU scoring, setup, piloting, hashing and ZIP integrity verification add time. Plan for roughly 250–500 GiB free including the final archive and more if retaining partial attempts. Single-device peak memory is uncertain, especially for the external baseline. Workload and resource estimates in the remote inventory supersede local estimates. Calculations do not assume any measured advantage over FastGS.

## What runs

- The local inventory records visible files, provenance and exclusions. The remote inventory independently validates prepared inputs and pinned candidate checkpoints. Authoritative recipes come from the archived closeout and 4Y registrations. See frozen.json, FINAL_BENCHMARK_PLAN.md and the machine-readable inventory. The 4AC and 4AD decisions remain failed.
- B01 pairs the verified closeout model where available, otherwise the new official fit, with the 30K project baseline and Graphdeco. It uses normalized expected-depth TSDF and fixed first-camera rays based on the archived reference images. A nearby hit is permitted within 2.5 percent of image width. A failed ray or a mismatched semantic region is not proof of successful editing. Blender projects, selections, topology, coordinates and verification results are saved per distinct condition. The Graphdeco adapter transforms camera poses back to COLMAP space, adjusts the clip distance and scales depth back to normalized space. The external deployment condition uses the camera's nominal 0.01 in native units through the common gsplat extractor. This does not reproduce all renderer-specific culling behavior.
- B02 and B03 retain pinned upstream sampling and defaults and use the prepared resolution on GPU. FastGS takes each base preset from train_base.sh. Both perform 30K loop iterations and omit the last optimizer step. FastGS also subsamples optimizer steps by group. The external upstream scene loader assumes centered principal points. Record the actual focal lengths, camera poses and sparse-input hashes. Graphdeco builds its renderer submodule. If the original KNN host is unavailable, the bundled FastGS KNN source is used and recorded. The external logger instruments camera selection and loop boundaries in memory. The upstream model and optimizer code are unchanged.
- B04 uses actual live states after each 3K updates. B05 retains target-prediction PNG pairs and both LPIPS scores for every evaluation, including eligible original closeout and repeated-seed models.
- B06 uses shared post-update checkpoints. Standard-only and no-RMS change the final interval. Feature removal and projection removal start at 14K. No redistribution and conventional SH start at 12K. Single-step SH uses its own Adam clock and base LR without the paired square-root-two multiplier. The fused reference backs out the custom clock increment before PyTorch increments it. Measure optimizer CUDA events on adjacent iterations 99 and 100 of each 100-step block. Compare projection and RMS separately. H uses the same EMA. I retains historical controls only. The 12K prefix uses the inherited training engine and live fused-reference checks. The post-12K loop calls the original common and tail operations directly without unnecessary 19K serialization. The terminal learning-rate horizon is unchanged.
- B07 verifies the strict nine inequalities. It preserves previous failures and adds nine new pairs. Do not treat per-view observations as random-seed replication.

## Integrity and interpretation

Completed fit, scoring and mesh directories have separate full file digests bound to the registered revision and job. Running the same command resumes from completed tasks. Interrupted unsealed attempts move to a separate local folder. A sealed mismatch requires investigation. The run does not replace a failed quality outcome. Do not change the checkout mid-run. The first pilot is Room. Later pilots validate the development pipeline and the upstream methods. Independent comparisons continue after isolated failures.

The synchronized method clock excludes snapshot writing, normal initialization, explicit warmup and evaluation. DRGS includes fitting-band setup, fitting cache transfer, tail setup and the calibration decision clock. Combined external decode and transfer is nested within scene initialization. Internal compilation that first occurs within the loop stays charged. Full worker wall times include process startup and scoring. Reused historical clocks and new instrumented timings are reported separately. Only isolated, matched measurements support timing comparisons. Native-resolution FPS uses three ordered sweeps after warmup. All missing values remain empty in CSV. Report imagery and numeric tables are proposed insertions only.

The ZIP64 package includes registration, inputs and camera manifests, inventory, configuration, source snapshot, historical data, receipts, model and fork tensors, training and scoring logs, telemetry, renders, mesh data, Blender files, proposed LaTeX tables, figures, consolidated CSVs, benchmark_summary.json, FINAL_BENCHMARK_REPORT.md and SHA256SUMS. It excludes raw source datasets, build caches and quarantined partial attempts. Treat the final ZIP as private and use ZIP64-capable tools.

## Optional operator commands

The single launcher above runs all benchmarks. These are for inspection or targeted recovery in the same checkout. Run them only when the launcher is idle.

```bash
P=/home/calypso/miniconda3/bin/python
F=scripts/drgs_final/run.py
"$P" "$F" plan
"$P" "$F" inventory
"$P" "$F" register
"$P" "$F" preflight
"$P" "$F" run --benchmark B01 --scene room
"$P" "$F" run --benchmark B02 --method FastGS
"$P" "$F" run --benchmark B03
"$P" "$F" run --benchmark B04
"$P" "$F" run --benchmark B05
"$P" "$F" run --benchmark B06 --seed 43
"$P" "$F" run --benchmark B07
"$P" "$F" evaluate
"$P" "$F" mesh
"$P" "$F" verify
"$P" "$F" aggregate
"$P" "$F" archive
```

Evaluation and mesh actions require existing sealed model directories and never launch fitting. The figures and tables actions rebuild all derived outputs together. Use `python -m unittest discover -s scripts/drgs_final` for inexpensive fixtures. Synthetic measurements never enter benchmark tables.
