# DualRangeGS official comparison on Calypso

The active campaign has 27 official results across the nine Mip-NeRF 360 scenes at seed 42. The three methods are full DualRangeGS with its frozen calibrated EMA at 21,000 updates, FastGS base and Graphdeco 3DGS at 30,000 iterations. The two workers retain the registered GPU for each scene. Phase numbers 0, 1, 6 and 7 preserve the original job identifiers. The original registration and plan document the earlier campaign. The current scope is recorded in run_scope.json.

## Stop an earlier run before updating

Run from the existing checkout. This cancels the queued renderer retry first, then signals the current user's campaign processes in this checkout. Check for the free launch lock message.

```bash
cd ~/3dgs-a07 && git fetch origin audit && git show FETCH_HEAD:scripts/drgs_final/stop.py | /home/calypso/miniconda3/bin/python -
```

## Update and resume

```bash
cd ~/3dgs-a07 && git pull --ff-only origin audit && bash scripts/drgs_final/launch.sh
```

Run the same command to retry. The detached launcher prints its PID. Follow results/drgs_final_console.log and look for the last Finished run after ZIP verification. A partial ZIP can also be written after a failure. Inspect results/drgs_final/failures.json and benchmark_summary.json for status. The final target is 27 complete tasks.

The runner checks digests separately for each fit and score. Reuse skips a verified pair, Score only uses a verified model, and Fit and score starts a fresh fit for an unsealed attempt. Interrupted attempts stay under interrupted. A changed sealed artifact requires investigation. Keep the original results directory, prepared a07_quality and a07_4y inputs, source snapshot and .cache in place. Existing completed jobs retain their registration stamps. Incremental patches and execution records identify the changes on resume.

The launcher uses the existing Calypso Conda Python, CUDA toolkit, system-site-packages environment, and both registered RTX A6000s. Setup builds the pinned renderers as needed. Shared GPUs are allowed. Concurrent GPU work or missing telemetry excludes matched speedups. The official comparison uses a single seed and is descriptive. The private results/drgs_final_review.zip includes the official campaign outputs, evaluation images, models, provenance, tables, figures, report and checksums. Other experiment directories remain on disk.
