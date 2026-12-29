# Final evidence inventory

This inventory covers the project evidence roots visible on this machine. The companion JSON lists paths, digests, decisions and unknowns. Referenced Calypso artifacts are checked again on the remote host. Unpinned historical files are excluded from training reuse.

- referenced but unavailable — 42
- available but incompatible — 236
- verified historical evidence — 22
- historical evidence — 11

## Workload for this inventory

- new_trajectories — 111
- new_updates — 2454000
- reused — 0
- mesh_arms — 9
- min_pairs — 6899
- max_pairs — 7742
- proxy_gpu_hours — 11.94
- estimated_peak_gib — 8–40 per device, external unmeasured
- estimated_disk_gib — 250–500 including ZIP64, check actual pilot

The estimate uses measured development times per update and the project control as a placeholder for both external implementations. It excludes setup, export, meshing and scoring. Actual GPU hours and disk consumption may differ substantially.

Only sealed full endpoints, calibration decisions and shared forks qualify. Original Graphdeco and comparable FastGS timings, official project controls, complete milestone series, full alternate-backbone predictions and direct DRGS edit verification require execution. No historical mesh is accepted as DRGS. Historical reset and growth controls concern an earlier schedule.

## Recovered measurements

{"primary": 9, "repeats": 6, "quality_pass": 14, "failed": [["bicycle", "44"]], "speed": 1.8907159073311401, "saving": 0.47109981138754975, "official": {"psnr": 27.593039242276443, "ssim": 0.816940449404505, "lpips_vgg": 0.22118645410440294}, "views": 246}
