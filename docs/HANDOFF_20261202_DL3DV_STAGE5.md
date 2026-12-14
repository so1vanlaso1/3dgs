# Handoff: DL3DV Stage 5 timed panel

**Prepared:** 2026-12-02 (Asia/Saigon)  
**Workspace:** `D:\gsplat\gsplat`  
**Purpose:** Continue the preregistered independent-room confirmation after the prior Codex quota interruption.

## Current state

The original single-room Stage 5 gate did not pass. Stage 6 remains on hold. Bookstores is already scored and is explicitly excluded from the new confirmation panel. A later Bookstores split/replay is recorded as a diagnostic and also cannot be counted as a fresh confirmation room.

The active confirmatory task is the six-room successor panel preregistered in [STAGE5_TIMED_PANEL_20261202.md](STAGE5_TIMED_PANEL_20261202.md), with its frozen candidate order and manifest hashes in [STAGE5_TIMED_PANEL_20261202_QUEUE.json](STAGE5_TIMED_PANEL_20261202_QUEUE.json). The first six *qualified* independent rooms must be taken in queue order; the attempt closes as intake incomplete if six cannot be qualified.

Before opening any queue previews or scores, verify that the panel scripts still match the registered SHA-256 digests in the protocol. The registered runner, screener, archive helper, matrix verifier, frozen model, and Courtyard recipe are pinned there. Preserve the protocol and queue. Do not treat exploratory previews or prior-scored rooms as fresh holdouts.

## What the interrupted activity did

The pasted activity log first worked on matching all 375 registered Bookstores images to the source video, then screened source text and pose candidates. The early CPU/NVDEC attempt was canceled; a GPU frame-matching attempt completed and a timestamp receipt was persisted. Candidate screening then hit a local gsplat CUDA-extension/toolkit problem. The activity later continued with broad Stage 5 source-image and scale checks across scenes labeled 1, 8, 12, 19, 20, 23, 31, 32, and 38. It downloaded some scene archives, inspected OCR crops/grids, and investigated physical-size references and COLMAP scale.

The pasted log ends while checking Scene 1 scale and target crops, followed by repeated quota errors. It does **not** provide results/receipts for the last scale and timestamp checks, so do not infer those checks passed. No Python or ffmpeg process was running when this handoff was prepared.

## Durable findings already recorded in the workspace

- The Bookstores source-video timestamp match, qualification, original three-seed matrix, and decision are documented in `docs/EXPERIMENT_LOG.md` with receipts under `results/split_or_rescan/`. The original independent result failed the one-read lead; it is not a Stage 5 pass.
- A later Bookstores diagnostic replay changed two scripts that were pinned by the first timed-panel draft. The protocol records this and pins generalized panel equivalents before queue intake. Follow the current pinned digests, not older hashes in prior notes.
- The current log says no new timed-panel rooms have been qualified or scored at preregistration. Reconcile that claim against the pasted activity and local manifests before accepting any previously inspected numbered scene as eligible.
- Treat released DL3DV camera poses as SfM estimates, not independent ground truth; preserve the protocol's fit-only geometry and role separation.
- The normal Python environment may see PyTorch CUDA but fail to load gsplat's compiled extension when the CUDA toolkit is undiscoverable. The repo log records a successful CUDA rasterization through `scripts/run-school-completion.ps1`, which configures the workspace CUDA toolkit and extension cache. Check current machine/toolkit state before training.

## Next steps

1. Read the timed-panel protocol and verify every registered SHA-256 against the present files before any queue intake. If a digest differs, stop and document it; do not silently update a pinned implementation.
2. Reconcile the earlier numbered scene inspections/downloads against the queue manifest and prior experiment records. Record dispositions and evidence. Exclude any scene that was previously scored or whose reconstruction outcomes informed development.
3. Continue from the first eligible queue entry, preserving queue order. Qualify candidates using source images, fit-only geometry, calibrated undistortion, exact OCR, verified source-video presentation timestamps, disjoint fit/room/targeted/wide/score frames, and the registered metric-scale checks. Do not train before six-room roster and receipts are sealed.
4. If six rooms qualify, freeze the roster, roles, features, policy choices, executable/dependency hashes, and all decisions before releasing any reconstruction scores. Run only the registered 162 branch matrix and retain every endpoint and failure.
5. Audit the complete release and apply the preregistered pooled lead, per-room native, and all-seed guard rules. Report incomplete intake or failed criteria as such. Keep the original Stage 5 gate open and Stage 6 on hold unless its own independent criterion is met.

## Logging boundary

Append progress, dispositions, commands, artifact paths, hashes, metrics, failures, and decisions to `docs/EXPERIMENT_LOG.md`. Do not write to `AI_USAGE.md`.

