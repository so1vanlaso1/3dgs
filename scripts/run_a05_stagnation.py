"""Track visible residuals and optimization dynamics on unmodified A05-Abs."""

import argparse
import math
import os
from pathlib import Path
import time

os.environ["GSPLAT_ORDERED_RASTER_BACKWARD"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from gsplat.cuda._wrapper import rasterize_num_contributing_gaussians, rasterize_to_pixels
import run_stage2_a6000 as stage2
from run_a05_matched_time import verified_inputs
from stage3_experiment import free_run, verified_restore
from stage3_inputs import new_run, read_json


EVENTS = ("bonsai44_first", "bonsai45_first", "garden44_first", "garden45_first")
HORIZONS = (0, 99, 299, 499)
FOLDS = ("dev_a", "dev_b")
REGISTRATION = {
    "updates_after_pending_native_event": HORIZONS,
    "min_weighted_pixels_per_fold_at_each_sample": 10,
    "min_contributing_cameras_per_fold_at_each_sample": 3,
    "min_weighted_pixels_to_count_camera": 1,
    "selection_fold_initial_residual_quantile": 0.90,
    "low_position_motion_quantile_among_selected": 0.50,
    "scoring_fold_initial_residual_quantile": 0.75,
    "min_terminal_fraction_of_initial_residual": 0.90,
    "min_confirmed_ids_per_direction": 100,
    "min_fraction_of_terminal_frame_residual_per_direction": 0.05,
    "gate": "Both fold directions in both seeds and both scenes must clear both minima.",
    "residual": "Clamped RGB MSE, weighted by exact native alpha-compositing contributions.",
    "motion": "Sum of actual center displacements over updates 1-99, divided by initial max axis scale.",
    "gradient": "Native L1/DSSIM loss differentiated independently on each development camera. "
                "Position cosine uses pairs of cameras with at least one weighted pixel and nonzero gradient.",
    "scope": "Stable surviving IDs among visible Gaussians. Residual follows rendered support. "
             "This is an observational screen. Correlated residual, overlap and gradients do not isolate a cause.",
}


def probe(run, camera):
    image, _, _, mask = run.views[camera]
    image = image.float() / 255
    colors, alpha, info = run.render(camera)
    with torch.no_grad():
        residual = (colors.clamp(0, 1) - image).square().mean(dim=-1)
        valid = mask if mask is not None else torch.ones_like(residual, dtype=torch.bool)
        residual = residual * valid
        projection = (info["means2d"].detach(), info["conics"].detach())
        geometry = (info["width"], info["height"], info["tile_size"])
        offsets, ids = info["isect_offsets"], info["flatten_ids"]
        opacity = info["opacities"].detach()
        layers, count_alpha = rasterize_num_contributing_gaussians(
            *projection, opacity, offsets, ids, *geometry)
        count_alpha_delta = count_alpha.reshape_as(alpha) - alpha
        count_alpha_max = float(count_alpha_delta.abs().max())
        count_alpha_rmse = float(count_alpha_delta.square().mean().sqrt())
        if count_alpha_rmse > 1e-4 or count_alpha_max > 0.005:
            raise ValueError(f"Contribution count alpha differs from native render: "
                             f"RMSE {count_alpha_rmse:g}, max {count_alpha_max:g}")
        pixel_signals = torch.stack((residual, valid, layers.reshape_as(valid) * valid), dim=-1)

    # d/d feature_i of a pixel-weighted render sum is sum_p weight_i(p) * signal(p).
    features = torch.ones((len(info["gaussian_ids"]), 3), device="cuda", requires_grad=True)
    signals, replay_alpha = rasterize_to_pixels(
        *projection, features, opacity, *geometry, offsets, ids, packed=True)
    weights, = torch.autograd.grad(signals, features, grad_outputs=pixel_signals)
    with torch.no_grad():
        if not torch.equal(replay_alpha, alpha) or not torch.allclose(
            signals[..., :1], alpha, rtol=2e-5, atol=2e-6
        ):
            raise ValueError("Attribution compositor differs from native render")
        expected = (alpha * pixel_signals).sum(dim=(0, 1, 2), dtype=torch.float64)
        measured = weights.sum(dim=0, dtype=torch.float64)
        if not torch.allclose(measured, expected, rtol=2e-5, atol=2e-5):
            raise ValueError(f"Attribution does not conserve residual, alpha and overlap: {measured} vs {expected}")

    l1 = stage2.l1_loss(colors[mask], image[mask]).mean() if mask is not None else (
        stage2.l1_loss(colors, image).mean())
    if mask is not None:
        colors, image = colors * mask[..., None], image * mask[..., None]
    dssim = stage2.ssim_loss(colors.permute(0, 3, 1, 2), image.permute(0, 3, 1, 2))
    gradients = torch.autograd.grad(torch.lerp(l1, dssim, .2), tuple(run.splats.values()))
    rows = info["gaussian_ids"].long()
    magnitudes = torch.stack([g[rows].flatten(start_dim=1).norm(dim=1) if g.ndim > 1
                              else g[rows].abs() for g in gradients], dim=1)
    if not torch.isfinite(magnitudes).all() or not torch.isfinite(weights).all():
        raise ValueError("Nonfinite contribution or gradient")
    position = gradients[list(run.splats).index("means")][rows]
    ledger = {"camera": camera, "pixels": int(valid.sum()), "frame_residual": float(residual.sum(dtype=torch.float64)),
              "overlap_count_alpha_rmse": count_alpha_rmse, "overlap_count_alpha_max_error": count_alpha_max,
              "feature_conservation_expected": expected.tolist(), "feature_conservation_sum": measured.tolist()}
    return rows, weights, magnitudes, position, ledger


def fold_probe(run, cameras):
    count = len(run.lineage.ids)
    weighted = torch.zeros((count, 3), device="cuda")
    grad_squares = torch.zeros((count, len(run.splats)), device="cuda")
    view_hits = torch.zeros(count, device="cuda", dtype=torch.int16)
    unit_sum = torch.zeros((count, 3), device="cuda")
    unit_hits = torch.zeros(count, device="cuda", dtype=torch.int16)
    ledger = []
    for camera in cameras:
        rows, weights, magnitudes, position, record = probe(run, camera)
        visible = weights[:, 1] >= REGISTRATION["min_weighted_pixels_to_count_camera"]
        # Packed projection has exactly one entry per row for this single camera.
        weighted[rows] += weights
        view_hits[rows] += visible
        grad_squares[rows] += magnitudes.square() * visible[:, None]
        norms = position.norm(dim=1)
        defined = visible & (norms > 0)
        unit_sum[rows[defined]] += position[defined] / norms[defined, None]
        unit_hits[rows] += defined
        ledger.append(record)
    hits = unit_hits.float()
    cosine = (unit_sum.square().sum(dim=1) - hits) / (hits * (hits - 1)).clamp_min(1)
    cosine[hits < 2] = float("nan")
    return {"weighted": weighted.cpu().numpy(), "views": view_hits.cpu().numpy(),
            "gradient_rms": (grad_squares / view_hits.clamp_min(1)[:, None]).sqrt().cpu().numpy(),
            "position_cosine": cosine.cpu().numpy(), "cosine_views": unit_hits.cpu().numpy()}, ledger


def record_sample(run, horizon, folds):
    started = time.perf_counter()
    arrays = {"ids": run.lineage.ids.cpu().numpy(), "parents": run.lineage.parents.cpu().numpy()}
    if not np.all(np.diff(arrays["ids"]) > 0):
        raise ValueError("Unexpected lineage order or duplicate ID")
    arrays.update({name: parameter.detach().cpu().numpy() for name, parameter in run.splats.items()})
    report = {"updates": horizon, "step": run.step, "count": len(arrays["ids"]), "sh_degree": run.sh(),
              "gradient_columns": list(run.splats), "folds": {}}
    for fold, cameras in folds.items():
        metrics, report["folds"][fold] = fold_probe(run, cameras)
        arrays.update({f"{fold}_{key}": value for key, value in metrics.items()})
    report["probe_seconds"] = time.perf_counter() - started
    np.savez(run.path / f"sample_{horizon:03}.npz", **arrays)
    stage2.write_json(run.path / f"sample_{horizon:03}.json", report)
    print(f"{run.path.parent.name} step {run.step}: {len(arrays['ids']):,} Gaussians, "
          f"{report['probe_seconds']:.2f} s for probes", flush=True)


def continue_native(run, checkpoint, folds=None):
    verified_restore(run, checkpoint)
    fork_step = run.step
    run.replay_fork()
    if folds is not None:
        record_sample(run, 0, folds)
        start_ids = run.lineage.ids.clone()
        previous = run.splats["means"].detach().clone()
        path_length = torch.zeros_like(previous[:, 0])
    losses = []
    for horizon in range(1, HORIZONS[-1] + 1):
        losses.append(run.update())
        if folds is not None and horizon <= HORIZONS[1]:
            with torch.no_grad():
                current = run.splats["means"].detach()
                path_length += (current - previous).norm(dim=1)
                previous.copy_(current)
            if horizon == HORIZONS[1]:
                if not torch.equal(start_ids, run.lineage.ids):
                    raise ValueError("Lineage changed before the registered movement endpoint")
                np.save(run.path / "position_path_length.npy", path_length.cpu().numpy())
        if folds is not None and horizon in HORIZONS:
            record_sample(run, horizon, folds)
    if run.step - fork_step != HORIZONS[-1] or not torch.isfinite(torch.stack(losses)).all():
        raise ValueError("Incomplete native continuation")
    return {"state_sha256": stage2.tensor_sha(run.compare_tensors()), "next_id": run.lineage.next_id,
            "scheduler": run.scheduler.state_dict(), "step": run.step,
            "loss_sha256": stage2.tensor_sha({"loss": torch.stack(losses)})}


def direction(first, second, available, movement, snapshots, metadata, source, target):
    initial_score = np.quantile(first[0][available], REGISTRATION["selection_fold_initial_residual_quantile"])
    scoring_score = np.quantile(second[0][available], REGISTRATION["scoring_fold_initial_residual_quantile"])
    selected = available & (first[0] >= initial_score)
    threshold = np.quantile(movement[selected], REGISTRATION["low_position_motion_quantile_among_selected"])
    confirmed = (np.all(second >= scoring_score, axis=0)
                 & (second[-1] >= REGISTRATION["min_terminal_fraction_of_initial_residual"] * second[0]))
    terminal_rows, align = snapshots[-1]
    weighted = terminal_rows[f"{target}_weighted"][align, 0]
    denominator = sum(row["frame_residual"] for row in metadata[-1]["folds"][target])

    def summarize(group):
        persistent = group & confirmed
        counts = int(group.sum()), int(persistent.sum())
        with_cosine = persistent & np.isfinite(terminal_rows[f"{target}_position_cosine"][align])
        overlap = terminal_rows[f"{target}_weighted"][align[persistent]]
        rms = terminal_rows[f"{target}_gradient_rms"][align[persistent]]
        return {"selected": counts[0], "confirmed": counts[1],
                "confirmation_rate": counts[1] / counts[0] if counts[0] else None,
                "frame_residual_fraction": float(weighted[persistent].sum(dtype=np.float64) / denominator),
                "terminal_overlapping_layers_median": float(np.median(overlap[:, 2] / overlap[:, 1])) if counts[1] else None,
                "terminal_median_native_gradient_rms": dict(zip(metadata[-1]["gradient_columns"],
                    np.median(rms, axis=0).tolist())) if counts[1] else None,
                "terminal_cosine_rows": int(with_cosine.sum()),
                "terminal_position_cosine_median": float(np.median(
                    terminal_rows[f"{target}_position_cosine"][align[with_cosine]])) if with_cosine.any() else None}

    low = summarize(selected & (movement <= threshold))
    high = summarize(selected & (movement > threshold))
    return {"selection_fold": source, "scoring_fold": target, "eligible": int(available.sum()),
            "selection_residual_threshold": float(initial_score), "scoring_residual_threshold": float(scoring_score),
            "early_motion_threshold": float(threshold), "lower_motion": low, "higher_motion": high,
            "passes": low["confirmed"] >= REGISTRATION["min_confirmed_ids_per_direction"]
            and low["frame_residual_fraction"] >= REGISTRATION["min_fraction_of_terminal_frame_residual_per_direction"]}


def analyze_fork(path):
    metadata = [read_json(path / f"sample_{h:03}.json") for h in HORIZONS]
    raw = [np.load(path / f"sample_{h:03}.npz") for h in HORIZONS]
    try:
        return analyze_samples(path, raw, metadata)
    finally:
        for sample in raw:
            sample.close()


def analyze_samples(path, raw, metadata):
    ids = raw[0]["ids"]
    surviving = ids
    for sample in raw[1:]:
        surviving = np.intersect1d(surviving, sample["ids"], assume_unique=True)
    snapshots = [(sample, np.searchsorted(sample["ids"], surviving)) for sample in raw]
    scale = np.exp(raw[0]["scales"][snapshots[0][1]].max(axis=1))
    movement = np.load(path / "position_path_length.npy")[snapshots[0][1]] / scale
    residuals, available = {}, np.ones(len(surviving), dtype=bool)
    for fold in FOLDS:
        weighted = np.stack([sample[f"{fold}_weighted"][align] for sample, align in snapshots])
        hits = np.stack([sample[f"{fold}_views"][align] for sample, align in snapshots])
        available &= np.all((weighted[..., 1] >= REGISTRATION["min_weighted_pixels_per_fold_at_each_sample"])
                            & (hits >= REGISTRATION["min_contributing_cameras_per_fold_at_each_sample"]), axis=0)
        residuals[fold] = np.divide(weighted[..., 0], weighted[..., 1], out=np.zeros_like(weighted[..., 0]),
                                    where=weighted[..., 1] > 0)
    if not available.any() or not np.isfinite(movement).all():
        raise ValueError("Invalid visible cohort or movement")
    psnr = [{fold: -10 * math.log10(sum(r["frame_residual"] for r in record["folds"][fold])
                                    / sum(r["pixels"] for r in record["folds"][fold])) for fold in FOLDS}
            for record in metadata]
    return {"initial_count": len(ids), "surviving_on_all_samples": len(surviving), "dev_psnr_db": psnr,
            "directions": [direction(residuals[source], residuals[target], available, movement, snapshots, metadata,
                                     source, target) for source, target in (FOLDS, FOLDS[::-1])]}


def write_report(output, summary):
    lines = ["# A05-Abs optimization stagnation screen", "",
             "| Fork | Fold direction | Eligible IDs | Lower motion confirmed / selected | Higher motion confirmed / selected | Terminal full-frame residual share, lower / higher | Gate |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for label, fork in summary.items():
        for row in fork["directions"]:
            low, high = row["lower_motion"], row["higher_motion"]
            lines.append(f"| {label} | {row['selection_fold']} → {row['scoring_fold']} | {row['eligible']:,} | "
                         f"{low['confirmed']:,} / {low['selected']:,} | {high['confirmed']:,} / {high['selected']:,} | "
                         f"{low['frame_residual_fraction']:.2%} / {high['frame_residual_fraction']:.2%} | "
                         f"{'Pass' if row['passes'] else 'Below threshold'} |")
    passed = sum(row["passes"] for fork in summary.values() for row in fork["directions"])
    total = sum(len(fork["directions"]) for fork in summary.values())
    lines += ["", f"{passed}/{total} directions met the registered threshold of at least 100 IDs and 5% of terminal "
              "full-frame residual in the lower-motion group. The direction pairs share the same training trajectory.",
              "", "Snapshots use the native optimizer, topology and camera order. The official benchmark views stayed "
              "sealed. Each probed replay reproduced the paired unprobed replay's final state and per-update losses exactly.",
              "", "Residual is assigned through the same alpha-compositing weights used in the RGB render. "
              "It follows each Gaussian's footprint and can be shared with nearby Gaussians. Higher-motion survivors "
              "provide an observational comparison. This screen leaves causality and behavior over longer runs open.",
              "", "Gradient, overlap, visibility and all parameter snapshots are recorded in the fork artifacts. "
              "The four samples are at trainer steps 600, 699, 899 and 1099. The native spherical-harmonic phase changes before the last sample."]
    stage2.write_json(output / "summary.json", summary)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    specs = {}
    for label in EVENTS:
        archive = "relocation_replication_20261129" if "44" in label else "split_event_screen_20261129"
        event = stage2.REPO / "results" / archive / label
        receipt = read_json(event / "input.json")
        specs[label] = {"event": str(event), "receipt_sha256": stage2.sha(event / "input.json"),
                        "input_files": receipt["files"]}
    stage2.write_json(output / "protocol.json", {**REGISTRATION, "events": specs, "runner_sha256": stage2.sha(Path(__file__))})
    stage2.write_json(output / "environment.json", stage2.configure_runtime(pilot=False))
    summary = {}
    for label, spec in specs.items():
        event = Path(spec["event"])
        if stage2.sha(event / "input.json") != spec["receipt_sha256"]:
            raise ValueError("Registered input receipt changed")
        receipt = read_json(event / "input.json")
        context, settings = verified_inputs(output, receipt, event)
        root = output / label
        root.mkdir()
        folds = dict(zip(FOLDS, (context["dev"][::2], context["dev"][1::2])))
        if receipt["seed"] == 44:
            archived = read_json(event / "registration" / "plan.json")["views"]
            if any(cameras != archived[fold] for fold, cameras in folds.items()):
                raise ValueError("Development folds changed")
        checkpoint = event / "fork_pre_refine.pt"
        replays = {}
        for arm in ("probed", "unprobed"):
            run = new_run(root / arm, context, settings)
            replays[arm] = continue_native(run, checkpoint, folds if arm == "probed" else None)
            free_run(run)
            del run
        stage2.write_json(root / "paired_replay.json", replays)
        if replays["probed"] != replays["unprobed"]:
            raise ValueError(f"{label}: diagnostics perturbed native training")
        summary[label] = analyze_fork(root / "probed")
        stage2.write_json(root / "summary.json", summary[label])
        print(f"{label}: exact unprobed replay match", flush=True)
        del context
    write_report(output, summary)


if __name__ == "__main__":
    main()
