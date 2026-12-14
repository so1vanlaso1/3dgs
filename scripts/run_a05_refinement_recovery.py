"""Measure ordinary A05-Abs refinement on fixed development-view image tiles."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ["GSPLAT_ORDERED_RASTER_BACKWARD"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn.functional import avg_pool2d

from gsplat.cuda._wrapper import rasterize_num_contributing_gaussians, rasterize_to_pixels
import gsplat.strategy.default as native_ops
import run_stage2_a6000 as stage2
from stage3_experiment import free_run, verified_restore
from stage3_inputs import context_for, new_run, read_json


EVENTS = (600, 700, 800, 2900, 3000, 3100)
OFFSETS = (0, 1, 5, 10, 25, 50, 99)
SCENES = ("bonsai", "garden")
SEEDS = (42, 43)
TILE = 32
DOSE_MIN = {"split": 0.01, "prune": 0.001, "reset": 0.03}
MATERIAL = 0.02
END = EVENTS[-1] + OFFSETS[-1]
STAGES = {"split": ("pre", "grown"), "prune": ("grown", "pruned"),
          "reset": ("pruned", "h000")}


def tile_sums(pixels):
    return avg_pool2d(pixels[None], TILE, stride=TILE, ceil_mode=True, divisor_override=1)[0]


class Probes:
    def __init__(self, context):
        self.views = []
        cameras = context["dev"]
        self.folds = {"dev_a": cameras[::2], "dev_b": cameras[1::2]}
        self.tile_camera, self.pixels, self.area, self.texture = [], [], [], []
        for camera in cameras:
            image, _, _, mask = context["views"][camera]
            target = image[0].float() / 255
            h, w = target.shape[:2]
            valid = mask[0] if mask is not None else torch.ones((h, w), device="cuda", dtype=torch.bool)
            texture = torch.zeros_like(target[..., 0])
            texture[:, 1:] += (target[:, 1:] - target[:, :-1]).abs().mean(-1) * (valid[:, 1:] & valid[:, :-1])
            texture[1:] += (target[1:] - target[:-1]).abs().mean(-1) * (valid[1:] & valid[:-1])
            stats = tile_sums(torch.stack((valid, torch.ones_like(valid), texture))).flatten(1).cpu().numpy()
            self.tile_camera.extend([camera] * stats.shape[1])
            self.pixels.extend(stats[0])
            self.area.extend(stats[1])
            self.texture.extend(stats[2] / stats[0].clip(min=1))
            self.views.append((camera, target, valid))
        self.tile_camera = np.asarray(self.tile_camera)
        self.pixels = np.asarray(self.pixels)
        self.area = np.asarray(self.area)
        self.texture = np.asarray(self.texture)
        self.count_alpha_rmse_max = 0.0
        self.count_alpha_pixel_max = 0.0
        self.rgb_probes = 0
        self.auxiliary_probes = 0

    @torch.no_grad()
    def observe(self, run, dose=None, covariates=False, child_range=None):
        all_views = []
        for camera, target, valid in self.views:
            rgb, alpha, info = run.render(camera)
            error = (rgb[0].clamp(0, 1) - target).square().mean(-1)
            signals = {"mse": error}
            if covariates or child_range is not None:
                rows = info["gaussian_ids"].long()
                projection = (info["means2d"], info["conics"], info["opacities"])
                geometry = (info["width"], info["height"], info["tile_size"])
                offsets, ids = info["isect_offsets"], info["flatten_ids"]
                unit = torch.ones(len(rows), device="cuda")
                features = [unit, unit, unit]
                if covariates:
                    features[0] = dose[rows].float() if dose is not None else torch.zeros_like(unit)
                    features[1] = info["radii"].float().prod(dim=-1).sqrt()
                    layers, count_alpha = rasterize_num_contributing_gaussians(*projection, offsets, ids, *geometry)
                    difference = count_alpha.reshape_as(alpha) - alpha
                    rms = float(difference.square().mean().sqrt())
                    worst = float(difference.abs().max())
                    self.count_alpha_rmse_max = max(self.count_alpha_rmse_max, rms)
                    self.count_alpha_pixel_max = max(self.count_alpha_pixel_max, worst)
                    if rms > 1e-4 or worst > 0.005:
                        raise ValueError(f"Contributor overlap alpha does not match RGB alpha: {rms:g}, {worst:g}")
                    signals["overlap"] = layers.reshape_as(valid)
                else:
                    start, end = child_range
                    lineage = run.lineage.ids[rows]
                    features[0] = ((lineage >= start) & (lineage < end)).float()
                    features[1] = (lineage < start).float()
                replay, replay_alpha = rasterize_to_pixels(
                    *projection[:2], torch.stack(features, dim=1), projection[2],
                    *geometry, offsets, ids, packed=True,
                )
                if not torch.equal(replay_alpha, alpha) or not torch.allclose(
                    replay[..., 2:], alpha, rtol=2e-5, atol=2e-6
                ):
                    raise ValueError("Auxiliary feature raster differs from native compositing")
                self.auxiliary_probes += 1
                signals["alpha"] = alpha[0, ..., 0]
                if covariates:
                    signals["dose"] = replay[0, ..., 0]
                    signals["radius"] = replay[0, ..., 1]
                else:
                    young, earlier = replay[0, ..., :2].unbind(-1)
                    if not torch.allclose(young + earlier, signals["alpha"], rtol=2e-5, atol=2e-6):
                        raise ValueError("Birth cohort weights do not recover total alpha")
                    signals.update(young_weight=young, young_error=young * error, older_error=earlier * error)
            scores = tile_sums(torch.stack(tuple(signals.values())) * valid).flatten(1).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite tile statistics")
            self.rgb_probes += 1
            all_views.append(scores)
        return dict(zip(signals, np.concatenate(all_views, axis=1), strict=True))

    def grid(self):
        return dict(camera=self.tile_camera, pixels=self.pixels, area=self.area, texture=self.texture)


class NativeObserver:
    def __init__(self, run, probes):
        self.run = run
        self.probes = probes
        self.episodes = {}
        self.prior = {}
        self.active = None
        self.original = run.strategy._apply_refinement

    def apply(self, params, optimizers, state, step, scene=None):
        if step not in EVENTS:
            return self.original(params, optimizers, state, step, scene=scene)

        run = self.run
        if step not in self.prior:
            raise ValueError("Missing pre-event residual trajectory")
        directory = run.path.parent / f"step_{step}"
        directory.mkdir()
        run.save(directory / "before.pt", "before_refinement")
        start_ids = run.lineage.ids.cpu().numpy()
        first_child = run.lineage.next_id
        frames = {"prior": self.prior.pop(step)}
        actions = {}
        stock_select = scene.on_growth_selection
        stock_prune = run.strategy._prune_gs
        stock_remove = native_ops.remove
        stock_reset = native_ops.reset_opa

        def on_growth(step, target, candidates, score, duplicate_mask, split_mask):
            stock_select(step, target, candidates, score, duplicate_mask, split_mask)
            if duplicate_mask.any():
                raise ValueError("Registered native policy unexpectedly cloned Gaussians")
            frames["pre"] = self.probes.observe(run, split_mask, covariates=True)
            actions["split"] = scene.ids[split_mask].cpu().numpy()

        def remove(**kwargs):
            mask = kwargs["mask"]
            frames["grown"] = self.probes.observe(run, mask, covariates=True)
            actions["prune"] = scene.ids[mask].cpu().numpy()
            return stock_remove(**kwargs)

        def prune(*args, **kwargs):
            result = stock_prune(*args, **kwargs)
            if "grown" not in frames:
                frames["grown"] = self.probes.observe(run, covariates=True)
                actions["prune"] = np.array([], dtype=np.int64)
            return result

        def reset(**kwargs):
            limit = torch.logit(torch.tensor(kwargs["value"])).item()
            mask = params["opacities"].detach().flatten() > limit
            frames["pruned"] = self.probes.observe(run, mask, covariates=True)
            actions["reset"] = scene.ids[mask].cpu().numpy()
            return stock_reset(**kwargs)

        with ExitStack() as scope:
            scope.enter_context(patch.object(scene, "on_growth_selection", on_growth))
            scope.enter_context(patch.object(run.strategy, "_prune_gs", prune))
            scope.enter_context(patch.object(native_ops, "remove", remove))
            scope.enter_context(patch.object(native_ops, "reset_opa", reset))
            result = self.original(params, optimizers, state, step, scene=scene)

        if step % run.proto.reset_every == 0 and "reset" not in actions:
            raise ValueError("Scheduled opacity reset was missed")
        child_range = (first_child, scene.next_id)
        if child_range[1] - child_range[0] != 2 * len(actions["split"]):
            raise ValueError("Native split lineage does not reconcile")
        frames["h000"] = self.probes.observe(run, child_range=child_range)
        if "pruned" not in frames:
            frames["pruned"] = {"mse": frames["h000"]["mse"]}
        np.savez_compressed(directory / "lineage.npz", start_ids=start_ids, ids=scene.ids.cpu().numpy(),
                            parents=scene.parents.cpu().numpy(), **actions)
        stage2.write_json(directory / "event.json", {
            "step": step, "child_id_range": child_range, "birth_step": step,
            "count_before": len(start_ids), "count_after": len(scene.ids),
            "counts": {name: len(ids) for name, ids in actions.items()},
            "checkpoint_sha256": stage2.sha(directory / "before.pt"),
        })
        self.active = (step, directory, frames, child_range)
        return result

    def after_update(self):
        step = self.run.step
        if step + 25 in EVENTS:
            self.prior[step + 25] = self.probes.observe(self.run)
        if self.active is None:
            return
        event, directory, frames, child_range = self.active
        horizon = step - event
        if horizon > 0 and horizon in OFFSETS:
            frames[f"h{horizon:03d}"] = self.probes.observe(self.run, child_range=child_range)
        if horizon == OFFSETS[-1]:
            np.savez_compressed(directory / "tiles.npz", **{
                f"{frame}_{key}": value for frame, signals in frames.items() for key, value in signals.items()
            })
            self.episodes[event] = step
            self.active = None
            print(f"{self.run.path.parent.name}: step {event} through +{horizon} complete", flush=True)


def digest(run):
    rng = stage2.capture_rng()
    return {
        "tensors": stage2.tensor_sha(run.compare_tensors()),
        "history": run.state["growth_history"], "next_id": run.lineage.next_id,
        "scheduler": run.scheduler.state_dict(), "step": run.step,
        "gpu_cpu_rng": stage2.tensor_sha({"cpu": rng["torch_cpu"], "cuda": rng["torch_cuda"],
                                        "numpy": rng["numpy"][1]}),
        "other_rng": repr((rng["python"], rng["numpy"][2:])),
    }


def collect(root, scene, seed):
    directory = root / f"{scene}{seed}"
    if (directory / "verification.json").exists():
        return
    directory.mkdir()
    context = context_for(root, scene, seed)
    cameras = root / f"inputs_{scene}"
    split = read_json(cameras / "splits.json")
    sealed = set(split["official_test"])
    if sealed.intersection(context["dev"]) or sealed.intersection(context["order"]):
        raise ValueError("Official test exposure")
    if set(context["dev"]).intersection(context["order"]):
        raise ValueError("Development cameras in the training stream")
    stage2.write_json(directory / "inputs.json", {
        "identity": context["identity"], "order_sha256": stage2.sha(context["order_file"]),
        "split_sha256": stage2.sha(cameras / "splits.json"),
        "dev": context["dev"], "sealed": sorted(sealed),
    })
    probes = Probes(context)
    np.savez_compressed(directory / "grid.npz", **probes.grid())
    run = new_run(directory / "native", context)
    observer = NativeObserver(run, probes)
    losses = []
    started = time.perf_counter()
    with patch.object(run.strategy, "_apply_refinement", observer.apply):
        while run.step < END:
            losses.append(run.update())
            observer.after_update()
    if set(observer.episodes) != set(EVENTS):
        raise ValueError("Incomplete event coverage")
    measured = torch.stack(losses).cpu().numpy()
    if not np.isfinite(measured).all():
        raise ValueError("Invalid optimizer losses")
    observed_state = digest(run)
    free_run(run)
    del observer, run, losses
    torch.cuda.empty_cache()

    reference = new_run(directory / "unprobed", context)
    first = directory / f"step_{EVENTS[0]}" / "before.pt"
    verified_restore(reference, first)
    reference.replay_fork()
    repeated = []
    while reference.step < END:
        repeated.append(reference.update())
    repeated = torch.stack(repeated).cpu().numpy()
    if not np.array_equal(measured[EVENTS[0] + 1:], repeated) or digest(reference) != observed_state:
        raise ValueError("Instrumentation changed the native loss or end state")
    free_run(reference)
    np.save(directory / "native_train_loss.npy", measured)
    np.save(directory / "unprobed_train_loss.npy", repeated)
    hashes = {str(path.relative_to(directory)): stage2.sha(path) for path in directory.rglob("*")
              if path.is_file() and ("step_" in path.parent.name or path.suffix == ".npy"
                                     or path.name in {"grid.npz", "inputs.json"})}
    stage2.write_json(directory / "verification.json", {
        "verified_replay_updates": len(repeated), "terminal_state_sha256": observed_state["tensors"],
        "identical_optimizer_losses_and_state": True, "rgb_camera_probes": probes.rgb_probes,
        "auxiliary_camera_probes": probes.auxiliary_probes,
        "overlap_count_alpha_rmse_max": probes.count_alpha_rmse_max,
        "overlap_count_alpha_pixel_max": probes.count_alpha_pixel_max,
        "seconds_including_probes": time.perf_counter() - started, "artifact_sha256": hashes,
    })
    print(f"{scene}{seed}: {len(repeated)} optimizer losses and terminal state reproduced exactly", flush=True)


def match_tiles(grid, data, operation):
    source, _ = STAGES[operation]
    count = grid["pixels"].clip(min=1)
    pre = data["pre_mse"] / count
    alpha = data["pre_alpha"] / count
    dose = data[f"{source}_dose"] / count
    covariates = np.column_stack((
        pre, alpha, data["pre_overlap"] / count,
        data["pre_radius"] / data["pre_alpha"].clip(min=1e-7), grid["texture"],
        (data["pre_mse"] - data["prior_mse"]) / count,
    ))
    eligible = (grid["pixels"] >= .75 * grid["area"]) & (alpha >= .1)
    pairs, residuals = [], []
    for camera in np.unique(grid["camera"]):
        rows = np.flatnonzero(eligible & (grid["camera"] == camera))
        if len(rows) < 4:
            continue
        upper, lower = np.quantile(dose[rows], (.75, .5))
        treated = rows[dose[rows] >= max(upper, DOSE_MIN[operation])]
        controls = rows[dose[rows] <= lower]
        if not len(treated) or not len(controls):
            continue
        q25, q75 = np.quantile(covariates[rows], (.25, .75), axis=0)
        scale = np.maximum(q75 - q25, [1e-6, 1e-3, .05, .1, 1e-4, 1e-6])
        difference = (covariates[treated, None] - covariates[controls]) / scale
        distance = np.sqrt(np.mean(difference ** 2, axis=-1))
        allowed = ((np.abs(difference).max(axis=-1) <= 1.25) & (distance <= .5)
                   & (dose[controls] <= .25 * dose[treated, None]))
        left, right = linear_sum_assignment(np.where(allowed, distance, 1e6))
        valid = allowed[left, right]
        pairs.extend(zip(treated[left[valid]], controls[right[valid]], strict=True))
        residuals.extend(difference[left[valid], right[valid]])
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2), np.asarray(residuals).reshape(-1, 6)


def aggregate(grid, data, pairs, balance, cameras, operation):
    source, outcome = STAGES[operation]
    mask = np.isin(grid["camera"][pairs[:, 0]], cameras)
    used = pairs[mask]
    if not len(used):
        return {"pairs": 0, "cameras": 0, "qualifies": False}
    left, right = used.T
    denominator = grid["pixels"].clip(min=1)
    baseline = data["pre_mse"] / denominator
    pre_mean = float(baseline[left].mean())
    floor = MATERIAL * pre_mean

    def metrics(before, after):
        delta = (data[f"{after}_mse"] - data[f"{before}_mse"]) / denominator
        exposed = float(delta[left].mean())
        other = float(delta[right].mean())
        return {"exposed_delta": exposed, "matched_delta": other, "difference_in_differences": exposed - other}

    immediate = metrics(source, outcome)
    horizon = {str(h): metrics("pre", f"h{h:03d}") for h in OFFSETS}
    camera_count = len(np.unique(grid["camera"][left]))
    qualifies = (len(left) >= 20 and camera_count >= 3 and immediate["difference_in_differences"] >= floor
                 and all(min(horizon[str(h)]["exposed_delta"], horizon[str(h)]["difference_in_differences"])
                         >= floor for h in (25, 50)))
    return {"pairs": len(left), "cameras": camera_count, "pre_exposed_mse": pre_mean,
            "pre_control_mse": float(baseline[right].mean()),
            "exposed_dose": float((data[f"{source}_dose"] / denominator)[left].mean()),
            "control_dose": float((data[f"{source}_dose"] / denominator)[right].mean()),
            "mean_signed_balance_iqr": balance[mask].mean(axis=0).tolist(),
            "median_abs_balance_iqr": np.median(np.abs(balance[mask]), axis=0).tolist(),
            "material_mse": floor, "immediate": immediate, "horizons": horizon, "qualifies": bool(qualifies)}


def analyze(root):
    summary = {}
    for scene in SCENES:
        for seed in SEEDS:
            label = f"{scene}{seed}"
            folder = root / label
            verification = read_json(folder / "verification.json")
            for file, expected in verification["artifact_sha256"].items():
                if stage2.sha(folder / file) != expected:
                    raise ValueError(f"{label}/{file} changed after the replay audit")
            cameras = read_json(folder / "inputs.json")["dev"]
            folds = {"dev_a": cameras[::2], "dev_b": cameras[1::2]}
            with np.load(folder / "grid.npz") as grid_file:
                grid = dict(grid_file)
            summary[label] = {}
            for step in EVENTS:
                directory = folder / f"step_{step}"
                event = read_json(directory / "event.json")
                with np.load(directory / "tiles.npz") as tile_file:
                    data = dict(tile_file)
                local = {"metadata": event, "folds": {}}
                matches = {}
                for operation in event["counts"]:
                    matches[operation] = match_tiles(grid, data, operation)
                np.savez_compressed(directory / "matches.npz", **{
                    key: value for op, (pairs, balance) in matches.items()
                    for key, value in ((op, pairs), (f"{op}_balance", balance))
                })
                for fold, camera_ids in folds.items():
                    mask = np.isin(grid["camera"], camera_ids)
                    valid_pixels = float(grid["pixels"][mask].sum())
                    names = ["prior", "pre", "grown", "pruned", *(f"h{h:03d}" for h in OFFSETS)]
                    mse = {name: float(data[f"{name}_mse"][mask].sum(dtype=np.float64) / valid_pixels)
                           for name in names}
                    area = {}
                    for h in OFFSETS:
                        key = f"h{h:03d}"
                        young = float(data[f"{key}_young_error"][mask].sum(dtype=np.float64))
                        mass = float(data[f"{key}_young_weight"][mask].sum(dtype=np.float64))
                        area[str(h)] = {
                            "residual_share": young / (mse[key] * valid_pixels),
                            "compositing_weight_share": mass / valid_pixels,
                            "mse_under_child_support": young / mass if mass > 0 else None,
                        }
                    local["folds"][fold] = {
                        "mse": mse, "psnr": {key: -10 * math.log10(value) for key, value in mse.items()},
                        "child_cohort": area,
                        "matched": {op: aggregate(grid, data, pairs, balance, camera_ids, op)
                                    for op, (pairs, balance) in matches.items()},
                    }
                summary[label][str(step)] = local
    selections = {}
    for scene in SCENES:
        for step in EVENTS:
            for family, operations in (("topology", ("split", "prune")), ("reset", ("reset",))):
                eligible = [op for op in operations if all(
                    fold["matched"].get(op, {}).get("qualifies", False)
                    for seed in SEEDS for fold in summary[f"{scene}{seed}"][str(step)]["folds"].values()
                )]
                if eligible:
                    selections.setdefault(f"{scene}_{family}", {"event": step, "operations": eligible})
    result = {"runs": summary, "d3_selections": selections}
    stage2.write_json(root / "d1_d2.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("collect", "analyze"), default="collect")
    args = parser.parse_args()
    root = args.output.resolve()
    if args.mode == "collect":
        root.mkdir(exist_ok=True)
        stage2.configure_runtime(pilot=False)
        stage2.write_json(root / "environment.json", stage2.environment(require_a6000=False))
        stage2.write_json(root / "protocol.json", {
            "event_steps": EVENTS, "post_offsets": OFFSETS, "prior_offset": -25, "scenes": SCENES,
            "seeds": SEEDS, "tile_pixels_per_side": TILE, "material_fraction": MATERIAL,
            "minimum_mean_doses": DOSE_MIN, "probe_only": True, "sealed_official_test": True,
            "minimum_matches": 20, "minimum_matched_cameras": 3, "minimum_valid_fraction": .75,
            "minimum_alpha": .1, "maximum_rms_distance_iqr": .5, "maximum_component_distance_iqr": 1.25,
            "latest_native_step": END, "d3_horizon": OFFSETS[-1], "runner_sha256": stage2.sha(Path(__file__)),
        })
        for scene in SCENES:
            for seed in SEEDS:
                collect(root, scene, seed)
                torch.cuda.empty_cache()
    result = analyze(root)
    print(f"D3 gate selected {result['d3_selections']}", flush=True)


if __name__ == "__main__":
    main()
