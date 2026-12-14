"""Dataset audit, CUDA preflight and one A05-Abs run for run_a05_mip360.py."""

import argparse
import hashlib
import importlib.util
import math
import os
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

import imageio.v3 as imageio
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from gsplat import export_splats, rasterization
from gsplat.strategy import BudgetStrategy
from simple_trainer import Config, Runner
from run_a05_mip360 import archive_url, read_json, sha256, write_csv, write_json

FPS_WIDTH, FPS_HEIGHT = 1920, 1080
FPS_WARMUP, FPS_REPEATS = 3, 10
QUALITY = ("psnr", "ssim", "lpips_alex", "lpips_vgg")


def preflight(output):
    import importlib.metadata as metadata

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    from gsplat.cuda._backend import _C

    if _C is None:
        raise RuntimeError("gsplat CUDA extension did not load")
    means = torch.tensor([[0.0, 0.0, 3.0]], device="cuda", requires_grad=True)
    rgb, _, info = rasterization(
        means, torch.tensor([[1.0, 0, 0, 0]], device="cuda"),
        torch.full((1, 3), 0.1, device="cuda"), torch.full((1,), 0.5, device="cuda"),
        torch.ones((1, 3), device="cuda"), torch.eye(4, device="cuda")[None],
        torch.tensor([[[32.0, 0, 16], [0, 32.0, 16], [0, 0, 1]]], device="cuda"),
        32, 32, packed=True, absgrad=True,
    )
    rgb.sum().backward()
    if info["means2d"].absgrad is None or not torch.isfinite(means.grad).all():
        raise RuntimeError("AbsGrad CUDA preflight failed")
    torch.cuda.synchronize()
    for backbone in ("alex", "vgg"):
        LearnedPerceptualImagePatchSimilarity(net_type=backbone, normalize=True).eval()
    write_json(output, {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "") or ""),
        "capability": list(torch.cuda.get_device_capability(0)),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch_cuda": torch.version.cuda,
        "packages": {name: metadata.version(name) for name in
                     ("torch", "torchvision", "torchmetrics", "pycolmap", "numpy", "imageio")},
        "fused_ssim": importlib.util.find_spec("fused_ssim") is not None,
    })


def audit_dataset(data, scene, factor, output):
    from datasets.colmap import Parser

    prepared = read_json(data / "dataset_manifest.json")
    if (prepared["scene"], prepared["source_image_factor"], prepared["source_url"]) != (
        scene, factor, archive_url(scene)
    ):
        raise ValueError(f"Unexpected dataset provenance in {data}")
    parser = Parser(str(data), factor=1, test_every=8)
    if len(parser.image_names) != prepared["images"] or len(parser.points) != prepared["points"]:
        raise ValueError(f"Prepared COLMAP image or point count changed in {data}")
    if len(parser.image_names) < 9:
        raise ValueError(f"Too few registered images in {data}")
    manifest = {
        "scene": scene, "factor": factor, "source_url": prepared["source_url"],
        "points": len(parser.points),
        "colmap_sha256": {p.name: sha256(p) for p in sorted((data / "sparse/0").glob("*.bin"))},
        "views": [
            {"name": name, "sha256": sha256(Path(path)),
             "split": "test" if index % 8 == 0 else "train",
             "camera_width": parser.imsize_dict[camera_id][0],
             "camera_height": parser.imsize_dict[camera_id][1]}
            for index, (name, path, camera_id) in enumerate(
                zip(parser.image_names, parser.image_paths, parser.camera_ids))
        ],
    }
    if not {"cameras.bin", "images.bin", "points3D.bin"} <= manifest["colmap_sha256"].keys():
        raise ValueError(f"Incomplete binary COLMAP model in {data}")
    write_json(output, manifest)


class BenchmarkRunner(Runner):
    def __init__(self, cfg, development_every=None):
        super().__init__(0, 0, 1, cfg)
        self.output = Path(cfg.result_dir)
        if development_every is not None:
            indices = np.arange(len(self.parser.image_names))
            test = indices[::cfg.test_every]
            train = indices[indices % cfg.test_every != 0]
            if not (np.array_equal(train, self.trainset.indices)
                    and np.array_equal(test, self.valset.indices)):
                raise ValueError("Development split requires the standard Mip-NeRF 360 split")
            development = np.arange(len(train)) % development_every == 0
            if not development.any() or development.all():
                raise ValueError("Development split needs both training and validation views")
            self.trainset.indices = train[~development]
            self.valset.indices = train[development]
            write_json(self.output / "development_split.json", {
                label: [self.parser.image_names[i] for i in subset]
                for label, subset in (("train", self.trainset.indices),
                                      ("development", self.valset.indices), ("test", test))
            })
        self.vgg = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).eval()
        self.lpips.eval()
        self.evaluations = []
        self.training_allocated = 0
        self.training_reserved = 0
        torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def eval(self, step, stage="val", *, save_images=True, train_seconds=None, target_seconds=None):
        self.training_allocated = max(self.training_allocated, torch.cuda.max_memory_allocated())
        self.training_reserved = max(self.training_reserved, torch.cuda.max_memory_reserved())
        updates = step + 1
        final = updates == self.cfg.max_steps
        sh_degree = min(step // self.cfg.sh_degree_interval, self.cfg.sh_degree)
        rows = []
        timing_views = []
        self.vgg.to(self.device)
        for i, data in enumerate(self.valset):
            index = self.valset.indices[i]
            pixels = data["image"]
            if pixels.ndim != 3 or pixels.shape[-1] != 3:
                raise ValueError(f"Expected decoded RGB at camera index {index}")
            height, width = pixels.shape[:2]
            gt = pixels.to(self.device).float().permute(2, 0, 1)[None] / 255
            pose = data["camtoworld"][None].to(self.device)
            intrinsics = data["K"][None].to(self.device)
            masks = data.get("mask")
            if masks is not None:
                masks = masks[None].to(self.device)
            render, _, _ = self.stage.render(
                self.scene.id, camtoworlds=pose, Ks=intrinsics, width=width, height=height,
                sh_degree=sh_degree, near_plane=self.cfg.near_plane, far_plane=self.cfg.far_plane,
                masks=masks,
            )
            render = render.clamp(0, 1)
            rgb = render.permute(0, 3, 1, 2)
            rows.append({
                "name": self.parser.image_names[index],
                "width": width, "height": height,
                "decoded_rgb_sha256": hashlib.sha256(pixels.byte().numpy().tobytes()).hexdigest(),
                "psnr": self.psnr(rgb, gt).item(), "ssim": self.ssim(rgb, gt).item(),
                "lpips_alex": self.lpips(rgb, gt).item(), "lpips_vgg": self.vgg(rgb, gt).item(),
            })
            if final and i in (0, len(self.valset) // 2, len(self.valset) - 1):
                scale = min(FPS_WIDTH / width, FPS_HEIGHT / height)
                fitted = intrinsics.clone()
                fitted[:, :2, :] *= scale
                fitted[:, 0, 2] += (FPS_WIDTH - width * scale) / 2
                fitted[:, 1, 2] += (FPS_HEIGHT - height * scale) / 2
                timing_views.append((pose, fitted))
            if final and save_images:
                prediction = render[0].mul(255).round().byte().cpu().numpy()
                imageio.imwrite(self.output / "renders" / f"{i:04d}.png",
                                np.concatenate((pixels.byte().numpy(), prediction), axis=1))

        self.vgg.cpu()
        write_csv(self.output / "stats" / f"views_{updates:05}.csv", rows)
        metrics = {key: mean(row[key] for row in rows) for key in QUALITY}
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Nonfinite held-out metrics at update {updates}")
        result = {
            "updates": updates, "sh_degree": sh_degree, "views": len(rows), **metrics,
            "gaussians": len(self.splats["means"]), "training_seconds": train_seconds,
            "peak_allocated_bytes": self.training_allocated,
            "peak_reserved_bytes": self.training_reserved,
        }
        if final:
            result["render_fps_1080p"] = self.render_fps(timing_views, sh_degree)
        self.evaluations.append(result)
        write_json(self.output / "stats" / f"metrics_{updates:05}.json", result)
        print(f"Evaluation {updates}: {metrics} with {result['gaussians']:,} Gaussians", flush=True)
        if not final:
            # Do not carry validation-only cached allocations into the next training interval.
            del pixels, gt, pose, intrinsics, masks, render, rgb
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def render_fps(self, views, sh_degree):
        milliseconds = []
        for pose, intrinsics in views:
            def render():
                return self.stage.render(
                    self.scene.id, camtoworlds=pose, Ks=intrinsics, sh_degree=sh_degree,
                    width=FPS_WIDTH, height=FPS_HEIGHT, near_plane=self.cfg.near_plane,
                    far_plane=self.cfg.far_plane,
                )

            for _ in range(FPS_WARMUP):
                render()
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(FPS_REPEATS):
                render()
            stop.record()
            stop.synchronize()
            milliseconds.append(start.elapsed_time(stop) / FPS_REPEATS)
        return 1000 / median(milliseconds)


def run(spec_path, data, output):
    spec = read_json(spec_path)
    steps, cap = spec["steps"], spec["cap"]
    development_every = spec.get("development_every")
    if development_every is not None and (
        type(development_every) is not int or development_every < 2
    ):
        raise ValueError("development_every must be an integer of at least two")
    strategy = BudgetStrategy(
        cap_max=cap, refine_start_iter=spec["refine_start"],
        refine_stop_iter=spec["refine_stop"], refine_every=spec["refine_every"],
        reset_every=spec.get("reset_every", 3000), absgrad=True, grow_grad2d=0.0008, prune_opa=0.005,
        split_mode="long_axis", clone_policy="split", split_distance=0.45,
        opacity_reduction=0.6, gradient_weight=1.0, error_weight=1.0,
        edge_weight=0.25, top_contributors=4, score_every=spec.get("score_every", 10),
        fallback_rank="off",
        **spec.get("recycling", {}),
        **spec.get("allocation", {}),
    )
    if strategy.compression_schedule and (
        strategy.compression_schedule[-1][0] >= steps
        or strategy.refine_stop_iter != strategy.compression_schedule[-1][0] + 1
    ):
        raise ValueError("Compression must finish before training ends and at the last refinement")
    optimizer_mode = spec.get("optimizer", "adam")
    if optimizer_mode not in ("adam", "sparse", "visible"):
        raise ValueError(f"Unsupported optimizer mode: {optimizer_mode}")
    cfg = Config(
        seed=spec["seed"], independent_sampling=True, record_experiment=True,
        measure_training_time=True, disable_viewer=True, disable_video=True,
        data_dir=str(data), result_dir=str(output), data_factor=1, test_every=8,
        max_steps=steps, eval_steps=spec["eval_steps"], save_steps=[], save_ply=False,
        batch_size=1, packed=True, sh_degree=3, sh_degree_interval=1000,
        ssim_lambda=0.2, cache_images=True, data_workers=0, tb_every=100,
        image_cache_workers=int(os.environ.get("OMP_NUM_THREADS", "4")),
        sparse_grad=optimizer_mode == "sparse", visible_adam=optimizer_mode == "visible",
        strategy=strategy,
    )
    write_json(output / "config.json", asdict(cfg))
    runner = BenchmarkRunner(cfg, development_every)
    initial = len(runner.splats["means"])
    runner.train()
    runner.writer.close()
    history = runner.strategy_state["growth_history"]
    live_count = peak_count = initial
    last_target = initial
    for event in history:
        recycled = event.get("recycled", 0)
        compressed = event.get("compressed", 0)
        post_edit = event["before"] - recycled - compressed + event["added"]
        if (event["before"] != live_count or not 0 <= recycled <= event["split"]
                or not 0 <= compressed <= event["before"]
                or event["added"] != event["duplicated"] + event["split"]
                or event["after"] != post_edit - event["pruned"]):
            raise RuntimeError(f"Invalid growth accounting: {event}")
        if cap is not None and not post_edit <= event["target"] <= cap:
            raise RuntimeError(f"Growth exceeded a Gaussian limit: {event}")
        if strategy.adaptive_warmup is not None:
            if compressed or event["target"] < last_target:
                raise RuntimeError(f"Adaptive growth attempted forced compression: {event}")
            if event["step"] > strategy.adaptive_warmup[0]:
                increase = event["target"] - last_target
                headroom = last_target - event["before"]
                persistent_demand = max(0, event["persistent_eligible"] - headroom)
                candidate_slots = math.ceil(event["eligible"] * strategy.adaptive_candidate_fraction)
                demand = max(persistent_demand, candidate_slots - headroom)
                allowed = min(demand, cap - last_target,
                              max(1, math.floor(event["before"] * strategy.adaptive_growth_fraction)))
                if (event["adaptive_previous_target"] != last_target
                    or event["adaptive_slots"] != increase
                    or event["adaptive_unmet_persistent"] != persistent_demand
                    or event["adaptive_candidate_slots"] != candidate_slots
                    or event["adaptive_capacity_demand"] != demand
                    or increase != allowed
                    or (not strategy.adaptive_candidate_fraction and increase > event["persistent_selected"])):
                    raise RuntimeError(f"Adaptive growth added capacity without documented demand: {event}")
            last_target = event["target"]
        live_count = event["after"]
        peak_count = max(peak_count, event["before"], post_edit)
    export_splats(**{key: value.detach().cpu() for key, value in runner.splats.items()},
                  format="ply", save_to=str(output / "scene.ply"))
    event_log = EventAccumulator(str(output / "tb"), size_guidance={"scalars": 0}).Reload()
    curve = [
        {"step_index": loss.step, "loss": loss.value, "gaussians": count.value}
        for loss, count in zip(event_log.Scalars("train/loss"), event_log.Scalars("train/num_GS"))
    ]
    write_csv(output / "training_curve.csv", curve)
    write_json(output / "growth.json", history)
    experiment = read_json(output / "experiment.json")
    if ([result["updates"] for result in runner.evaluations] != spec["eval_steps"]
        or experiment["completed_updates"] != steps or not experiment["finite_parameters"]
        or runner.evaluations[-1]["gaussians"] != experiment["final_count"]
        or live_count != experiment["final_count"]
        or any(e["gaussians"] > cap for e in runner.evaluations if cap is not None)):
        raise RuntimeError("Incomplete training or invalid final Gaussian count")
    if strategy.compression_schedule:
        final_step, final_cap = strategy.compression_schedule[-1]
        if not history or history[-1]["step"] != final_step or live_count > final_cap:
            raise RuntimeError("Final compression budget was not enforced")
    profile = runner.strategy_state.get("allocation_profile")
    if profile is not None:
        write_json(output / "allocation_profile.json", profile.results())
    probe = runner.strategy_state.get("split_probe")
    if probe is not None:
        write_json(output / "split_residuals.json", probe.records)
    checkpoint = output / "ckpts/final_post_update.pt"
    # The trainer's legacy final checkpoint is taken before the last optimizer update.
    (output / "ckpts" / f"ckpt_{steps - 1}_rank0.pt").unlink()
    adaptive_metrics = {}
    if strategy.adaptive_warmup is not None:
        adaptive_metrics = dict(
            adaptive_expansions=sum(e.get("adaptive_slots", 0) > 0 for e in history),
            final_gaussian_ceiling=last_target,
        )
    write_json(output / "result.json", {
        "spec": spec,
        "metrics": runner.evaluations,
        "initial_sha256": experiment["initial_sha256"],
        "camera_sequence_sha256": experiment["camera_sequence_sha256"],
        "checkpoint_sha256": sha256(checkpoint),
        "ply_sha256": sha256(output / "scene.ply"),
        "ply_bytes": (output / "scene.ply").stat().st_size,
        "peak_gaussians": peak_count,
        "growth_events": len(history),
        "binding_events": sum(e["target"] is not None
                              and e["eligible"] > max(0, e["target"] - e["before"])
                              for e in history),
        "splits": sum(e["split"] for e in history),
        "pruned": sum(e["pruned"] for e in history),
        "recycled": sum(e.get("recycled", 0) for e in history),
        "recycling_events": sum(e.get("recycled", 0) > 0 for e in history),
        "compressed": sum(e.get("compressed", 0) for e in history),
        "compression_protected_removed": sum(e.get("compression_protected_removed", 0) for e in history),
        "persistent_selected": sum(e.get("persistent_selected", 0) for e in history),
        "split_residual_pairs": len(probe.records) if probe is not None else 0,
        **adaptive_metrics,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    pre = modes.add_parser("preflight")
    pre.add_argument("output", type=Path)
    audit = modes.add_parser("dataset")
    audit.add_argument("output", type=Path)
    audit.add_argument("data", type=Path)
    audit.add_argument("scene")
    audit.add_argument("factor", type=int)
    job = modes.add_parser("run")
    job.add_argument("spec", type=Path)
    job.add_argument("data", type=Path)
    job.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "preflight":
        preflight(args.output)
    elif args.mode == "dataset":
        audit_dataset(args.data, args.scene, args.factor, args.output)
    else:
        run(args.spec, args.data, args.output)
