"""Audit the frozen Stage 3D endpoints. No optimizer steps or test images."""
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import spearmanr

import a07_stage3d as d


ROOT = d.REPO / "results/a07_stage3d_bonsai"


def verify():
    import torch

    torch.set_num_threads(5)
    plan = d.controls()
    if plan != d.read_json(ROOT / "protocol.json"):
        raise ValueError("Unregistered Stage 3D run")
    d.score(ROOT, plan)
    folder = ROOT / "paired"
    bridge = d.stage.load_fork(d.BRIDGE / "fork.pt")
    ids, birth = bridge["ids"], bridge["birth"]
    del bridge
    if len(torch.unique(ids)) != len(ids):
        raise ValueError("Duplicate Gaussian IDs")
    for arm in d.ARMS:
        for model in ("ema", "raw"):
            state = torch.load(folder / arm / model / "final.pt", map_location="cpu",
                               weights_only=True)
            if (state["step"] != d.END - 1 or not torch.equal(ids, state["ids"])
                    or not torch.equal(birth, state["birth"]) or len(state["splats"]) != 6
                    or not all(len(p) == len(ids) and torch.isfinite(p).all()
                               for p in state["splats"].values())):
                raise ValueError(f"Invalid {arm} {model} endpoint")
    return plan


def render(plan, directory):
    """Measure the same full-resolution fitting cameras on all three EMA endpoints."""
    for path in (d.REPO, d.REPO / "examples"):
        sys.path.insert(0, str(path))
    import torch
    from a05_mip360_worker import Config

    old = plan["previous"]
    spec = old["spec"]
    strategy, trainer = d.stage.worker_types()
    cfg = d.read_json(Path(spec["config"]))
    cfg.update(strategy=strategy(**cfg["strategy"]), data_dir=spec["data"],
               result_dir=str(directory / "setup"), record_experiment=False, timed_eval_seconds=[])
    runner = trainer(Config(**cfg), "a3", spec, old["prefix_runner_sha256"])
    try:
        if d.sha256(runner.output / "development_split.json") != old["split_sha256"]:
            raise ValueError("Changed split")
        component = d.stage.load_fork(d.BRIDGE / "fork.pt")["component_index"]
        runner.scene.component_index = component.to(runner.device)
        runner.trainset.preload_images(num_workers=runner.cfg.image_cache_workers)
        rows = [dict(camera=i) for i in range(d.CAMERAS)]
        with torch.no_grad():
            for arm in d.ARMS:
                state = torch.load(ROOT / "paired" / arm / "ema/final.pt", map_location="cpu",
                                   weights_only=True)
                for k, p in runner.splats.items():
                    p.data = state["splats"][k].to(runner.device)
                runner.scene.validate()
                for i, row in enumerate(rows):
                    data = runner.trainset[i]
                    target = data["image"][None].to(runner.device).float() / 255
                    pred, _, _ = runner.stage.render(
                        runner.scene.id, camtoworlds=data["camtoworld"][None].to(runner.device),
                        Ks=data["K"][None].to(runner.device), width=target.size(2),
                        height=target.size(1), sh_degree=3, near_plane=runner.cfg.near_plane,
                        far_plane=runner.cfg.far_plane)
                    pred = pred.clamp(0, 1)
                    rgb, edge = d.c.prior.errors(pred[0] - target[0]).tolist()
                    row[arm + "_rgb"] = rgb
                    row[arm + "_edge"] = edge
                    row[arm + "_psnr"] = -10 * np.log10(rgb)
                    row[arm + "_ssim"] = runner.ssim(pred.movedim(3, 1),
                                                     target.movedim(3, 1)).item()
        return rows
    finally:
        runner.writer.close()


def report(rows):
    decisions = d.read_json(ROOT / "paired/decisions.json")
    for arm in ("adaptive", "fixed"):
        counts = Counter(r["camera"] for r in decisions[arm] if r["reason"] == "correction")
        for row in rows:
            row[arm + "_corrections"] = counts[row["camera"]]
    d.write_csv(ROOT / "fitting_views.csv", rows)
    data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    count = data["adaptive_corrections"]
    extra = count - data["fixed_corrections"]
    print("Correction count distribution", Counter(count.tolist()))
    for metric in ("psnr", "ssim", "edge", "rgb"):
        delta = data["adaptive_" + metric] - data["fixed_" + metric]
        print(metric, "adaptive minus fixed by 0/intermediate/14 corrections",
              [float(delta[mask].mean()) for mask in (count == 0, (count > 0) & (count < 14), count == 14)],
              "rho with extra corrections", spearmanr(extra, delta).statistic,
              "fixed minus cool", (data["fixed_" + metric] - data["cool_" + metric]).mean())


if __name__ == "__main__":
    d.environment()
    with d.lock(ROOT / ".stage3d.lock"), TemporaryDirectory() as scratch:
        report(render(verify(), Path(scratch)))
