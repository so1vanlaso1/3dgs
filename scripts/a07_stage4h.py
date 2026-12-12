"""Stage 4H. Convert a depth-dependent 4G model to a static subset with the native near plane."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import a07_stage4g as g
from a07_stage4 import REPO, read_json, sha256, write_csv, write_json

s = g.s
SOURCE = REPO / "results/a07_stage4g_bonsai"


def visibility(r, band):
    """Accumulate near-layer exposure and remaining support independently of target RGB."""
    import torch

    if len(set(r.trainset.indices)) != g.N or set(r.trainset.indices) & set(r.valset.indices):
        raise ValueError("Expected distinct fitting cameras disjoint from development")
    near = r.splats["means"].new_zeros(len(r.splats["means"]))
    far = torch.zeros_like(near)
    with torch.no_grad():
        for i in range(g.N):
            data = r.trainset[i]
            for plane, total in ((r.cfg.near_plane, near), (band, far)):
                rgb, _, info = r.stage.render(
                    r.scene.id,
                    camtoworlds=data["camtoworld"][None].to(r.device),
                    Ks=data["K"][None].to(r.device),
                    width=data["image"].shape[1],
                    height=data["image"].shape[0],
                    sh_degree=3,
                    near_plane=plane,
                    far_plane=r.cfg.far_plane,
                )
                # A unit adjoint for dummy colors gives the sum of alpha times
                # transmittance. Far support must be measured without occluders.
                mass = g.probe.credit(info, torch.zeros_like(rgb[..., 0]))[:, 2]
                if total is near:
                    mass = mass.masked_fill(info["depths"] >= band, 0)
                total[info["gaussian_ids"].long()] += mass
    return near, far


def masks(near, far):
    import torch

    if (
        near.shape != far.shape
        or near.ndim != 1
        or not all(torch.isfinite(t).all() and (t >= 0).all() for t in (near, far))
    ):
        raise ValueError("Invalid visibility")
    return {"visible": far > 0, "balance": (far > 0) & (far >= near)}


def subset(state, keep, plane):
    import torch

    if keep.dtype != torch.bool or keep.shape != state["ids"].shape or not keep.any():
        raise ValueError("Invalid mask")
    return {
        "step": state["step"],
        "near_plane": plane,
        "ids": state["ids"][keep],
        "birth": state["birth"][keep],
        "splats": {k: t[keep] for k, t in state["splats"].items()},
    }


RECEIPT = "69dd6c2e0273fbbeff829ecbb0d1ef891c4910705eb70873f299f320df864cbd"


def inputs():
    plan = g.register()
    run = read_json(SOURCE / "completed.json")
    if (
        sha256(SOURCE / "completed.json") != RECEIPT
        or read_json(SOURCE / "protocol.json") != plan
        or sha256(SOURCE / "protocol.json") != run["protocol"]
        or any(sha256(SOURCE / f) != h for f, h in run["files"].items())
    ):
        raise ValueError("Stage 4G input changed")
    ref = g.probe.reference()
    for arm, rows in run["evaluations"].items():
        for folder, key in (("native", "original_plane"), ("end", "end")):
            s.check_views(SOURCE / arm / folder, rows[key], ref)
    a0, filtered, band = g.controls()
    if band != run["band"]:
        raise ValueError("Changed cutoff")
    secs = (
        s.old_plan(plan["stage4"])["prefix_seconds"]
        + read_json(s.A0 / "completed.json")["elapsed_seconds"]
    )
    return plan, run, ref, a0, filtered, secs


def screen(row, a0, filtered, seconds):
    import math

    t = row["training_seconds"]
    if not 0 < t < math.inf:
        raise ValueError("Invalid total time")
    base = s.delta(row, a0)
    matched = s.delta(row, filtered)
    return {
        "speedup": seconds / t,
        "vs_a0": base,
        "vs_clipped_a0": matched,
        "native_screen_pass": t <= seconds / 2 and base["joint_win"] and matched["joint_win"],
    }


def convert(state, near, far, plane, mode):
    import torch

    keep = masks(near, far)["visible" if mode == "soft" else mode]
    model = subset(state, keep, plane)
    if mode == "soft":
        # Project a view-dependent binary gate onto one opacity with visibility weights.
        opacity = model["splats"]["opacities"]
        mixed = near[keep] > 0
        retain = far[keep][mixed] / (far[keep][mixed] + near[keep][mixed])
        opacity[mixed] = torch.logit(
            opacity[mixed].sigmoid() * retain.view_as(opacity[mixed]), eps=1e-8
        )
    if any(not torch.isfinite(x).all() for x in model["splats"].values()):
        raise ValueError("Invalid converted checkpoint")
    return model


def install(r, model):
    if set(model["splats"]) != set(r.splats) or model["step"] != g.END - 1:
        raise ValueError("Unexpected 4G model")
    for k, p in r.splats.items():
        p.data = model["splats"][k].to(r.device)


def worker(out):
    import torch

    plan, run, ref, a0, filtered, seconds = inputs()
    modes = ["visible", "balance", "soft"]
    out.mkdir()
    write_json(
        out / "protocol.json",
        {
            "source": RECEIPT,
            "script": sha256(Path(__file__)),
            "modes": modes,
            "screen": "Native plane, strictly beat both A0 endpoints in at most half A0 seconds including conversion",
            "status": "Exploratory Bonsai development only",
        },
    )
    rows, summary = [], {}
    with TemporaryDirectory() as tmp, torch.no_grad():
        r = s.make_runner(Path(tmp) / "runner", plan["stage4"], "fast")
        try:
            r.cfg.strategy.absgrad = False
            r.cfg.max_steps = g.END
            r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
            band = g.probe.fitting_band(r)
            plane = r.cfg.near_plane
            if band != run["band"] or plane != 0.01:
                raise ValueError("Unexpected rendering planes")
            for arm in g.ARMS:
                state = torch.load(
                    SOURCE / arm / "end/final.pt", map_location=r.device, weights_only=True
                )
                install(r, state)
                root = out / arm
                root.mkdir()
                orig = run["evaluations"][arm]["original_plane"]
                clipped = run["evaluations"][arm]["end"]
                t = orig["training_seconds"]
                native = g.probe.evaluate(r, root, g.END, t, "native", plane, None, ref)
                if any(abs(native[k] - orig[k]) > 1e-5 for k in s.METRICS):
                    raise ValueError("Native reproduction failed")
                rows.append(dict(arm=arm, calibration=0, **native))
                torch.cuda.synchronize()
                tic = perf_counter()
                near, far = visibility(r, band)
                torch.cuda.synchronize()
                elapsed = perf_counter() - tic
                torch.save({"near": near.cpu(), "far": far.cpu()}, root / "mass.pt")
                summary[arm] = {
                    "near_count": int((near > 0).sum()),
                    "far_count": int((far > 0).sum()),
                    "visibility_seconds": elapsed,
                    "mass_sha256": sha256(root / "mass.pt"),
                }
                for mode in modes:
                    torch.cuda.synchronize()
                    tic = perf_counter()
                    model = convert(state, near, far, plane, mode)
                    torch.cuda.synchronize()
                    cost = elapsed + perf_counter() - tic
                    folder = root / mode
                    folder.mkdir()
                    path = folder / "final.pt"
                    torch.save(s.d.offload(model), path)
                    frozen = torch.load(path, map_location=r.device, weights_only=True)
                    install(r, frozen)
                    if frozen["near_plane"] != plane or s.fingerprint(r.splats) != s.fingerprint(
                        model["splats"]
                    ):
                        raise ValueError("Export mismatch")
                    row = g.probe.evaluate(
                        r,
                        folder,
                        g.END,
                        t + cost,
                        "native",
                        plane,
                        None,
                        ref,
                        save=arm == "uniform" and mode == "balance",
                    )
                    rows.append(dict(arm=arm, calibration=cost, **row, variant=mode))
                    summary[arm][mode] = dict(
                        sha256=sha256(path),
                        vs_original=s.delta(row, native),
                        vs_clipped=s.delta(row, clipped),
                        **screen(row, a0, filtered, seconds),
                    )
                    print(arm, mode, summary[arm][mode], flush=True)
                    write_csv(out / "quality.csv", rows)
                if s.fingerprint(state["splats"]) != s.fingerprint(
                    torch.load(
                        SOURCE / arm / "end/final.pt", map_location="cpu", weights_only=True
                    )["splats"]
                ):
                    raise ValueError("Source modified")
        finally:
            r.writer.close()
    write_json(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    if out.parent != REPO / "results" or not out.name.startswith("a07_stage4h_bonsai"):
        raise ValueError("Use a fresh results/a07_stage4h_bonsai* directory")
    s.d.environment()
    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    worker(out)


if __name__ == "__main__":
    main()
