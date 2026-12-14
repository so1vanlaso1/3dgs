"""Exploratory 4H follow-up. Compare peak exposure against total exposure on Uniform."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import a07_stage4h as h
from a07_stage4 import REPO, sha256, write_csv, write_json

g = h.g
s = h.s


def peak(r, band):
    import torch

    if len(set(r.trainset.indices)) != g.N or set(r.trainset.indices) & set(r.valset.indices):
        raise ValueError("Unexpected fit split")
    near = r.splats["means"].new_zeros(len(r.splats["means"]))
    far = torch.zeros_like(near)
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
            mass = g.probe.credit(info, torch.zeros_like(rgb[..., 0]))[:, 2]
            if total is near:
                mass = mass.masked_fill(info["depths"] >= band, 0)
            ids = info["gaussian_ids"].long()
            total[ids] = torch.maximum(total[ids], mass)
    return near, far


def run(out):
    import torch

    plan, source, ref, a0, filtered, seconds = h.inputs()
    out.mkdir()
    write_json(
        out / "protocol.json",
        {
            "source": h.RECEIPT,
            "runner": sha256(Path(__file__)),
            "conversion": sha256(Path(h.__file__)),
            "arm": "uniform",
            "mode": "peak soft",
            "exploratory": True,
        },
    )
    arm = source["evaluations"]["uniform"]
    state = torch.load(h.SOURCE / "uniform/end/final.pt", map_location="cuda", weights_only=True)
    with TemporaryDirectory() as tmp, torch.no_grad():
        r = s.make_runner(Path(tmp) / "runner", plan["stage4"], "fast")
        try:
            r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
            r.cfg.strategy.absgrad = False
            r.cfg.max_steps = g.END
            h.install(r, state)
            band = g.probe.fitting_band(r)
            if band != source["band"] or r.cfg.near_plane != 0.01:
                raise ValueError("Plane mismatch")
            # No development render before conversion. Warm up on one fitting view.
            data = r.trainset[0]
            r.stage.render(
                r.scene.id,
                camtoworlds=data["camtoworld"][None].to(r.device),
                Ks=data["K"][None].to(r.device),
                width=data["image"].shape[1],
                height=data["image"].shape[0],
                sh_degree=3,
                near_plane=band,
                far_plane=r.cfg.far_plane,
            )
            torch.cuda.synchronize()
            tic = perf_counter()
            near, far = peak(r, band)
            model = h.convert(state, near, far, r.cfg.near_plane, "soft")
            torch.cuda.synchronize()
            cost = perf_counter() - tic
            print("Conversion", cost, flush=True)
            torch.save({"near": near.cpu(), "far": far.cpu()}, out / "mass.pt")
            torch.save(s.d.offload(model), out / "final.pt")
            frozen = torch.load(out / "final.pt", weights_only=True, map_location=r.device)
            h.install(r, frozen)
            if s.fingerprint(r.splats) != s.fingerprint(model["splats"]):
                raise ValueError("Export mismatch")
            row = g.probe.evaluate(
                r,
                out,
                g.END,
                arm["end"]["training_seconds"] + cost,
                "native",
                band,
                None,
                ref,
                save=True,
            )
            summary = {
                "calibration": cost,
                "model": sha256(out / "final.pt"),
                "mass": sha256(out / "mass.pt"),
                "vs_native": s.delta(row, arm["original_plane"]),
                "vs_clipped": s.delta(row, arm["end"]),
                **h.screen(row, a0, filtered, seconds),
            }
            write_csv(out / "quality.csv", [row])
            write_json(out / "summary.json", summary)
            print(summary)
        finally:
            r.writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    if out.parent != REPO / "results" or not out.name.startswith("a07_stage4h_peak"):
        raise ValueError("Use a fresh results/a07_stage4h_peak* directory")
    s.d.environment()
    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    run(out)
