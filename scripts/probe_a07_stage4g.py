"""Frozen Bonsai depth ablation. No optimizer updates or official test views."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import a07_stage4 as s
from a07_stage4 import REPO, read_json, sha256, write_csv, write_json

SOURCE = REPO / "results/a07_stage4_bonsai"


def fitting_band(r):
    """Scale the intervention using sparse tracks indexed only by fitting cameras."""
    import numpy as np

    lows = []
    for i in r.trainset.indices:
        pose = r.parser.camtoworlds[i]
        ids = r.parser.point_indices[r.parser.image_names[i]]
        z = (r.parser.points[ids] - pose[:3, 3]) @ pose[:3, 2]
        z = z[np.isfinite(z) & (z > 0)]
        if len(z) >= 64:
            lows.append(np.percentile(z, 1))
    if len(lows) < s.d.CAMERAS // 2:
        raise ValueError("Insufficient fitting tracks")
    band = float(np.median(lows)) * 0.5
    if not r.cfg.near_plane < band < r.cfg.far_plane:
        raise ValueError("Invalid depth band")
    return band


def credit(info, gain):
    """Adjoint of alpha blending into dummy colors gives sum of weight * gain per row."""
    import torch

    from gsplat.cuda._wrapper import rasterize_to_pixels

    with torch.enable_grad():
        features = torch.zeros_like(info["conics"], requires_grad=True)
        pred, _ = rasterize_to_pixels(
            info["means2d"],
            info["conics"],
            features,
            info["opacities"],
            info["width"],
            info["height"],
            info["tile_size"],
            info["isect_offsets"],
            info["flatten_ids"],
            packed=True,
        )
        signal = torch.stack((gain, gain.abs(), torch.ones_like(gain)), dim=-1)
        return torch.autograd.grad(pred, features, signal)[0]


def update_votes(best, second, depths, evidence, band):
    """Each row appears at most once in the single-camera packed projection."""
    import torch

    benefit, magnitude, mass = evidence.unbind(-1)
    valid = (depths < band) & (mass >= 1.0) & (benefit > 0.25 * magnitude)
    z = torch.where(valid, depths, band)
    return torch.minimum(best, z), torch.minimum(second, torch.maximum(best, z))


def calibrate(r, band):
    import torch

    with torch.no_grad():
        best = r.splats["means"].new_full((len(r.splats["means"]),), band)
        second = best.clone()
        if len(set(r.trainset.indices)) != s.d.CAMERAS:
            raise ValueError("Need distinct fitting cameras")
        for i in range(s.d.CAMERAS):
            data = r.trainset[i]
            k, image = s.d.phase_camera(data, i % 4)
            gt = image[None].to(r.device).float() / 255
            args = {
                "camtoworlds": data["camtoworld"][None].to(r.device),
                "Ks": k[None].to(r.device),
                "width": image.shape[1],
                "height": image.shape[0],
                "sh_degree": 3,
                "eps2d": 0.075,
                "far_plane": r.cfg.far_plane,
            }
            full, _, meta = r.stage.render(r.scene.id, near_plane=r.cfg.near_plane, **args)
            far, _, _ = r.stage.render(r.scene.id, near_plane=band, **args)
            gain = ((far.clamp(0, 1) - gt).square() - (full.clamp(0, 1) - gt).square()).mean(-1)
            ids = meta["gaussian_ids"].long()
            evidence = credit(meta, gain)
            best[ids], second[ids] = update_votes(
                best[ids], second[ids], meta["depths"], evidence, band
            )
        # Permit modest interpolation around the second supporting depth.
        return torch.where(second < band, 0.9 * second, band).clamp_min(r.cfg.near_plane)


class DepthStage:
    def __init__(self, r, floor):
        self.r, self.floor = r, floor

    def render(self, scene_id, **kwargs):
        pose = kwargs["camtoworlds"]
        r = self.r
        if len(pose) != 1 or scene_id != r.scene.id:
            raise ValueError("Expected one Bonsai camera")
        splats = dict(r.splats.items())
        z = (splats["means"] - pose[0, :3, 3]) @ pose[0, :3, 2]
        splats["opacities"] = splats["opacities"].masked_fill(z < self.floor, -100.0)
        return r.rasterize_splats(splats=splats, **kwargs)


@contextmanager
def intervention(r, mode, band, floor):
    original, near = r.stage, r.cfg.near_plane
    try:
        if mode == "clip":
            r.cfg.near_plane = band
        elif mode == "support":
            r.stage = DepthStage(r, floor)
        elif mode != "native":
            raise ValueError(mode)
        yield
    finally:
        r.stage, r.cfg.near_plane = original, near


def evaluate(r, out, step, seconds, mode, band, floor, reference, save=False):
    original = r.output
    try:
        r.output = out / mode
        for name in ("renders", "stats"):
            (r.output / name).mkdir(parents=True, exist_ok=True)
        with intervention(r, mode, band, floor):
            r.eval(step - 1, train_seconds=seconds, save_images=save)
        row = r.evaluations[-1]
        s.check_views(r.output, row, reference)
        return dict(mode=mode, **row)
    finally:
        r.output = original


def reference():
    return {
        q["name"]: q["decoded_rgb_sha256"] for q in s.stage.csv_rows(s.A0 / "stats/views_30000.csv")
    }


def probe(out, plan):
    import torch

    run = read_json(SOURCE / "paired/completed.json")
    with TemporaryDirectory() as tmp:
        r = s.make_runner(Path(tmp) / "fast", plan, "fast")
        try:
            r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
            band = fitting_band(r)
            rows = []
            for arm in ("fast", "fixed"):
                path = SOURCE / "paired" / arm / "final.pt"
                receipt = run["arms"][arm]
                if sha256(path) != receipt["files"]["final.pt"]:
                    raise ValueError("Checkpoint changed")
                state = torch.load(path, map_location="cpu", weights_only=True)["splats"]
                for k, p in r.splats.items():
                    p.data = state[k].to(r.device)
                r.cfg.strategy.absgrad = False
                start_hash = s.fingerprint(r.splats)
                torch.cuda.synchronize()
                tic = perf_counter()
                floor = calibrate(r, band)
                torch.cuda.synchronize()
                cost = perf_counter() - tic
                n = int((floor < band).sum())
                (out / arm).mkdir(parents=True)
                torch.save(floor.cpu(), out / arm / "floor.pt")
                for mode in ("native", "clip", "support"):
                    row = evaluate(
                        r,
                        out / arm,
                        s.END,
                        receipt["seconds"] + (cost if mode == "support" else 0),
                        mode,
                        band,
                        floor,
                        reference(),
                        save=mode == "support" and arm == "fast",
                    )
                    if mode == "native" and any(
                        abs(row[k] - receipt["evaluations"][-1][k]) > 1e-5 for k in s.METRICS
                    ):
                        raise RuntimeError("Native reproduction failed")
                    rows.append(
                        dict(arm=arm, band=band, exceptions=n, calibration_seconds=cost, **row)
                    )
                    write_csv(out / "quality.csv", rows)
                if start_hash != s.fingerprint(r.splats):
                    raise RuntimeError("Frozen parameters changed")
        finally:
            r.writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out.resolve()
    if out.parent != REPO / "results" or not out.name.startswith("a07_stage4g_probe"):
        raise ValueError("Use a new results/a07_stage4g_probe* directory")
    s.d.environment()
    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = s.registration()
    if plan != read_json(SOURCE / "protocol.json"):
        raise ValueError("Different Stage 4 protocol")
    out.mkdir()
    write_json(
        out / "protocol.json",
        {"source": sha256(SOURCE / "paired/completed.json"), "probe": sha256(Path(__file__))},
    )
    probe(out, plan)


if __name__ == "__main__":
    main()
