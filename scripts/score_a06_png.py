"""Score saved Mip-NeRF 360 PNG pairs with the pinned Graphdeco evaluator."""

import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from run_a05_mip360 import REPO, read_json, sha256, write_csv, write_json


GRAPHDECO_REVISION = "54c035f7834b564019656c3e3fcc3646292f727d"
SCORER_FILES = ("utils/image_utils.py", "utils/loss_utils.py", "lpipsPyTorch")
METRICS = ("psnr", "ssim", "lpips_vgg")


def load_scorer(repo):
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", repo, "status", "--porcelain", "--", *SCORER_FILES], text=True,
    ).strip()
    if head != GRAPHDECO_REVISION or dirty:
        raise ValueError(f"Use unmodified Graphdeco scorer files at {GRAPHDECO_REVISION}")
    sys.path.insert(0, str(repo))
    from lpipsPyTorch.modules.lpips import LPIPS
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    return psnr, ssim, LPIPS("vgg", "0.1").cuda().eval()


def score_run(folder, job, scorer):
    import numpy as np
    from PIL import Image
    import torch

    result = read_json(folder / "completed.json")
    if result["spec"] != job:
        raise ValueError(f"Unexpected completion receipt in {folder}")
    csv_path = folder / "stats" / f"views_{job['steps']:05}.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        views = list(csv.DictReader(stream))
    pngs = sorted((folder / "renders").glob("*.png"))
    if len(views) != len(pngs) or len(views) != result["metrics"][-1]["views"]:
        raise ValueError(f"Render and validation view counts differ in {folder}")
    with torch.inference_mode():
        for i, (view, path) in enumerate(zip(views, pngs)):
            if path.name != f"{i:04}.png":
                raise ValueError(f"Unexpected render order in {folder}")
            with Image.open(path) as image:
                pair = np.asarray(image.convert("RGB"))
            w, h = int(view["width"]), int(view["height"])
            if pair.shape != (h, 2 * w, 3):
                raise ValueError(f"Invalid image dimensions in {path}")
            target, render = pair[:, :w], pair[:, w:]
            if hashlib.sha256(target.tobytes()).hexdigest() != view["decoded_rgb_sha256"]:
                raise ValueError(f"Incorrect target RGB in {path}")
            target, render = [
                torch.from_numpy(rgb.copy()).cuda().permute(2, 0, 1).contiguous()[None].float() / 255
                for rgb in (target, render)
            ]
            metrics = {key: scorer_fn(render, target).item() for key, scorer_fn in zip(METRICS, scorer)}
            if any(not math.isfinite(value) for value in metrics.values()):
                raise ValueError(f"Nonfinite scores in {path}")
            yield dict(view=view["name"], target_sha256=view["decoded_rgb_sha256"], **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("graphdeco_repo", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    output = args.out or campaign
    protocol_path = campaign / "protocol.json"
    jobs = read_json(protocol_path)["jobs"]
    os.environ.setdefault("TORCH_HOME", str(REPO / ".cache/torch"))
    scorer = load_scorer(args.graphdeco_repo.resolve())
    view_rows, scene_rows = [], []
    for job in jobs:
        folder = campaign / "runs" / job["id"]
        rows = list(score_run(folder, job, scorer))
        identity = dict(
            run=job["id"], scene=job["scene"], seed=job["seed"],
            arm=job.get("arm", f"a05_abs_{job['cap']}"),
            split="development" if job.get("development_every") else "official_test",
        )
        view_rows.extend({**identity, **r} for r in rows)
        scene_rows.append({**identity, "views": len(rows), **{
            key: mean(row[key] for row in rows) for key in METRICS
        }})
    aggregates = []
    for arm in dict.fromkeys(row["arm"] for row in scene_rows):
        rows = [row for row in scene_rows if row["arm"] == arm]
        aggregates.append(dict(arm=arm, runs=len(rows), **{
            key: mean(row[key] for row in rows) for key in METRICS
        }))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "graphdeco_per_view.csv", view_rows)
    write_csv(output / "graphdeco_per_scene.csv", scene_rows)
    write_json(output / "graphdeco_summary.json", dict(
        campaign_protocol_sha256=sha256(protocol_path), evaluator_revision=GRAPHDECO_REVISION,
        aggregates=aggregates,
    ))


if __name__ == "__main__":
    main()
