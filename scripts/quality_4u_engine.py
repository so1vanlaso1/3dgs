"""Indoor endpoint selection, using fitting cameras only."""

import math
from time import perf_counter

import quality_color_refit as color
import torch


def camera_sets(count, depths):
    """Probe the closest observed surfaces and a separate spread of fitting views."""
    blocked = {i for group in color.groups(count) for i in group}
    available = [i for i in range(count) if i not in blocked]
    if len(available) < 24 or len(depths) != count:
        raise ValueError("Need at least 64 fitting views")
    risk = sorted(available, key=depths.__getitem__)[:12]
    if any(not 0 < depths[i] < math.inf for i in risk):
        raise ValueError("Insufficient sparse depth support")
    pool = [i for i in available if i not in risk]
    return risk, [pool[(2 * i + 1) * len(pool) // 24] for i in range(12)]


def depths_for(r):
    import numpy as np

    depths = []
    parser = r.parser
    indices = r.trainset.indices
    if len(indices) != len(r.trainset) or len(set(indices)) != len(indices):
        raise ValueError("Expected distinct fitting views")
    for i in indices:
        pose = parser.camtoworlds[i]
        ids = parser.point_indices[parser.image_names[i]]
        z = (parser.points[ids] - pose[:3, 3]) @ pose[:3, 2]
        z = z[np.isfinite(z) & (z > 0)]
        depths.append(float(np.percentile(z, 1)) if len(z) >= 64 else math.inf)
    return depths


def select(scores):
    """Minimize mean log MSE while guarding structure and catastrophic new errors."""
    if scores.shape != (3, 24, 2) or not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Expected three planes on 24 fitting cameras")
    mse, structure = scores.double().unbind(-1)
    db = 10 * (mse[0].clamp_min(1e-12).log10() - mse.clamp_min(1e-12).log10())
    allowed = (
        ((db[:, :12] > 0.01).sum(1) >= 2)
        & (db.min(1).values >= -0.25)
        & (db.mean(1) > 0)
        & (mse.mean(1) < mse[0].mean())
        & (structure.mean(1) <= structure[0].mean())
    )
    return int(db.mean(1).masked_fill(~allowed, -torch.inf).argmax()) if allowed.any() else 0


def planes(band):
    if not 0.01 < band < math.inf:
        raise ValueError("Invalid fitting band")
    return [band, max(0.01, band * 0.5), 0.01]


@torch.no_grad()
def calibrate(r, render):
    dc = r.splats["sh0"]
    if dc.is_cuda:
        torch.cuda.synchronize(dc.device)
    start = perf_counter()
    depths = depths_for(r)
    risk, spread = camera_sets(len(r.trainset), depths)
    original = r.cfg.near_plane
    candidates = planes(original)
    scores = []
    try:
        for i in risk + spread:
            data = r.trainset[i]
            if int(data["image_id"]) != i or data["image"].dtype != torch.uint8:
                raise ValueError("Unexpected fitting camera")
            sample = {k: data[k].to(dc.device) for k in ("image", "K", "camtoworld")}
            sample["image_id"] = i
            target = sample["image"][None].float() / 255
            row = []
            for near in candidates:
                r.cfg.near_plane = near
                row.append(color.errors(render(r, sample), target))
            scores.append(torch.stack(row))
        scores = torch.stack(scores, dim=1).cpu()
        choice = select(scores)
    finally:
        r.cfg.near_plane = original
    return {
        "planes": candidates,
        "chosen": choice,
        "near": candidates[choice],
        "risk": risk,
        "spread": spread,
        "depths": [x if math.isfinite(x) else None for x in depths],
        "scores": scores.tolist(),
        "seconds": perf_counter() - start,
    }


def validate(policy, count, band):
    """Recompute both decisions from sealed fitting evidence without a renderer."""
    d, c = policy["depth"], policy["color"]
    depths = [x if x is not None else math.inf for x in d["depths"]]
    idx = select(torch.tensor(d["scores"], dtype=torch.float32))
    scores = torch.tensor(c["check_mse_structure"], dtype=torch.float32)
    left, right, guard = color.groups(count)
    if (
        (d["risk"], d["spread"]) != camera_sets(count, depths)
        or d["planes"] != planes(band)
        or d["chosen"] != idx
        or d["near"] != planes(band)[idx]
        or c["fit_groups"] != [left, right]
        or c["check_cameras"] != guard
        or c["scales"] != [0.0, 0.5, 1.0]
        or (scores < 0).any()
        or c["accepted_scale"] != c["scales"][color.choose(scores)]
        or not 0 <= c["proposed_fraction"] <= 1
        or (c["accepted_scale"] and not c["proposed_fraction"])
        or any(not 0 < row["seconds"] < math.inf for row in (d, c))
    ):
        raise ValueError("Invalid endpoint decision or timing")
