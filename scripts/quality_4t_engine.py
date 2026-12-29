"""4T. Redistribute guarded feature supervision in time on the sealed 4S forks."""

from time import perf_counter

from quality_4r_engine import (
    FEATURE_START,
    START,
    a,
    backward,
    feature_weights,
    m,
    n,
    o,
    optimize,
    q,
    redistribute,
    sha256,
)
from quality_4s_engine import random_split

PRIMARY = "gain9"


def design(arms):
    base = arms["strong_swap"]
    if (
        base["gain"],
        base["swap_bp"],
        base["ramp"],
        base["period"],
        base["features"],
        base["crop"],
    ) != (6, 40, 0, 2, "guard", "original"):
        raise ValueError("Expected 4S strong_swap with constant RGB loss weights")
    result = {}

    def branch(name, control, **changes):
        result[name] = dict(result.get(control, base), control=control, **changes)

    branch("repeat", "a0", cadence="original")
    branch("gain9", "repeat", gain=9.0)
    branch("gain12", "gain9", gain=12.0)
    branch("spread6", "gain9", gain=6.0, cadence="spread")
    branch("spread8", "spread6", gain=8.0)
    branch("early9", "gain9", cadence="early")
    branch("structure9", "gain9", ssim=0.39)
    branch("anchor9", "structure9", mse=1.5)
    branch("wide9", "gain9", swap_bp=80)
    branch("plain9", "gain9", swap_bp=0)
    branch("random9", "gain9", random_parent=True)
    return result


def feature_index(cfg, i):
    """4R backward uses its index for the crop and feature gate. RGB weights are fixed.
    Keep every original crop at its original update. Index extra crops after the
    standard sequence. Never pass this crop index to the optimizer or camera sampler.
    """
    cadence = cfg["cadence"]
    if cadence == "early" and i < FEATURE_START and i % 2 == 0:
        return cfg["end"] + i - START
    if cadence == "spread" and i >= FEATURE_START and (i - FEATURE_START) % 4 == 1:
        return cfg["end"] + 2 * ((i - FEATURE_START) // 4)
    if cadence not in ("original", "early", "spread"):
        raise ValueError("Unknown feature cadence")
    return i


def calls(cfg):
    span = cfg["end"] - FEATURE_START
    return (
        span // 2
        + {"original": 0, "early": (FEATURE_START - START) // 2, "spread": (span + 2) // 4}[
            cfg["cadence"]
        ]
    )


def train(r, parent, folder, shared, arm, cfg, reg, cache):
    import torch

    folder.mkdir(exist_ok=True)
    ema = n.restore(r, parent, shared)
    r.cfg.strategy.absgrad = False
    steps = n.clocks(r)
    end = cfg["end"]
    stats = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    weights = feature_weights(r.device)
    edit = random_split if cfg.get("random_parent") else redistribute
    allocation = edit(r, ema, cfg["swap_bp"])
    if allocation and n.clocks(r) != steps:
        raise ValueError("Adam clocks changed at the split")
    torch.cuda.synchronize()
    prep = perf_counter() - tic
    peak = torch.cuda.max_memory_allocated()

    def average(elapsed):
        with torch.no_grad():
            for k, p in r.splats.items():
                ema[k].lerp_(p, 1 - 2 ** (-elapsed / cfg["half_life"]))

    def step(i):
        data = cache[r.order[i]]
        r.check_camera(i, data["image_id"])
        rgb = o.render(r, data)
        target = data["image"][None].float().div_(255)
        loss = backward(rgb, target, cfg, feature_index(cfg, i), weights, stats)
        optimize(r, cfg, i, steps)
        if (i + 1 - START) % o.l.INTERVAL == 0:
            average(o.l.INTERVAL)
        return loss

    timing = n.run_blocks(r, START, end, shared["seconds"] + prep, step)
    torch.cuda.synchronize()
    tic = perf_counter()
    partial = (end - START) % o.l.INTERVAL
    if partial:
        average(partial)
    conflict = torch.stack(stats).mean().item() if stats else None
    torch.cuda.synchronize()
    finish = perf_counter() - tic
    timing["seconds"] += finish
    timing["peak_bytes"] = max(
        peak, timing["peak_bytes"], shared["peak_bytes"], torch.cuda.max_memory_allocated()
    )
    if (
        len(stats) != calls(cfg)
        or n.clocks(r) != steps
        or steps != q.p.expected(cfg)
        or shared["gaussians"] != len(r.splats["means"])
        or any(p.grad is not None for p in r.splats.values())
    ):
        raise ValueError("Wrong optimizer clocks, pending gradient or topology")
    r.scene.validate()
    model = {
        "splats": ema,
        "raw": r.splats.state_dict(),
        "step": end - 1,
        "near_plane": r.cfg.near_plane,
        "ids": r.lineage.ids,
        "birth": r.lineage.birth,
    }
    torch.save(a.s.d.offload(model), folder / "final.pt")
    m.seal(
        folder,
        dict(
            arm=arm,
            config=cfg,
            identity=shared["identity"],
            registration=reg,
            updates=end,
            start=START,
            prefix_seconds=shared["seconds"],
            allocation=allocation,
            prep=prep,
            finish=finish,
            feature_calls=len(stats),
            conflict_fraction=conflict,
            parent=shared["checkpoint"],
            ema_parent=shared["ema"],
            checkpoint=sha256(folder / "final.pt"),
            clocks=steps,
            gaussians=shared["gaussians"],
            **timing,
        ),
    )
