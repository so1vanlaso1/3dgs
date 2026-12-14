"""CUDA stream intervals on frozen states. No optimizer or edits on the scene."""

import itertools
from copy import deepcopy
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import a07_stage4_engine as g
from a07_stage3e import REPO
from a07_stage4_engine import FORK, START, d, e


def measure(r, data, step, phase, stats, absolute, scratch, fast):
    import torch

    stamps = []

    def mark(key):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        stamps.append((key, event))

    mark.timing = True
    torch.cuda.synchronize()
    t = perf_counter()
    mark("start")
    loss, rgb, info = g.compute(
        r, data, step, phase, stats=stats, absolute=absolute, mark=mark, fast=fast
    )
    # Measure fused Adam traffic on private scratch buffers only. Its outputs
    # never feed another render. No model or training optimizer is stepped.
    for k, opt in scratch.items():
        p = opt.param_groups[0]["params"][0]
        p.grad = r.splats[k].grad
        opt.step()
        opt.zero_grad(set_to_none=True)
    mark("scratch_adam")
    t1 = perf_counter()
    torch.cuda.synchronize()
    t2 = perf_counter()
    dt = {key: a.elapsed_time(b) for (_, a), (key, b) in itertools.pairwise(stamps)}
    if "blend_backward" not in dt or "loss_backward" not in dt or not torch.isfinite(loss):
        raise RuntimeError(f"Invalid backward timing boundaries {dt}")
    return dict(
        wall=1000 * (t2 - t), tail_wait=1000 * (t2 - t1), pairs=info["flatten_ids"].numel(), **dt
    ), rgb


def compare(r, data, step, phase, stats=False):
    r.splats.zero_grad(set_to_none=True)
    a, x, info = g.compute(r, data, step, phase, absolute=True, reference=True)

    def absolute_map(q):
        v = q["means2d"].absgrad
        scale = v.new_tensor([q["width"] / 2, q["height"] / 2])
        return v.new_zeros(len(r.splats["means"]), 2).index_add_(
            0, q["gaussian_ids"].long(), v * scale
        )

    if stats:
        prior = absolute_map(info)
    ref = {k: p.grad for k, p in r.splats.items()}
    r.splats.zero_grad(set_to_none=True)
    b, y, info = g.compute(r, data, step, phase, stats=stats)
    row = {
        "step": step,
        "camera": int(data["image_id"]),
        "phase": phase,
        "stats": stats,
        "pixel_mae": (x - y).abs().mean().item(),
        "loss_delta": abs((a - b).item()),
    }
    row["absgrad"] = ((absolute_map(info) - prior).norm() / prior.norm()).item() if stats else 0.0
    for k, p in r.splats.items():
        row[k] = ((p.grad - ref[k]).norm() / ref[k].norm().clamp_min(1e-10)).item()
    r.splats.zero_grad(set_to_none=True)
    return row


def profile(r, step, rows, checks, evidence):
    import torch

    scratch = deepcopy(r.optimizers)
    for k, opt in scratch.items():
        q = opt.param_groups[0]["params"][0]
        assert q.data_ptr() != r.splats[k].data_ptr() and opt.param_groups[0]["fused"]
        assert (
            opt.state[q]["exp_avg"].data_ptr()
            != r.optimizers[k].state[r.splats[k]]["exp_avg"].data_ptr()
        )
    modes = ["native", "lean", "phase"]
    if step == FORK:
        modes += ["score", "scatter", "growth_phase"]
    for i in range(-4, 24):
        compared = {}
        camera = (i * 37) % d.CAMERAS
        data = r.trainset[camera]
        for mode in modes[i % len(modes) :] + modes[: i % len(modes)]:
            r.splats.zero_grad(set_to_none=True)
            if mode in ("score", "scatter"):
                r.cfg.strategy._clear_window(r.strategy_state)
            t, _ = measure(
                r,
                data,
                step + (11 if mode == "growth_phase" else 10),
                i % 4 if mode in ("phase", "growth_phase") else -1,
                mode in ("score", "scatter", "growth_phase"),
                mode == "native",
                scratch,
                mode == "scatter",
            )
            if mode in ("score", "scatter"):
                state = r.strategy_state
                values = {
                    k: x.clone()
                    for k, x in state.items()
                    if torch.is_tensor(x) and k not in ("count", "grad2d", "allocation_streak")
                }
                if not compared:
                    compared = values
                else:
                    diff = {
                        k: ((v - compared[k]).norm() / v.norm().clamp_min(1e-10)).item()
                        for k, v in values.items()
                    }
                    if i >= 0:
                        evidence.append(dict(camera=camera, **diff))
                    compared = {}
            if i >= 0:
                rows.append(dict(checkpoint=step, mode=mode, camera=camera, **t))
        if 0 <= i < 12:
            for phase in (-1, i % 4):
                checks.append(compare(r, data, step + 1, phase, stats=step == FORK))
    for mode in modes:
        group = [q for q in rows if q["checkpoint"] == step and q["mode"] == mode]
        print(step, mode, {k: round(mean(q[k] for q in group), 4) for k in t}, flush=True)
    print(
        "Maximum error",
        {k: max(q[k] for q in checks) for k in ("pixel_mae", "loss_delta", *r.splats)},
    )
    if any(opt.state[r.splats[k]]["step"].item() != step for k, opt in r.optimizers.items()):
        raise ValueError("Frozen optimizer changed")


def adam_benchmark(r, step):
    """Compare Adam implementations with the same frozen gradients on copies."""
    import torch

    r.splats.zero_grad(set_to_none=True)
    g.compute(r, r.trainset[37], step)
    copies = {name: deepcopy(r.optimizers) for name in ("fused", "foreach")}
    for k, opt in copies["foreach"].items():
        group = opt.param_groups[0]
        group.update(fused=False, foreach=True)
        p = group["params"][0]
        opt.state[p]["step"] = opt.state[p]["step"].cpu()
    results = []
    for i in range(-2, 12):
        for mode in ("fused", "foreach") if i % 2 == 0 else ("foreach", "fused"):
            for k, opt in copies[mode].items():
                q = opt.param_groups[0]["params"][0]
                if q.data_ptr() == r.splats[k].data_ptr():
                    raise ValueError("Shared parameters")
                q.grad = r.splats[k].grad
            torch.cuda.synchronize()
            peak = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            tic = perf_counter()
            for opt in copies[mode].values():
                opt.step()
            torch.cuda.synchronize()
            elapsed = (perf_counter() - tic) * 1000
            if i >= 0:
                results.append(
                    {
                        "checkpoint": step,
                        "mode": mode,
                        "pair": i,
                        "ms": elapsed,
                        "extra_bytes": torch.cuda.max_memory_allocated() - peak,
                    }
                )
    for k, p in r.splats.items():
        if r.optimizers[k].state[p]["step"].item() != step:
            raise ValueError("Optimizer state changed")
        x, y = (q[k].param_groups[0]["params"][0] for q in copies.values())
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)
    r.splats.zero_grad(set_to_none=True)
    return results


def main():
    d.environment()
    root = REPO / "results/a07_stage4_profile"
    with d.lock(root / ".lock"), TemporaryDirectory() as tmp:
        plan = e.controls()
        rows, checks, adam = [], [], []
        with g.prepare(Path(tmp), plan) as (r, sched, _ids, _birth):
            for step in (START, FORK):
                if step == FORK:
                    g.load_prefix(r, sched)
                evidence = []
                profile(r, step, rows, checks, evidence)
                adam.extend(adam_benchmark(r, step))
                d.write_csv(root / "adam.csv", adam)
                d.write_csv(root / "timings.csv", rows)
                d.write_csv(root / "correctness.csv", checks)
                if evidence:
                    d.write_csv(root / "evidence.csv", evidence)
                    print(
                        "Max evidence error", {k: max(q[k] for q in evidence) for k in evidence[0]}
                    )
            d.write_json(
                root / "profile.json",
                {
                    "plan": plan,
                    "engine": d.sha256(Path(g.__file__)),
                    "profiler": d.sha256(Path(__file__)),
                },
            )


if __name__ == "__main__":
    main()
