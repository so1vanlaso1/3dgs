"""Stage 4N. Train one full-view prefix and restore it before each dense tail."""

import math
from time import perf_counter
from types import SimpleNamespace

import quality_4m_bench as bench
import quality_4m_engine as m
from quality_4m_engine import FORK, a, e, l
from quality_4m_engine import GROW_STOP as START
from run_a05_mip360 import sha256

END = e.END
ARMS = ("fused", "triton", "position")


def position(arm, i):
    if arm not in ARMS or not START <= i < END:
        raise ValueError((arm, i))
    return 0.01 ** (i / a.stage.END) if arm == "position" else l.rates(i)[0]


def clocks(r):
    import torch

    if set(r.optimizers) != set(bench.GROUPS) or set(r.splats) != set(bench.GROUPS):
        raise ValueError("Expected six Adam groups")
    out = {}
    for k, opt in r.optimizers.items():
        p = r.splats[k]
        state = opt.state[p]
        (group,) = opt.param_groups
        if (
            not group["fused"]
            or group["betas"] != (0.9, 0.999)
            or group["weight_decay"]
            or group["amsgrad"]
            or group["maximize"]
            or len(group["params"]) != 1
            or group["params"][0] is not p
            or any(
                x.dtype != torch.float32
                or not x.is_contiguous()
                or x.shape != p.shape
                or x.device != p.device
                for x in (p, state["exp_avg"], state["exp_avg_sq"])
            )
        ):
            raise ValueError(f"Unsupported Adam layout for {k}")
        out[k] = int(state["step"].item())
    return out


def apply(r, arm, i, steps):
    import torch

    pos = position(arm, i)
    with torch.no_grad():
        for k, opt in r.optimizers.items():
            group = opt.param_groups[0]
            lr = r.base_lr[k] * (pos if k == "means" else 1.0)
            group["lr"] = lr
            p = r.splats[k]
            if p.grad is None or p.grad.shape != p.shape or p.grad.dtype != p.dtype:
                raise ValueError(f"Missing or invalid gradient for {k}")
            steps[k] += 1
            if arm == "fused":
                opt.step()
            else:
                from quality_4m_triton import update

                state = opt.state[p]
                state["step"].add_(1)
                update(p, p.grad, state, steps[k], lr, group["eps"])
            opt.zero_grad(set_to_none=True)


def backward(r, i):
    data = r.trainset[r.order[i]]
    r.check_camera(i, int(data["image_id"]))
    return a.s.g.compute(r, data, i, fast=True, stats=False)[0]


def restore(r, root, shared):
    import torch

    r.splats.zero_grad(set_to_none=True)
    e.restore(r, root / "shared/fork.pt", START)
    r.cfg.near_plane = shared["identity"]["band"]
    if (
        r.reset_steps != [3000, 6000]
        or len(r.splats["means"]) != shared["gaussians"]
        or clocks(r) != shared["clocks"]
        or r.strategy_state["growth_history"] != shared["growth"]
    ):
        raise ValueError("Wrong shared state")
    ema = torch.load(root / "shared/ema.pt", map_location="cpu", weights_only=True)
    return {k: p.to(r.device) for k, p in ema.items()}


def preflight(r, root, shared):
    """Warm compilation and compare the live implementation on identical gradients.
    Always restore again before timing a real arm.
    """
    restore(r, root, shared)
    ref = bench.Scratch(r, "fused")
    live = SimpleNamespace(opts=r.optimizers, params=r.splats)
    steps = clocks(r)
    errors = []
    for i in range(START, START + bench.PAIRS):
        if not math.isfinite(backward(r, i).item()):
            raise FloatingPointError(i)
        ref.apply(r, {k: p.grad for k, p in r.splats.items()}, i)
        apply(r, "triton", i, steps)
        diff = bench.differences(ref, live)
        if not all(math.isfinite(x) for x in diff.values()) or any(
            diff[k] > bench.LIMITS[k] for k in ("parameter_abs", "moment_rel")
        ):
            raise ValueError(f"Live Triton mismatch at {i}: {diff}")
        errors.append(dict(step=i, camera=r.order[i], **diff))
    return errors


def run_blocks(r, start, end, prior, step):
    import torch

    blocks = []
    telemetry = []
    with l.monitor(str(torch.cuda.get_device_properties(0).uuid), telemetry):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick = last = perf_counter()
        left = start
        for i in range(start, end):
            loss = step(i)
            u = i + 1
            if u % 10 and u != end:
                continue
            torch.cuda.synchronize()
            if not math.isfinite(loss.item()):
                raise FloatingPointError(i)
            if u % 1000 == 0 or u == end:
                now = perf_counter()
                blocks.append(
                    {
                        "start": left,
                        "end": u,
                        "seconds": now - last,
                        "cumulative": prior + (now - tick),
                        "gaussians": len(r.splats["means"]),
                    }
                )
                print(
                    u, round(blocks[-1]["cumulative"], 3), "s", len(r.splats["means"]), flush=True
                )
                last, left = now, u
        peak = torch.cuda.max_memory_allocated()
    return {
        "blocks": blocks,
        "telemetry": telemetry,
        "seconds": blocks[-1]["cumulative"],
        "peak_bytes": peak,
    }


def prefix(r, root, identity, reg, setup):
    import torch

    folder = root / "shared"
    folder.mkdir(exist_ok=True)
    r.phases = [-1] * FORK
    r.cfg.near_plane = 0.01
    policy = e.Schedule("dense_growth", len(r.trainset))
    ema = {}

    def step(i):
        if i < FORK:
            return a.s.visit(r, i)
        if i == FORK:
            r.cfg.near_plane = identity["band"]
            ema.update({k: p.detach().clone() for k, p in r.splats.items()})
        return e.suffix(r, policy, i, ema)

    timing = run_blocks(r, 0, START, setup, step)
    if dict(policy.counts) != {"full": START - FORK} or r.reset_steps != [3000, 6000]:
        raise ValueError("Unexpected prefix schedule")
    r.scene.validate()
    e.save_fork(r, folder / "fork.pt", START)
    torch.save(a.s.d.offload(ema), folder / "ema.pt")
    m.seal(
        folder,
        dict(
            identity=identity,
            registration=reg,
            updates=START,
            setup=setup,
            checkpoint=sha256(folder / "fork.pt"),
            ema=sha256(folder / "ema.pt"),
            growth=r.strategy_state["growth_history"],
            resets=list(r.reset_steps),
            clocks=clocks(r),
            gaussians=len(r.splats["means"]),
            **timing,
        ),
    )


def train(r, root, arm, shared, errors):
    import torch

    folder = root / arm
    folder.mkdir(exist_ok=True)
    ema = restore(r, root, shared)
    steps = clocks(r)

    def step(i):
        loss = backward(r, i)
        apply(r, arm, i, steps)
        if (i + 1 - FORK) % l.INTERVAL == 0:
            a.s.d.average(r.splats, ema, l.INTERVAL)
        return loss

    timing = run_blocks(r, START, END, shared["seconds"], step)
    torch.cuda.synchronize()
    tic = perf_counter()
    snapshot = l.endpoint_ema(r.splats, ema, END)
    torch.cuda.synchronize()
    timing["seconds"] += perf_counter() - tic
    timing["peak_bytes"] = max(
        timing["peak_bytes"], shared["peak_bytes"], torch.cuda.max_memory_allocated()
    )
    if clocks(r) != steps or shared["gaussians"] != len(r.splats["means"]):
        raise ValueError("Wrong optimizer clock or population")
    r.scene.validate()
    model = {
        "splats": snapshot,
        "raw": r.splats.state_dict(),
        "step": END - 1,
        "near_plane": r.cfg.near_plane,
        "ids": r.lineage.ids,
        "birth": r.lineage.birth,
    }
    torch.save(a.s.d.offload(model), folder / "final.pt")
    m.seal(
        folder,
        dict(
            arm=arm,
            identity=shared["identity"],
            registration=shared["registration"],
            updates=END,
            start=START,
            prefix_seconds=shared["seconds"],
            parent=shared["checkpoint"],
            ema_parent=shared["ema"],
            checkpoint=sha256(folder / "final.pt"),
            clocks=steps,
            gaussians=shared["gaussians"],
            preflight=errors,
            position_sum=sum(position(arm, i) for i in range(START, END)),
            **timing,
        ),
    )
