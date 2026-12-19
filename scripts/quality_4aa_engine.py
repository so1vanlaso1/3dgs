"""Shared 15K checkpoint and cost-conditioned full-frame refinement for 4AA."""

import math
from time import perf_counter

import quality_4t_engine as t
from quality_4z_engine import PIVOT, START
from run_a05_mip360 import sha256

PRIMARY = "F_routed"
# Each pair is (ordinary clock, constrained clock). Freeze these before evaluation.
ROUTES = {
    "A_time": ("time", "time"),
    "B_dual": ("dual", "dual"),
    "C_rms": ("rms", "rms"),
    "D_dual_rms": ("dual_rms", "dual_rms"),
    "E_sparse": ("time", "sparse"),
    PRIMARY: ("dual", "sparse_rms"),
    "G_anchor": ("dual", "anchor"),
    "H_range": ("compressed", "compressed"),
    "I_local": ("dual", "local"),
}


def design(base):
    if (base["period"], base["gain"], base["ramp"], base["end"]) != (2, 9, 0, 19178):
        raise ValueError("Expected 4Y gain9")
    profiles = {}

    def add(name, domain="standard", every=2, rms=0.0, local=False, mse=base["mse"]):
        profiles[name] = dict(
            base, domain=domain, every=every, rms=rms, local=local, mse=mse
        )

    add("time")
    add("dual", "dual")
    add("rms", rms=0.20)
    add("dual_rms", "dual", rms=0.20)
    add("sparse", every=4)
    add("sparse_rms", every=4, rms=0.20)
    add("anchor", every=6, mse=4.5)
    add("compressed", "compressed")
    add("local", every=4, rms=0.20, local=True)
    return profiles


def horizon(budget, elapsed, cost):
    """Forecast from the measured cost of 1,000 updates, before the 1,800-step taper."""
    if not (0 < budget < math.inf and 0 < cost < elapsed < math.inf):
        raise ValueError("Invalid clock")
    extra = math.floor((budget - elapsed - 2.5) * 10 / (1.025 * cost))
    return max(PIVOT + 1800, min(21000, PIVOT + 100 * extra))


def schedule(blocks, budget, profiles):
    plain, full = blocks[-2:]
    if (plain["end"], full["end"]) != (t.FEATURE_START, PIVOT):
        raise ValueError("Wrong clock windows")
    elapsed = full["cumulative"]
    nominal = horizon(budget, elapsed, full["seconds"])
    tight = nominal < 18500
    routes = {arm: pair[int(tight)] for arm, pair in ROUTES.items()}
    active = {}
    # Credit only the measured incremental cost of features. Share one fitted
    # model and measurement whenever two policies request the same computation.
    overhead = max(0.0, full["seconds"] - plain["seconds"])
    for name in dict.fromkeys(routes.values()):
        cfg = profiles[name]
        cost = full["seconds"] - overhead * (1 - 2 / cfg["every"])
        active[name] = dict(cfg, end=horizon(budget, elapsed, cost))
    return {"nominal": nominal, "tight": tight, "routes": routes, "active": active}


def calls(cfg):
    return len(range(PIVOT, cfg["end"], cfg["every"]))


def compressed(cfg, i):
    index = (i - PIVOT) // cfg["every"]
    return cfg["domain"] == "compressed" or (cfg["domain"] == "dual" and index % 2 == 1)


def local_mix(direction, residual):
    """Give high-RMS blocks more RGB correction within the same feature gradient cap."""
    import torch

    h, w = residual.shape[1:3]
    blocks = residual.reshape(1, h // 8, 8, w // 8, 8, 3)
    power = blocks.square().mean((2, 4, 5), keepdim=True)
    share = 0.75 * power / (power + (16 / 255) ** 2)
    rgb = blocks * torch.rsqrt(power.clamp_min(1e-16))
    return torch.lerp(direction.reshape_as(blocks), rgb, share).reshape_as(direction)


def backward(rgb, target, cfg, i, weights, stats):
    import torch

    from gsplat.losses import l1_loss, ssim_loss

    loss = torch.lerp(
        l1_loss(rgb, target).mean(),
        ssim_loss(rgb.movedim(3, 1), target.movedim(3, 1)),
        cfg["ssim"],
    )
    mse = torch.nn.functional.mse_loss(rgb, target)
    loss = loss + cfg["mse"] * mse
    if cfg["rms"]:
        loss = loss + cfg["rms"] * torch.sqrt(mse + (4 / 255) ** 2)
    if (i - PIVOT) % cfg["every"]:
        loss.backward()
        return loss.detach()

    h, w = target.shape[1:3]
    size = t.q.size_for(h, w)
    top, left = t.q.position("original", i, h, w)
    patch = (slice(None), slice(top, top + size), slice(left, left + size))
    x, y = rgb.detach()[patch], target[patch]
    residual = x - y
    if compressed(cfg, i):
        # ImageNet normalization of (x+1)/2 equals Graphdeco's VGG input
        # normalization of x. Both sides use the same affine map.
        x, y = x.clamp(0, 1) * 0.5 + 0.5, y * 0.5 + 0.5
    feature = t.q.feature_gradient(x, y, weights)
    delta, conflict = t.q.local_direction(feature, residual, True)
    if cfg["local"]:
        delta = local_mix(delta, residual)
    stats.append(conflict)
    grad = torch.autograd.grad(loss, rgb)[0].contiguous()
    grad[patch].add_(delta, alpha=cfg["gain"] / rgb.numel())
    rgb.backward(grad)
    return loss.detach()


def train(r, parent, folder, shared, arm, config, reg, cache, budget, profiles):
    """Run either the common 12–15K interval or a continuation of its sealed state."""
    import torch

    common = arm == "common"
    start = START if common else PIVOT
    end = PIVOT if common else config["end"]
    folder.mkdir(parents=True, exist_ok=True)
    if common:
        ema = t.n.restore(r, parent, shared)
    else:
        t.o.e.restore(r, parent / "fork.pt", PIVOT)
        r.cfg.near_plane = shared["identity"]["band"]
        ema = torch.load(parent / "ema.pt", map_location=r.device, weights_only=True)
    r.cfg.strategy.absgrad = False
    steps = t.n.clocks(r)
    if steps != shared["clocks"] or len(r.splats["means"]) != shared["gaussians"]:
        raise ValueError("Changed optimizer or population")
    stats = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    weights = t.feature_weights(r.device)
    if common:
        allocation = t.redistribute(r, ema, config["swap_bp"])
        if not allocation["moved"] or t.n.clocks(r) != steps:
            raise ValueError("Invalid split")
    torch.cuda.synchronize()
    prep = perf_counter() - tic
    peak = torch.cuda.max_memory_allocated()

    def average(elapsed):
        with torch.no_grad():
            for key, p in r.splats.items():
                ema[key].lerp_(p, 1 - 2 ** (-elapsed / config["half_life"]))

    def step(i):
        data = cache[r.order[i]]
        r.check_camera(i, data["image_id"])
        rgb = t.o.render(r, data)
        target = data["image"][None].float().div_(255)
        loss_fn = t.backward if common else backward
        loss = loss_fn(rgb, target, config, i, weights, stats)
        t.optimize(r, config, i, steps)
        if (i + 1 - START) % t.o.l.INTERVAL == 0:
            average(t.o.l.INTERVAL)
        return loss

    timing = t.n.run_blocks(r, start, end, shared["seconds"] + prep, step)
    torch.cuda.synchronize()
    tic = perf_counter()
    partial = (end - START) % t.o.l.INTERVAL
    if partial:
        if common:
            raise ValueError("Fork must align with EMA clock")
        average(partial)
    conflict = torch.stack(stats).mean().item()
    extra = {}
    if common:
        extra["allocation"] = allocation
        extra["schedule"] = schedule(timing["blocks"], budget, profiles)
    torch.cuda.synchronize()
    finish = perf_counter() - tic
    timing["seconds"] += finish
    timing["peak_bytes"] = max(
        peak,
        timing["peak_bytes"],
        shared["peak_bytes"],
        torch.cuda.max_memory_allocated(),
    )
    if (
        steps != t.q.p.expected(dict(config, end=end))
        or t.n.clocks(r) != steps
        or len(stats) != (t.calls(dict(config, end=end)) if common else calls(config))
        or not 0 <= conflict <= 1
        or any(p.grad is not None for p in r.splats.values())
        or len(r.splats["means"]) != shared["gaussians"]
    ):
        raise ValueError("Invalid updates, feature gradients or population")
    r.scene.validate()
    if common:
        path = folder / "fork.pt"
        t.o.e.save_fork(r, path, end)
        torch.save(t.a.s.d.offload(ema), folder / "ema.pt")
        extra["ema"] = sha256(folder / "ema.pt")
    else:
        path = folder / "final.pt"
        model = {"splats": ema, "step": end - 1, "near_plane": r.cfg.near_plane}
        torch.save(t.a.s.d.offload(model), path)
    t.m.seal(
        folder,
        dict(
            arm=arm,
            config=config,
            identity=shared["identity"],
            registration=reg,
            start=start,
            updates=end,
            prefix_seconds=shared["seconds"],
            prep=prep,
            finish=finish,
            feature_calls=len(stats),
            conflict_fraction=conflict,
            parent=shared["checkpoint"],
            ema_parent=shared["ema"],
            checkpoint=sha256(path),
            clocks=steps,
            gaussians=shared["gaussians"],
            **extra,
            **timing,
        ),
    )
