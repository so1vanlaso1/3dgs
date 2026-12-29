"""4Z controlled suffix experiments. Only fitting pixels enter the optimizer."""

import math
from time import perf_counter
from types import SimpleNamespace

import quality_4t_engine as t
from quality_4p_engine import START
from quality_4r_engine import mse_weight, q
from run_a05_mip360 import sha256

PIVOT = 15000
FREEZE_STEPS = 1200
PRIMARY = "F_combined"
GEOMETRY = ("means", "scales", "quats", "opacities")


def design(base):
    if (base["period"], base["gain"], base["swap_bp"], base["ramp"], base["end"]) != (
        2,
        9,
        40,
        0,
        19178,
    ):
        raise ValueError("Wrong 4Y control")
    arms = {}

    def add(
        name,
        control,
        end=18000,
        freeze=False,
        residual=False,
        quant=False,
        budget=False,
        detail=False,
    ):
        arms[name] = dict(
            base,
            control=control,
            end=end,
            freeze=freeze,
            residual=residual,
            quant=quant,
            budget=budget,
            detail=detail,
        )

    add("A175", "4Y", 17500)
    add("A180", "4Y")
    add("A190", "4Y", 19000)
    add("B_freeze", "A180", freeze=True)
    add("C_color", "B_freeze", freeze=True, residual=True)
    add("D_png", "A180", quant=True)
    add("E_budget", "4Y", 19178, budget=True)
    add(PRIMARY, "E_budget", 19178, True, True, True, True)
    add("G_fixed", "C_color", freeze=True, residual=True, quant=True)
    add("H_png_budget", "E_budget", 19178, quant=True, budget=True)
    add("I_color_budget", "E_budget", 19178, freeze=True, residual=True, budget=True)
    add("J_detail", "D_png", quant=True, detail=True)
    return arms


def horizon(budget, elapsed, last):
    # One forecast before the LR taper. Reserve 3 seconds for calibration and
    # inflate the latest feature-enabled block cost by 4 percent.
    if not (0 < last <= elapsed < math.inf and 0 < budget < math.inf):
        raise ValueError("Invalid forecast clock")
    remaining = (budget - elapsed - 3) * 1000 / (1.04 * last)
    return max(PIVOT + 1800, min(19178, PIVOT + 100 * math.floor(remaining / 100)))


def expected(cfg):
    steps = q.p.expected(cfg)
    if cfg["freeze"]:
        steps.update(dict.fromkeys(GEOMETRY, cfg["end"] - FREEZE_STEPS))
    return steps


def color_loss(diff):
    """Reward signed local color bias, downweight alternating edge residuals."""
    import torch.nn.functional as F

    x = diff.movedim(-1, 1)

    def pool(v):
        return F.avg_pool2d(v, 8, 8, ceil_mode=True, count_include_pad=False)

    bias = pool(x)
    coherence = bias.detach().square() / (pool(x.detach().square()) + (2 / 255) ** 2)
    return (bias.square() * coherence).mean()


def quantize(x):
    return x.clamp(0, 1).mul(255).round().div(255)


def detail_scale(x, y):
    """Allocate a bounded feature gradient boost to blocks missing target texture."""
    import torch.nn.functional as F

    def contrast(z):
        z = z.movedim(-1, 1)

        def avg(a):
            return F.avg_pool2d(a, 8, 8)

        return (avg(z.square()) - avg(z).square()).clamp_min(0).mean(1, keepdim=True)

    ref = contrast(y)
    deficit = ((ref - contrast(x)) / (ref + (4 / 255) ** 2)).clamp(0, 1)
    return 1 + 0.5 * F.interpolate(deficit, scale_factor=8, mode="nearest").movedim(1, -1)


def backward(rgb, target, cfg, i, weights, stats):
    color = cfg["residual"] and i >= cfg["end"] - FREEZE_STEPS
    feature = i >= t.FEATURE_START and i % 2 == 0
    if not color and not (feature and cfg["quant"]):
        return t.backward(rgb, target, cfg, i, weights, stats)
    import torch

    from gsplat.losses import l1_loss, ssim_loss

    loss = torch.lerp(
        l1_loss(rgb, target).mean(), ssim_loss(rgb.movedim(3, 1), target.movedim(3, 1)), cfg["ssim"]
    )
    loss = loss + mse_weight(cfg, i) * torch.nn.functional.mse_loss(rgb, target)
    if color:
        loss = loss + 2 * color_loss(rgb - target)
    if feature:
        h, w = target.shape[1:3]
        size = q.size_for(h, w)
        top, left = q.position("original", i, h, w)
        patch = (slice(None), slice(top, top + size), slice(left, left + size))
        x, y = rgb.detach()[patch], target[patch]
        # Straight-through feature derivative at the quantized prediction.
        # Use the original residual for the gradient conflict guard.
        g = q.feature_gradient(quantize(x) if cfg["quant"] else x, y, weights)
        delta, conflict = q.local_direction(g, x - y, True)
        stats.append(conflict)
        if cfg["detail"]:
            delta = delta * detail_scale(x, y)
        grad = torch.autograd.grad(loss, rgb)[0].contiguous()
        grad[patch].add_(delta, alpha=cfg["gain"] / rgb.numel())
        rgb.backward(grad)
    else:
        loss.backward()
    return loss.detach()


def train(r, parent, folder, shared, arm, config, reg, cache, budget):
    import torch

    cfg = config.copy()
    folder.mkdir(parents=True, exist_ok=True)
    ema = t.n.restore(r, parent, shared)
    r.cfg.strategy.absgrad = False
    steps = t.n.clocks(r)
    stats = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    weights = t.feature_weights(r.device)
    allocation = t.redistribute(r, ema, cfg["swap_bp"])
    if not allocation["moved"] or t.n.clocks(r) != steps:
        raise ValueError("Invalid split")
    color_only = SimpleNamespace(
        splats=r.splats, base_lr=r.base_lr, optimizers={k: r.optimizers[k] for k in ("sh0", "shN")}
    )
    torch.cuda.synchronize()
    prep = perf_counter() - tic
    peak = torch.cuda.max_memory_allocated()

    def average(elapsed):
        with torch.no_grad():
            for k, p in r.splats.items():
                ema[k].lerp_(p, 1 - 2 ** (-elapsed / cfg["half_life"]))

    def step(i):
        frozen = cfg["freeze"] and i >= cfg["end"] - FREEZE_STEPS
        if frozen and i == cfg["end"] - FREEZE_STEPS:
            for k in GEOMETRY:
                r.splats[k].requires_grad_(False)
        data = cache[r.order[i]]
        r.check_camera(i, data["image_id"])
        rgb = t.o.render(r, data)
        target = data["image"][None].float().div_(255)
        loss = backward(rgb, target, cfg, i, weights, stats)
        t.optimize(color_only if frozen else r, cfg, i, steps)
        if (i + 1 - START) % t.o.l.INTERVAL == 0:
            average(t.o.l.INTERVAL)
        return loss

    try:
        timing = t.n.run_blocks(r, START, PIVOT, shared["seconds"] + prep, step)
        tick = perf_counter()
        if cfg["budget"]:
            cfg["end"] = horizon(budget, timing["seconds"], timing["blocks"][-1]["seconds"])
        end = cfg["end"]
        decision = perf_counter() - tick
        tail = t.n.run_blocks(r, PIVOT, end, timing["seconds"] + decision, step)
        for key in ("blocks", "telemetry"):
            timing[key].extend(tail[key])
        torch.cuda.synchronize()
        tic = perf_counter()
        partial = (end - START) % t.o.l.INTERVAL
        if partial:
            average(partial)
        conflict = torch.stack(stats).mean().item()
        torch.cuda.synchronize()
        finish = perf_counter() - tic
        timing["seconds"] = tail["seconds"] + finish
        timing["peak_bytes"] = max(
            peak,
            shared["peak_bytes"],
            timing["peak_bytes"],
            tail["peak_bytes"],
            torch.cuda.max_memory_allocated(),
        )
    finally:
        for k in GEOMETRY:
            r.splats[k].requires_grad_(True)
    if (
        len(stats) != t.calls(cfg)
        or not math.isfinite(conflict)
        or t.n.clocks(r) != steps
        or steps != expected(cfg)
        or shared["gaussians"] != len(r.splats["means"])
        or any(p.grad is not None for p in r.splats.values())
    ):
        raise ValueError("Invalid suffix clocks or gradients")
    r.scene.validate()
    model = {"splats": ema, "step": end - 1, "near_plane": r.cfg.near_plane}
    torch.save(t.a.s.d.offload(model), folder / "final.pt")
    t.m.seal(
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
            decision_seconds=decision,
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
