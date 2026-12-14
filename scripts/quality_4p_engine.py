"""Stage 4P. Independent full-view continuations of a sealed 4O prefix."""

import math
from pathlib import Path
from time import perf_counter

import quality_4o_engine as o
from quality_4o_engine import END, START, a, m, n
from run_a05_mip360 import sha256

PATCH = 384
FEATURE_START = 14000
WEIGHT_FILE = "vgg16-397923af.pth"


def design(budget, plain_seconds, prefix):
    """Freeze the longer horizons using prior timing alone, before training either lane."""
    if not 0 < prefix < plain_seconds <= budget:
        raise ValueError("Invalid reference time")
    count = (budget - prefix - 4) * (END - START) / (plain_seconds - prefix)

    def horizon(factor):
        return max(END, min(24000, START + 100 * int(count * factor / 100)))

    arms = {}

    def branch(name, control, **mods):
        parent = arms.get(control, {})
        arms[name] = dict(parent, control=control, **mods)

    branch(
        "plain",
        "plain",
        ssim=0.2,
        mse=0.0,
        shape=1.0,
        polish=False,
        half_life=64,
        features="off",
        period=1,
        end=END,
    )
    branch("average", "plain", half_life=256)
    branch("polish", "plain", polish=True)
    branch("shape", "polish", shape=1.6)
    branch("structure", "polish", ssim=0.32)
    branch("anchor", "structure", mse=1.5)
    branch("combined", "anchor", shape=1.6)
    branch("features", "polish", features="free")
    branch("guarded", "features", features="guard")
    branch("hybrid", "combined", features="guard")
    branch("paired", "combined", period=2)
    branch("extra", "combined", end=horizon(1.0))
    branch("stretch", "paired", end=horizon(1.06))
    return arms


def rates(cfg, i):
    end = cfg["end"]
    if not START <= i < end:
        raise ValueError(i)
    t = max(0.0, (i + 1 - end + 1800) / 1800)
    fade = 0.6 + 0.4 * math.cos(math.pi * t) if cfg["polish"] else 1.0
    # The late taper is shared by all groups. No position-rate jump at the fork.
    return 0.01 ** (i / a.stage.END) * fade, fade


def optimize(r, cfg, i, steps):
    import torch
    from quality_4m_triton import update

    pos, fade = rates(cfg, i)
    with torch.no_grad():
        for k, opt in r.optimizers.items():
            p = r.splats[k]
            if p.grad is None or p.grad.shape != p.shape or p.grad.dtype != p.dtype:
                raise ValueError(f"Bad gradient for {k}")
            rate = pos if k == "means" else fade
            if k in ("scales", "quats", "opacities"):
                rate *= cfg["shape"]
            if k == "shN" and cfg["period"] == 2:
                if (i + 1 - START) % 2:
                    continue  # Keep grad for the next backward on the same row identities.
                p.grad.mul_(0.5)
                rate *= math.sqrt(2)
            steps[k] += 1
            state = opt.state[p]
            state["step"].add_(1)
            group = opt.param_groups[0]
            group["lr"] = rate * r.base_lr[k]
            update(p, p.grad, state, steps[k], group["lr"], group["eps"])
            opt.zero_grad(set_to_none=True)


def expected(cfg):
    end = cfg["end"]
    if (end - START) % cfg["period"]:
        raise ValueError("An incomplete gradient pair would be dropped")
    return dict(dict.fromkeys(o.bench.GROUPS, end), shN=START + (end - START) // cfg["period"])


def feature_weights(device):
    """Use four frozen convolutions only. No classifier or LPIPS calibration in training."""
    import torch

    path = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHT_FILE
    state = torch.load(path, map_location="cpu", weights_only=True)
    layers = []
    for i in (0, 2, 5, 7):
        w, b = [
            state[f"features.{i}.{name}"].to(device, torch.bfloat16) for name in ("weight", "bias")
        ]
        layers.append((w.contiguous(memory_format=torch.channels_last), b))
    mean, std = [
        torch.tensor(x, device=device).view(1, 3, 1, 1)
        for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ]
    return layers, mean, std


def feature_gradient(x, y, weights):
    import torch
    import torch.nn.functional as F

    layers, mean, std = weights

    def extract(patch):
        z = ((patch.movedim(-1, 1) - mean) / std).to(layers[0][0].dtype)
        for j, (w, b) in enumerate(layers):
            if j == 2:
                z = F.max_pool2d(z, 2)
            z = F.relu(F.conv2d(z, w, b, padding=1))
            if j in (1, 3):
                yield z

    src = x.detach().requires_grad_(True)
    loss = sum(
        (p - t).abs().mean(dtype=torch.float32)
        for p, t in zip(extract(src), extract(y), strict=True)
    )
    return torch.autograd.grad(loss, src)[0]


def local_direction(g, residual, guard):
    """Bound feature RMS per 8x8 RGB block. Optionally remove RGB-conflicting components."""
    import torch

    h, w = g.shape[1:3]

    def blocks(x):
        return x.reshape(1, h // 8, 8, w // 8, 8, 3)

    def avg(x):
        return x.mean((2, 4, 5), keepdim=True)

    v, d = blocks(g), blocks(residual)
    dot = avg(v * d)
    if guard:
        v = v - (dot.clamp_max(0) / avg(d.square()).clamp_min(1e-16)) * d
    unit = v * torch.rsqrt(avg(v.square()).clamp_min(1e-20))
    return unit.reshape_as(g), (dot < 0).float().mean()


def backward(rgb, target, cfg, i, weights, stats):
    import torch

    from gsplat.losses import l1_loss, ssim_loss

    loss = torch.lerp(
        l1_loss(rgb, target).mean(), ssim_loss(rgb.movedim(3, 1), target.movedim(3, 1)), cfg["ssim"]
    )
    if cfg["mse"]:
        loss = loss + cfg["mse"] * torch.nn.functional.mse_loss(rgb, target)
    if weights is None or i < FEATURE_START or i % 2:
        loss.backward()
    else:
        # A deterministic random-access crop, independent of scene and of all residuals.
        h, w = target.shape[1:3]
        size = min(PATCH, h // 8 * 8, w // 8 * 8)
        idx = (i - FEATURE_START) // 2 + 1
        top = int((idx * 0.7548776662466927 % 1) * (h - size + 1))
        left = int((idx * 0.5698402909980532 % 1) * (w - size + 1))
        patch = (slice(None), slice(top, top + size), slice(left, left + size))
        x, y = rgb.detach()[patch], target[patch]
        g = feature_gradient(x, y, weights)
        delta, conflicts = local_direction(g, x - y, cfg["features"] == "guard")
        stats.append(conflicts)
        # Backpropagate through the renderer just once. Work in FP32 RGB units.
        grad = torch.autograd.grad(loss, rgb)[0].contiguous()
        grad[patch].add_(delta, alpha=3.0 / rgb.numel())
        rgb.backward(grad)
    return loss.detach()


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
    weights = feature_weights(r.device) if cfg["features"] != "off" else None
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
        loss = backward(rgb, target, cfg, i, weights, stats)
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
        n.clocks(r) != steps
        or steps != expected(cfg)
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
