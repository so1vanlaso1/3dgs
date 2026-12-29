"""4AD. Structural refinement from sealed 15K and 19K checkpoints."""

import math
from time import perf_counter

import quality_4aa_engine as aa
import quality_4ac_engine as ac
from quality_4aa_engine import t
from run_a05_mip360 import sha256


def design(base):
    if (
        base["end"],
        base["ssim"],
        base["rms"],
        base["domain"],
        base["every"],
        base["period"],
    ) != (21000, 0.35, 0.2, "dual", 2, 2):
        raise ValueError("Expected 4AC C3")
    arms = {}

    def add(name, start=19000, end=21000, **changes):
        cfg = dict(
            base,
            start=start,
            end=end,
            stop=end,
            repair="none",
            strength=0.0,
            edit=False,
            multiscale=False,
        )
        cfg.update(changes)
        arms[name] = cfg

    # Controls for the observed SSIM / PSNR trade-off.
    add("release", rms=0.0)
    add("structure", ssim=0.50)
    add("strong", ssim=0.62, rms=0.10)
    add("pyramid", multiscale=True, ssim=0.50)
    # Compare the geometry of the gradient, its allocation, and timing.
    add("orthogonal", repair="uniform", strength=0.45)
    add("persistent", repair="persistent", strength=0.45)
    add("bridge", repair="persistent", strength=0.45, ssim=0.45)
    add("early_structure", start=15000, ssim=0.50)
    add("early_bridge", start=15000, repair="persistent", strength=0.45, ssim=0.45)
    add(
        "redistribute",
        start=15000,
        repair="persistent",
        strength=0.45,
        ssim=0.45,
        edit=True,
    )
    add("long_structure", end=23000, ssim=0.50)
    add("long_bridge", end=23000, repair="persistent", strength=0.45, ssim=0.45)
    return arms


def repair(residual, structure, previous, persistent, size=16):
    """Project the added SSIM derivative off each block's RGB residual.

    The correction has zero first-order effect on squared RGB error in image
    space, before rasterizer backward, parameter coupling and Adam. Keep
    fitting-camera history on device and detach it between observations.
    """
    import torch
    from torch.nn.functional import pad

    h, w = residual.shape[1:3]
    dh, dw = -h % size, -w % size

    def blocks(x):
        x = pad(x, (0, 0, 0, dw, 0, dh)) if dh or dw else x
        return x.reshape(1, (h + dh) // size, size, (w + dw) // size, size, 3)

    def avg(x):
        return x.mean((2, 4, 5), keepdim=True)

    d, s = blocks(residual.detach()), blocks(structure.detach())
    power = avg(d.square())
    orth = s - (avg(d * s) / power.clamp_min(1e-16)) * d
    # Remove per-channel block bias before estimating unresolved texture.
    if persistent:
        # Edge blocks use only actual pixels. Padding cannot create texture.
        fraction = 1.0
        if dh or dw:
            fraction = power.new_ones(power.shape)
            if dh:
                fraction[:, -1].mul_(1 - dh / size)
            if dw:
                fraction[:, :, :, -1].mul_(1 - dw / size)
        bias = d.mean((2, 4), keepdim=True) / fraction
        texture = (power / fraction - bias.square().mean(-1, keepdim=True)).clamp_min(0)
        # Give priority to blocks that still have variation after removing
        # DC error and whose residual has stalled since earlier observations.
        old = texture if previous is None else previous
        noise = (4 / 255) ** 2
        stalled = ((texture - 0.75 * old) / (0.25 * old + noise)).clamp(0, 1)
        priority = 0.15 + 0.85 * stalled * texture / (power / fraction + noise)
        history = torch.lerp(old, texture, 0.25)
    else:
        priority = torch.ones_like(power)
        history = None
    delta = (priority * orth).reshape(1, h + dh, w + dw, 3)[:, :h, :w]
    return delta, history, priority.mean()


def backward(rgb, target, cfg, i, camera, weights, stats, history, priorities):
    import torch
    import torch.nn.functional as F

    from gsplat.losses import l1_loss, ssim_loss

    if cfg["repair"] == "none" and not cfg["multiscale"]:
        return aa.backward(rgb, target, cfg, i, weights, stats)
    # Intercept only the image-space gradient. One rasterizer backward.
    image = rgb.detach().requires_grad_(True)
    x, y = image.movedim(3, 1), target.movedim(3, 1)
    structural = ssim_loss(x, y)
    if cfg["multiscale"]:
        coarse = ssim_loss(F.avg_pool2d(x, 2), F.avg_pool2d(y, 2))
        structural = torch.lerp(structural, coarse, 0.25)
    mse = F.mse_loss(image, target)
    photo = (1 - cfg["ssim"]) * l1_loss(image, target).mean() + cfg["mse"] * mse
    photo = photo + cfg["rms"] * torch.sqrt(mse + (4 / 255) ** 2)
    sg = torch.autograd.grad(structural, image)[0]
    grad = torch.autograd.grad(photo, image)[0].contiguous()
    grad.add_(sg, alpha=cfg["ssim"])
    if cfg["repair"] != "none":
        delta, current, weight = repair(
            image.detach() - target,
            sg,
            history.get(camera),
            cfg["repair"] == "persistent",
        )
        if current is not None:
            history[camera] = current
        priorities.append(weight)
        grad.add_(delta, alpha=cfg["strength"])
    if (i - aa.PIVOT) % cfg["every"] == 0:
        h, w = target.shape[1:3]
        size = t.q.size_for(h, w)
        top, left = t.q.position("original", i, h, w)
        patch = (slice(None), slice(top, top + size), slice(left, left + size))
        src, ref = image.detach()[patch], target[patch]
        d = src - ref
        if aa.compressed(cfg, i):
            src, ref = src.clamp(0, 1) * 0.5 + 0.5, ref * 0.5 + 0.5
        direction, conflict = t.q.local_direction(
            t.q.feature_gradient(src, ref, weights), d, True
        )
        stats.append(conflict)
        grad[patch].add_(direction, alpha=cfg["gain"] / rgb.numel())
    rgb.backward(grad)
    return photo.detach() + cfg["ssim"] * structural.detach()


def train(r, parent, folder, shared, cfg, registration, cache):
    import torch

    start, end = cfg["start"], cfg["end"]
    if start != shared["updates"]:
        raise ValueError("Wrong fork")
    t.o.e.restore(r, parent / "fork.pt", start)
    r.cfg.near_plane = shared["identity"]["band"]
    ema = torch.load(parent / "ema.pt", map_location=r.device, weights_only=True)
    r.cfg.strategy.absgrad = False
    steps = t.n.clocks(r)
    if steps != shared["clocks"] or len(r.splats["means"]) != shared["gaussians"]:
        raise ValueError("Changed optimizer or population")
    history, priorities, stats, edits = {}, [], [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    weights = t.feature_weights(r.device)
    if cfg["edit"]:
        edits.append(ac.relocate(r, ema, start))
    torch.cuda.synchronize()
    prep = perf_counter() - tic
    peak = torch.cuda.max_memory_allocated()

    def step(i):
        camera = r.order[i]
        data = cache[camera]
        r.check_camera(i, data["image_id"])
        rgb = t.o.render(r, data)
        target = data["image"][None].float().div_(255)
        loss = backward(
            rgb, target, cfg, i, camera, weights, stats, history, priorities
        )
        t.optimize(r, cfg, i, steps)
        if (i + 1 - aa.START) % t.o.l.INTERVAL == 0:
            with torch.no_grad():
                for k, p in r.splats.items():
                    ema[k].lerp_(p, 1 - 2 ** (-t.o.l.INTERVAL / cfg["half_life"]))
        return loss

    timing = t.n.run_blocks(r, start, end, shared["seconds"] + prep, step)
    tic = perf_counter()
    conflict = torch.stack(stats).mean().item()
    priority = torch.stack(priorities).mean().item() if priorities else None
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
        t.n.clocks(r) != steps
        or any(p.grad is not None for p in r.splats.values())
        or len(r.splats["means"]) != shared["gaussians"]
        or any(not torch.isfinite(p).all() for p in ema.values())
    ):
        raise ValueError("Invalid final state")
    r.scene.validate()
    path = folder / "final.pt"
    torch.save(
        t.a.s.d.offload(
            {"splats": ema, "step": end - 1, "near_plane": r.cfg.near_plane}
        ),
        path,
    )
    t.m.seal(
        folder,
        dict(
            arm=folder.name,
            config=cfg,
            identity=shared["identity"],
            registration=registration,
            start=start,
            updates=end,
            prefix_seconds=shared["seconds"],
            prep=prep,
            finish=finish,
            feature_calls=len(stats),
            conflict_fraction=conflict,
            edits=edits,
            priority=priority,
            repair_steps=len(priorities),
            tracked_cameras=len(history),
            parent=shared["checkpoint"],
            ema_parent=shared["ema"],
            checkpoint=sha256(path),
            clocks=steps,
            gaussians=shared["gaussians"],
            **timing,
        ),
    )


def validate(folder, parent, cfg, registration):
    from run_quality_4n import check_blocks

    rec = t.m.receipt(folder)
    start, end = cfg["start"], cfg["end"]
    corrected = cfg["repair"] != "none"
    expected = {
        "arm": folder.name,
        "config": cfg,
        "identity": parent["identity"],
        "registration": registration,
        "start": start,
        "updates": end,
        "prefix_seconds": parent["seconds"],
        "feature_calls": (end - start) // cfg["every"],
        "repair_steps": (end - start) if corrected else 0,
        "clocks": t.q.p.expected(cfg),
        "gaussians": parent["gaussians"],
        "parent": parent["checkpoint"],
        "ema_parent": parent["ema"],
        "checkpoint": sha256(folder / "final.pt"),
    }
    if (
        parent["updates"] != start
        or any(rec[k] != v for k, v in expected.items())
        or not 0 <= rec["conflict_fraction"] <= 1
        or (not 0 <= rec["priority"] <= 1 if corrected else rec["priority"] is not None)
        or (
            not 0 < rec["tracked_cameras"] <= end - start
            if cfg["repair"] == "persistent"
            else rec["tracked_cameras"] != 0
        )
        or len(rec["edits"]) != int(cfg["edit"])
        or any(not 0 <= n <= parent["gaussians"] // 1000 for n in rec["edits"])
        or not all(0 <= rec[k] < math.inf for k in ("prep", "finish"))
        or rec["seconds"] != rec["blocks"][-1]["cumulative"] + rec["finish"]
    ):
        raise ValueError(f"Invalid 4AD receipt {folder}")
    check_blocks(rec, start, parent["seconds"] + rec["prep"])
    return rec
