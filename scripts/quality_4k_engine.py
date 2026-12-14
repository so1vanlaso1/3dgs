"""Full-view continuation experiments from the registered 9k Calypso state."""

import math
from time import perf_counter

import a07_quality_engine as e
from a07_quality_engine import FORK, a
from run_a05_mip360 import read_json, sha256, write_json

# End (exclusive), growth stop (exclusive), high-order SH accumulation, detail term.
ARMS = {
    "full_prefix": (e.END, 12000, 1, False),
    "growth15": (e.END, 15000, 1, False),
    "short": (16000, 12000, 4, False),
    "detail": (16000, 12000, 4, True),
}


def texture_loss(rgb, target):
    """Penalize missing local contrast only where the predicted pattern agrees."""
    import torch

    def centered(x):
        h, w = x.shape[1:3]
        gray = x[:, : h // 4 * 4, : w // 4 * 4].mean(-1)
        blocks = gray.reshape(-1, h // 4, 4, w // 4, 4)
        return blocks - blocks.mean((2, 4), keepdim=True)

    x, y = centered(rgb), centered(target)
    # A fixed noise floor bounds derivatives, and detached weights prevent
    # reducing the loss by making the pattern less correlated with the target.
    floor = (2 / 255) ** 2
    sx = (x.square().mean((2, 4)) + floor).sqrt()
    sy = (y.square().mean((2, 4)) + floor).sqrt()
    with torch.no_grad():
        agreement = ((x * y).mean((2, 4)) / (sx * sy)).clamp(0, 1)
    return (agreement * torch.relu(sy - sx)).mean()


def detail_backward(r, data, step, stats, weight=0.6):
    """Same full-view RGB, SSIM and attribution as the reference plus one fitting loss."""
    import torch

    from gsplat.losses import l1_loss, ssim_loss

    if "mask" in data or "exposure" in data:
        raise ValueError("Expected unmasked fitting images without exposure")
    r.cfg.strategy.absgrad = stats
    target = data["image"][None].to(r.device, non_blocking=True).float().div_(255)
    rgb, _, info = r.stage.render(
        r.scene.id,
        camtoworlds=data["camtoworld"][None].to(r.device, non_blocking=True),
        Ks=data["K"][None].to(r.device, non_blocking=True),
        width=target.shape[2],
        height=target.shape[1],
        sh_degree=min(3, step // r.cfg.sh_degree_interval),
        eps2d=0.3,
        near_plane=r.cfg.near_plane,
        far_plane=r.cfg.far_plane,
    )
    if stats:
        a.s.g.observe(r, step, info, rgb, target, int(data["image_id"]), True)
    loss = torch.lerp(
        l1_loss(rgb, target).mean(),
        ssim_loss(rgb.movedim(3, 1), target.movedim(3, 1)),
        r.cfg.ssim_lambda,
    )
    loss = loss + weight * texture_loss(rgb, target)
    loss.backward()
    if stats:
        r.cfg.strategy._update_state(r.splats, r.strategy_state, info, packed=True)
    return loss.detach()


def rates(step, end):
    if end == e.END:
        return a.g.rates(step)
    f = (step - FORK) / (end - FORK - 1)
    return 0.01 ** (0.3 + 0.7 * f), 0.6 + 0.4 * math.cos(math.pi * f)


def update(r, pos, other, pending, period, flush):
    # Let autograd accumulate into shN.grad. Always flush before changing row IDs.
    pending += 1
    for k, opt in r.optimizers.items():
        scale = pos if k == "means" else other
        if k == "shN":
            if pending < period and not flush:
                continue
            if pending > 1:
                r.splats[k].grad.mul_(1 / pending)
                scale *= math.sqrt(pending)
        opt.param_groups[0]["lr"] = r.base_lr[k] * scale
        opt.step()
        opt.zero_grad(set_to_none=True)
    return 0 if flush or pending == period else pending


def continuation(r, folder, arm, identity, prefix):
    import torch

    parent = read_json(prefix / "completed.json")
    if parent["identity"] != identity or sha256(prefix / "fork.pt") != parent["checkpoint"]:
        raise ValueError("Wrong parent")
    e.restore(r, prefix / "fork.pt", FORK)
    end, stop, period, detail = ARMS[arm]
    if "shN" not in r.optimizers:
        raise ValueError("Missing higher-order SH")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    r.cfg.near_plane = identity["band"]
    ema = {k: p.detach().clone() for k, p in r.splats.items()}
    pending = sh_steps = 0
    restarts = []
    progress = []
    for step in range(FORK, end):
        data = r.trainset[r.order[step]]
        r.check_camera(step, int(data["image_id"]))
        stats = step < stop
        edit = stats and step % 100 == 0
        if detail:
            loss = detail_backward(r, data, step, stats)
        else:
            loss = a.s.g.compute(r, data, step, fast=True, stats=stats)[0]
        pending = update(r, *rates(step, end), pending, period, edit or step + 1 == end)
        sh_steps += int(not pending)
        if edit:
            r.lineage.step = step
            args = (r.splats, r.optimizers, r.strategy_state, step)
            r.cfg.strategy._grow_gs(*args, scene=r.lineage)
            r.cfg.strategy._prune_gs(*args, scene=r.lineage)
            for k in ("grad2d", "count"):
                r.strategy_state[k].zero_()
            ema.clear()
            ema.update({k: p.detach().clone() for k, p in r.splats.items()})
            restarts.append(step)
        elapsed = (step + 1 - FORK) % a.s.d.EMA_INTERVAL
        if not elapsed or step + 1 == end:
            a.s.d.average(r.splats, ema, elapsed or a.s.d.EMA_INTERVAL)
        if (step + 1) % 10 == 0 or step + 1 == end:
            torch.cuda.synchronize()
            if not math.isfinite(loss.item()):
                raise FloatingPointError(step)
            if (step + 1) % 1000 == 0 or step + 1 == end:
                elapsed_seconds = parent["seconds"] + perf_counter() - tic
                progress.append(
                    {
                        "updates": step + 1,
                        "seconds": elapsed_seconds,
                        "gaussians": len(r.splats["means"]),
                        "shN_steps": sh_steps,
                    }
                )
                print(
                    step + 1,
                    end,
                    round(elapsed_seconds, 2),
                    len(r.splats["means"]),
                    flush=True,
                )
    seconds = parent["seconds"] + perf_counter() - tic
    peak = max(parent["peak_bytes"], torch.cuda.max_memory_allocated())
    r.scene.validate()
    if pending or r.reset_steps != [3000, 6000]:
        raise ValueError("Unflushed gradients or unexpected resets")
    write_json(folder / "growth.json", r.strategy_state["growth_history"])
    write_json(folder / "progress.json", progress)
    path = folder / "final.pt"
    model = {
        "splats": ema,
        "raw": r.splats.state_dict(),
        "step": end - 1,
        "near_plane": r.cfg.near_plane,
        "ids": r.lineage.ids,
        "birth": r.lineage.birth,
    }
    torch.save(a.s.d.offload(model), path)
    return {
        "arm": arm,
        "identity": identity,
        "updates": end,
        "seconds": seconds,
        "prefix_seconds": parent["seconds"],
        "parent": parent["checkpoint"],
        "peak_bytes": peak,
        "checkpoint": sha256(path),
        "counts": {"full": end - FORK},
        "ema_restarts": restarts,
        "shN_steps": sh_steps,
    }
