"""Stage 4R. Controlled tails with an optional one-time fixed-count split at the 4O fork."""

import hashlib
import math
from time import perf_counter

import quality_4q_engine as q
from quality_4p_engine import (
    END,
    FEATURE_START,
    START,
    a,
    feature_weights,
    m,
    n,
    o,
    optimize,
    sha256,
)


def design(base, slack, suffix):
    """Freeze all horizons before launching. Use only historical timing in the extension."""
    # The full 4Q registration is hash-pinned by the launcher.
    if (base["end"], base["period"], base["features"], base["crop"], base["ssim"], base["mse"]) != (
        END,
        2,
        "guard",
        "original",
        0.35,
        1.5,
    ):
        raise ValueError("Expected the original paired 4Q Q3")
    if not (0 < slack < math.inf and 0 < suffix < math.inf):
        raise ValueError("Invalid Q3 reference clock")
    # Feature-enabled steps cost more than the average. Reserve 2.5s and inflate cost 10%.
    extra = 100 * min(18, max(0, math.floor((slack - 2.5) * (END - START) / (110 * suffix))))
    if not extra:
        raise ValueError("No room for the extended arms")
    arms = {}

    def branch(name, control, **mods):
        arms[name] = dict(arms.get(control, base), control=control, **mods)

    branch("repeat", "4q_q3", gain=3.0, coarse=0.0, ramp=0.0, swap_bp=0)
    branch("mid", "repeat", mse=1.125)
    branch("low", "mid", mse=1.0)
    branch("high", "mid", mse=1.25)
    branch("blend", "mid", ssim=0.335, mse=0.875)
    branch("rising", "mid", ramp=0.375)
    branch("falling", "mid", ramp=-0.375)
    branch("shape", "mid", shape=2.2)
    branch("boost", "mid", gain=4.5)
    branch("strong", "boost", gain=6.0)
    branch("coarse", "mid", mse=0.75, coarse=0.75)
    branch("coarse_boost", "coarse", gain=4.5)
    branch("long", "mid", end=END + extra)
    branch("long_q3", "repeat", end=END + extra)
    branch("long_boost", "boost", end=END + extra)
    branch("small_swap", "mid", swap_bp=10)
    branch("swap", "mid", swap_bp=40)
    branch("long_swap", "long", swap_bp=40)
    return arms


def mse_weight(cfg, i):
    t = (i - START) / (cfg["end"] - 1 - START)
    return cfg["mse"] + cfg["ramp"] * (2 * t - 1)


def coarse_error(rgb, target):
    """RGB bias within 4x4 cells. Include partial cells along the right and bottom."""
    import torch.nn.functional as F

    diff = (rgb - target).movedim(-1, 1)
    return F.avg_pool2d(diff, 4, 4, ceil_mode=True, count_include_pad=False).square().mean()


def backward(rgb, target, cfg, i, weights, stats):
    import torch

    from gsplat.losses import l1_loss, ssim_loss

    if not cfg["coarse"] and cfg["gain"] == 3.0:
        # Preserve Q3's exact operations and original deterministic crop sequence.
        point = dict(cfg, mse=mse_weight(cfg, i)) if cfg["ramp"] else cfg
        return q.p.backward(rgb, target, point, i, weights, stats)
    loss = torch.lerp(
        l1_loss(rgb, target).mean(), ssim_loss(rgb.movedim(3, 1), target.movedim(3, 1)), cfg["ssim"]
    )
    loss = loss + mse_weight(cfg, i) * torch.nn.functional.mse_loss(rgb, target)
    if cfg["coarse"]:
        loss = loss + cfg["coarse"] * coarse_error(rgb, target)
    if i < FEATURE_START or i % 2:
        loss.backward()
    else:
        h, w = target.shape[1:3]
        size = q.size_for(h, w)
        top, left = q.position("original", i, h, w)
        patch = (slice(None), slice(top, top + size), slice(left, left + size))
        x, y = rgb.detach()[patch], target[patch]
        g = q.feature_gradient(x, y, weights)
        delta, conflict = q.local_direction(g, x - y, True)
        stats.append(conflict)
        grad = torch.autograd.grad(loss, rgb)[0].contiguous()
        grad[patch].add_(delta, alpha=cfg["gain"] / rgb.numel())
        rgb.backward(grad)
    return loss.detach()


def select_rows(r, bp):
    """Use the unconsumed fitting evidence from step indices 11901..11999."""
    import torch

    state = r.strategy_state
    strategy = r.cfg.strategy
    lineage = r.lineage
    grad = state["grad2d"] / state["count"].clamp_min(1)
    error = state["error_mass"] / state["score_count"].clamp_min(1)
    coverage = state["recycle_coverage"]
    mature = lineage.birth <= START - 500
    supported = (state["score_count"] >= 2) & (grad > 0) & (error > 0) & mature
    score = grad * error.sqrt()
    # Protect high-gradient rows and rows with any high-error observation.
    donors = (
        mature
        & (state["recycle_views"] >= max(2, strategy.recycle_min_views))
        & (coverage <= strategy.recycle_max_coverage)
        & (grad < strategy.grow_grad2d)
        & (state["allocation_high_views"] == 0)
    )
    eligible = supported & ~donors
    parents = eligible.nonzero().flatten()
    candidates = donors.nonzero().flatten()
    cap = len(grad) * bp // 10000
    count = min(cap, len(parents), len(candidates))
    src = parents[score[parents].topk(count).indices]
    dst = candidates[coverage[candidates].topk(count, largest=False).indices]
    mask = torch.zeros_like(eligible)
    discard = torch.zeros_like(eligible)
    mask[src] = True
    discard[dst] = True

    def fingerprint(which):
        return hashlib.sha256(lineage.ids[which].cpu().numpy().tobytes()).hexdigest()

    detail = {
        "cap": cap,
        "parents": len(parents),
        "donors": len(candidates),
        "moved": count,
        "parent_sha256": fingerprint(mask),
        "donor_sha256": fingerprint(discard),
        "parent_mean_grad": grad[src].mean().item() if count else 0.0,
        "donor_max_coverage": coverage[dst].max().item() if count else 0.0,
    }
    return mask, discard, detail


def redistribute(r, ema, bp):
    """Match split children to discarded rows, preserving survivors and all global clocks."""
    if not bp:
        return {}
    import torch

    from gsplat.strategy.ops import split

    with torch.no_grad():
        mask, discard, detail = select_rows(r, bp)
        count = detail["moved"]
        if not count:
            return detail
        keep = ~(mask | discard)
        ids = r.lineage.ids[keep]
        start = r.lineage.next_id
        r.lineage.step = START
        cfg = r.cfg.strategy
        split(
            r.splats,
            r.optimizers,
            r.strategy_state,
            mask,
            mode="long_axis",
            scene=r.lineage,
            discard=discard,
            split_distance=cfg.split_distance,
            opacity_reduction=cfg.opacity_reduction,
        )
        if (
            len(r.splats["means"]) != len(mask)
            or r.lineage.next_id != start + 2 * count
            or not torch.equal(r.lineage.ids[: -2 * count], ids)
            or not torch.equal(
                r.lineage.ids[-2 * count :],
                torch.arange(start, start + 2 * count, device=ids.device),
            )
            or not (r.lineage.birth[-2 * count :] == START).all()
        ):
            raise ValueError("Split changed population or row identity")
        for k, p in r.splats.items():
            ema[k] = torch.cat((ema[k][keep], p[-2 * count :]))
        r.scene.validate()
    return detail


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
    allocation = redistribute(r, ema, cfg["swap_bp"])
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
