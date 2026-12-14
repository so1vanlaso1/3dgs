"""Stage 4O. Full-view fitting, early dense Triton and paired structural supervision."""

from time import perf_counter
from types import SimpleNamespace

import quality_4n_engine as n
from quality_4n_engine import END, FORK, START, a, bench, e, l, m
from run_a05_mip360 import sha256

ARMS = ("plain", "structure", "contrast")
WEIGHTS = {"plain": 0.20, "structure": 0.35, "contrast": 0.35}
CHECKS = (601, 901, 3001, 6001, 9001, 11901)


def cache_views(r):
    """Cache only fitting pixels and camera tensors. Charge the transfer once per method."""
    import torch

    torch.cuda.synchronize()
    tic = perf_counter()
    cache = []
    for i in range(len(r.trainset)):
        data = r.trainset[i]
        if int(data["image_id"]) != i or "mask" in data or "exposure" in data:
            raise ValueError("Expected ordered fitting cameras without masks or exposure")
        # compute() divides its float conversion in place. Never alias the cache.
        if data["image"].dtype != torch.uint8:
            raise ValueError("Preload original 8-bit images before caching")
        cache.append(
            dict(
                image_id=i,
                **{
                    k: data[k].to(r.device, non_blocking=True) for k in ("K", "image", "camtoworld")
                },
            )
        )
    torch.cuda.synchronize()
    return cache, perf_counter() - tic


def correction(pred, target):
    """Estimate attenuation only where local luminance detail has matching phase."""
    import torch
    import torch.nn.functional as F

    def pool(x, size):
        return F.avg_pool2d(x, size, 1, size // 2, count_include_pad=False)

    with torch.no_grad():

        def high(x):
            gray = x.mean(-1).unsqueeze(1)
            return gray - pool(gray, 5)

        p, t = high(pred), high(target)
        power = pool(t.square(), 9)
        cross = pool(t * p, 9)
        noise = (2 / 255) ** 2
        corr = cross / ((power + noise) * (pool(p.square(), 9) + noise)).sqrt()
        support = ((corr - 0.5) * 2).clamp(0, 1)
        missing = (1 - cross / power.clamp_min(noise)).clamp(0, 0.25)
        return (t * missing * support).clamp(-6 / 255, 6 / 255).movedim(1, 3)


def render(r, data):
    return r.stage.render(
        r.scene.id,
        camtoworlds=data["camtoworld"][None],
        Ks=data["K"][None],
        width=data["image"].shape[1],
        height=data["image"].shape[0],
        sh_degree=3,
        eps2d=0.3,
        near_plane=r.cfg.near_plane,
        far_plane=r.cfg.far_plane,
    )[0]


def targets(r, cache):
    import torch

    with torch.no_grad():
        extras = []
        stats = []
        for data in cache:
            target = data["image"][None].float().div(255)
            delta = correction(render(r, data), target)
            extras.append((target + delta).clamp_(0, 1))
            stats.append(
                torch.stack(
                    [delta.abs().mean(), delta.abs().amax(), (delta.abs() > 1 / 255).float().mean()]
                )
            )
        values = torch.stack(stats)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Invalid fitting targets")
        return extras, {
            "cameras": len(cache),
            "mean_abs": values[:, 0].mean().item(),
            "max_abs": values[:, 1].max().item(),
            "above_one": values[:, 2].mean().item(),
        }


def rates(i):
    if not 0 <= i < START:
        raise ValueError(i)
    return 0.01 ** (i / a.stage.END), a.g.rates(i)[1] if i >= FORK else 1.0


def prefix_update(r, i):
    """Initialize Adam normally. Compare live updates with scratch fused after row edits."""
    import torch

    pos, other = rates(i)
    for k, opt in r.optimizers.items():
        opt.param_groups[0]["lr"] = r.base_lr[k] * (pos if k == "means" else other)
    if i < CHECKS[0]:
        for opt in r.optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        return None

    from quality_4m_triton import update

    check = i in CHECKS
    if check:
        if set(n.clocks(r).values()) != {i}:
            raise ValueError("Adam clocks changed across refinement")
        ref = bench.Scratch(r, "fused")
        for k, opt in ref.opts.items():
            ref.params[k].grad = r.splats[k].grad
            opt.step()
    with torch.no_grad():
        for k, opt in r.optimizers.items():
            p = r.splats[k]
            state = opt.state[p]
            group = opt.param_groups[0]
            if not (
                p.is_contiguous()
                and state["exp_avg"].is_contiguous()
                and state["exp_avg_sq"].is_contiguous()
                and group["params"][0] is p
                and p.grad is not None
                and p.grad.shape == p.shape
            ):
                raise ValueError(f"Unsafe Adam layout at {i}, {k}")
            state["step"].add_(1)
            update(p, p.grad, state, i + 1, group["lr"], group["eps"])
            opt.zero_grad(set_to_none=True)
    if check:
        diff = bench.differences(ref, SimpleNamespace(opts=r.optimizers, params=r.splats))
        if any(not 0 <= diff[k] <= bench.LIMITS[k] for k in ("parameter_abs", "moment_rel")):
            raise ValueError(f"Adam mismatch at {i}: {diff}")
        return dict(step=i, camera=r.order[i], **diff)


def prefix(r, root, identity, reg, setup, cache, transfer):
    import torch

    folder = root / "shared"
    folder.mkdir(exist_ok=True)
    r.cfg.near_plane = 0.01
    checks = []
    ema = {}

    def step(i):
        data = cache[r.order[i]]
        r.check_camera(i, data["image_id"])
        if i == FORK:
            r.cfg.near_plane = identity["band"]
        loss = a.s.g.compute(r, data, i, fast=True, stats=True)[0]
        row = prefix_update(r, i)
        if row is not None:
            checks.append(row)
        # Stage 4's 15K boundary is later than the last edit here. Suppress
        # the 9K reset explicitly, as in the no-reset branch of Stage 4M.
        if i < FORK:
            a.s.refine(r, i)
        elif i % 100 == 0:
            r.lineage.step = i
            args = (r.splats, r.optimizers, r.strategy_state, i)
            r.cfg.strategy._grow_gs(*args, scene=r.lineage)
            r.cfg.strategy._prune_gs(*args, scene=r.lineage)
            for key in ("grad2d", "count"):
                r.strategy_state[key].zero_()
            ema.clear()
            ema.update({k: p.detach().clone() for k, p in r.splats.items()})
        if i >= FORK and not (i + 1 - FORK) % l.INTERVAL:
            a.s.d.average(r.splats, ema, l.INTERVAL)
        return loss

    timing = n.run_blocks(r, 0, START, setup + transfer, step)
    r.scene.validate()
    e.save_fork(r, folder / "fork.pt", START)
    torch.save(a.s.d.offload(ema), folder / "ema.pt")
    m.seal(
        folder,
        dict(
            identity=identity,
            registration=reg,
            updates=START,
            setup=setup + transfer,
            transfer=transfer,
            checks=checks,
            checkpoint=sha256(folder / "fork.pt"),
            ema=sha256(folder / "ema.pt"),
            growth=r.strategy_state["growth_history"],
            resets=list(r.reset_steps),
            clocks=n.clocks(r),
            gaussians=len(r.splats["means"]),
            **timing,
        ),
    )


def train(r, root, arm, shared, cache):
    import torch

    from gsplat.losses import l1_loss, ssim_loss

    folder = root / arm
    folder.mkdir(exist_ok=True)
    ema = n.restore(r, root, shared)
    steps = n.clocks(r)
    r.cfg.strategy.absgrad = False
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    extras, detail = targets(r, cache) if arm == "contrast" else (None, {})
    torch.cuda.synchronize()
    prep = perf_counter() - tic
    peak = torch.cuda.max_memory_allocated()

    def step(i):
        cam = r.order[i]
        data = cache[cam]
        r.check_camera(i, data["image_id"])
        rgb = render(r, data)
        target = data["image"][None].float().div_(255)
        structure = extras[cam] if extras is not None else target
        loss = torch.lerp(
            l1_loss(rgb, target).mean(),
            ssim_loss(rgb.movedim(3, 1), structure.movedim(3, 1)),
            WEIGHTS[arm],
        )
        loss.backward()
        n.apply(r, "position", i, steps)
        if (i + 1 - FORK) % l.INTERVAL == 0:
            a.s.d.average(r.splats, ema, l.INTERVAL)
        return loss.detach()

    timing = n.run_blocks(r, START, END, shared["seconds"] + prep, step)
    torch.cuda.synchronize()
    tic = perf_counter()
    snapshot = l.endpoint_ema(r.splats, ema, END)
    torch.cuda.synchronize()
    timing["seconds"] += perf_counter() - tic
    timing["peak_bytes"] = max(
        peak, timing["peak_bytes"], shared["peak_bytes"], torch.cuda.max_memory_allocated()
    )
    if n.clocks(r) != steps or shared["gaussians"] != len(r.splats["means"]):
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
            weight=WEIGHTS[arm],
            identity=shared["identity"],
            registration=shared["registration"],
            updates=END,
            start=START,
            prefix_seconds=shared["seconds"],
            target_seconds=prep,
            detail=detail,
            parent=shared["checkpoint"],
            ema_parent=shared["ema"],
            checkpoint=sha256(folder / "final.pt"),
            clocks=steps,
            gaussians=shared["gaussians"],
            **timing,
        ),
    )


def matched(r, folder, identity, reg):
    """Raw A0 at the candidate update count, used solely as a diagnostic."""
    import torch

    timing = n.run_blocks(r, 0, END, 0, lambda i: a.baseline(r, i))
    r.scene.validate()
    model = {
        "splats": r.splats.state_dict(),
        "step": END - 1,
        "near_plane": 0.01,
        "ids": r.lineage.ids,
        "birth": r.lineage.birth,
    }
    torch.save(a.s.d.offload(model), folder / "final.pt")
    m.seal(
        folder,
        dict(
            arm="a0",
            identity=identity,
            registration=reg,
            updates=END,
            growth=r.strategy_state["growth_history"],
            checkpoint=sha256(folder / "final.pt"),
            gaussians=len(r.splats["means"]),
            **timing,
        ),
    )
