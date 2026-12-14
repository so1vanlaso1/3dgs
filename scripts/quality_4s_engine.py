"""4S. Fresh paired initializations and matched random-parent controls for 4R."""

import hashlib
import random
import struct
from pathlib import Path
from time import perf_counter

from quality_4r_engine import (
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
from run_a05_mip360 import read_json, write_json

SEEDS = (43, 44, 45)


def design(arms):
    """Cross two feature gains with three split budgets. Hold donors fixed for random controls."""
    return {
        "strong": dict(arms["strong"], control="mid"),
        "mid": dict(arms["mid"], control="a0"),
        "small_swap": dict(arms["small_swap"]),
        "swap": dict(arms["swap"]),
        "strong_small": dict(arms["strong"], control="strong", swap_bp=10),
        "strong_swap": dict(arms["strong"], control="strong", swap_bp=40),
        "random_small": dict(
            arms["strong"], control="strong_small", swap_bp=10, random_parent=True
        ),
        "random_swap": dict(arms["strong"], control="strong_swap", swap_bp=40, random_parent=True),
    }


def order_for(seed, count):
    if seed not in SEEDS or count < 1:
        raise ValueError("Invalid seed or fitting set")
    epoch = list(range(count))
    seq = []
    rng = random.Random(seed + 104729)
    while len(seq) < a.stage.END:
        rng.shuffle(epoch)
        seq.extend(epoch)
    return seq[: a.stage.END]


def order_hash(order):
    return hashlib.sha256(struct.pack("<30000q", *order)).hexdigest()


# Keep the original runner's configuration checks. Set the new seed BEFORE
# constructing the model so it governs both splat initialization and the loader.
def runner(folder, job, scene, arm, seed):
    import torch
    from a05_mip360_worker import Config

    cfg = read_json(Path(job["config"]))
    strategy, run = a.stage.worker_types()
    st = strategy(**cfg.pop("strategy"))
    if (
        cfg["seed"] != 42
        or cfg["max_steps"] != a.stage.END
        or cfg["near_plane"] != 0.01
        or not cfg["packed"]
        or st.refine_stop_iter != 20001
        or st.reset_every != 3000
        or st.refine_every != 100
        or st.score_every != 10
        or not st.absgrad
    ):
        raise ValueError("Unexpected A06 configuration")
    st.fused_recycling = arm == "uniform"
    cfg.update(
        seed=seed,
        strategy=st,
        load_exposure=False,
        data_dir=job["data"],
        result_dir=str(folder),
        record_experiment=False,
        timed_eval_seconds=[],
    )
    r = run(Config(**cfg), "a0", job, None)
    if read_json(folder / "development_split.json") != a.split_for(scene):
        raise ValueError("Unexpected camera split")
    a.configure(len(r.trainset))
    if (
        r.cfg.seed != seed
        or r.order != order_for(seed, len(r.trainset))
        or r.camera_sha != order_hash(r.order)
    ):
        raise ValueError("Initialization seed or fitting order changed")
    r.arm = "fast" if arm == "uniform" else "fixed"
    r.phases = a.s.schedule(r.arm, r.order)[: a.g.FORK]
    r.base_lr = {k: o.param_groups[0]["lr"] for k, o in r.optimizers.items()}
    r.scheduler = torch.optim.lr_scheduler.ExponentialLR(
        r.optimizers["means"], 0.01 ** (1 / a.stage.END)
    )
    write_json(folder / "camera_order.json", r.order)
    return r


# Random arms preserve the 4R support, donor ranking and split operation. A private
# generator samples without replacement and does not advance the training RNG.
def random_rows(r, bp):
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
    rng = torch.Generator(device=parents.device).manual_seed(r.cfg.seed + 340001)
    src = parents[torch.randperm(len(parents), generator=rng, device=parents.device)[:count]]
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


def random_split(r, ema, bp):
    """Match split children to discarded rows, preserving survivors and all global clocks."""
    if not bp:
        return {}
    import torch

    from gsplat.strategy.ops import split

    with torch.no_grad():
        mask, discard, detail = random_rows(r, bp)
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
