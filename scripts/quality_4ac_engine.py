"""Fitting-only 15K continuations. Nothing in this module reads evaluation scores."""

import math
import random
from collections import Counter, defaultdict
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

from quality_4ab_engine import aa, t
from run_a05_mip360 import sha256

START, END = 15000, 21000
REFERENCE = "C3_dual_rms"
LONG = "C3_long"
SIMPLE = ("C0_standard", "C1_dual", "C2_standard_rms", REFERENCE, "C4_rgb", "C5_sparse")
POLICIES = (
    "random",
    "error",
    "structure",
    "progress",
    "uplift",
    "cost",
    "conflict",
    "recovery",
    "budget",
)


def design(base):
    if (
        base["end"] != END
        or base["every"] != 2
        or base["domain"] != "dual"
        or base["rms"] != 0.2
    ):
        raise ValueError("Expected the 4AB primary")
    variants = {}

    def add(name, route="original", **kwargs):
        cfg = dict(
            base, route=route, tiles=False, edit=False, sh_stride=2, detail=False
        )
        cfg.update(kwargs)
        variants[name] = cfg

    add(SIMPLE[0], domain="standard", rms=0.0)
    add(SIMPLE[1], rms=0.0)
    add(SIMPLE[2], domain="standard")
    add(SIMPLE[4], features="off")
    add(SIMPLE[5], every=4)
    for name in POLICIES:
        add(name, name, every=4)
    add("detail", detail=True)
    add("grow", edit=True)
    add("grow_gated", edit=True)
    variants["grow_gated"]["gate_edit"] = True
    add("grow_recovery", "recovery", every=4, edit=True)
    variants["grow_recovery"]["gate_edit"] = True
    add("sh4", sh_stride=4)
    add("crop", tiles=True)
    add("combined", "recovery", every=4, tiles=True, sh_stride=4, detail=True)
    return variants


def scores(rgb, target, indices):
    import torch

    with torch.no_grad():
        struct = t.q.structural_errors(rgb, target, indices)

        def pixels(v):
            return (
                v.reshape(-1, 3)
                .index_select(0, indices.flatten())
                .view(len(indices), -1)
            )

        rms = (pixels(rgb) - pixels(target)).square().mean(1).sqrt()
        return torch.stack((rms, struct), dim=-1)


class Router:
    """Estimate incremental utility from a treated patch and a disjoint, similar peer.

    Measure both before treatment and again at the next feature opportunity of
    that camera. Interference through shared splats is possible. Use only
    randomized pairs to learn the contextual effect, with shrinkage to zero.
    """

    def __init__(self, h, w, mode, seed):
        self.windows = t.q.grid(h, w)
        self.size = t.q.size_for(h, w)
        self.mode = mode
        self.rng = random.Random(seed + 7127)
        self.history = {}
        self.last = {}
        self.visits = Counter()
        self.rested = Counter()
        self.deferred = 0
        self.effect = defaultdict(float)
        self.samples = Counter()
        self.cost = defaultdict(lambda: [0.0, 0])
        self.trace = Counter()
        self.pending = []
        self.lag = 0
        self.cost_ms = 0.0
        self.outcomes = 0
        self.diff = 0.0
        self.peers = [
            [
                b
                for b, (y, x) in enumerate(self.windows)
                if abs(y - yy) >= self.size or abs(x - xx) >= self.size
            ]
            for yy, xx in self.windows
        ]

    def state(self, camera):
        if camera not in self.history:
            self.history[camera] = [
                {
                    "error": 0.0,
                    "structure": 0.0,
                    "gain": 0.0,
                    "debt": 0.0,
                    "last": -1,
                    "conflict": 0.0,
                }
                for _ in self.windows
            ]
        return self.history[camera]

    @staticmethod
    def context(row):
        return (row["error"] > 0.1, row["structure"] > 0.08, row["gain"] > 0)

    def value(self, row, size):
        mode = self.mode
        if mode == "error":
            return row["error"] - row["structure"] * 0.5
        if mode == "structure":
            return row["structure"]
        if mode == "progress":
            return row["gain"]
        key = (self.context(row), size)
        uplift = self.effect[key] / (8 + self.samples[key])
        value = 0.08 * row["error"] + uplift
        if mode in ("conflict", "recovery", "budget"):
            value *= 1 - 0.75 * row["conflict"]
        if mode in ("recovery", "budget"):
            value += 0.5 * row["debt"]
        if mode in ("cost", "conflict", "recovery", "budget"):
            elapsed, n = self.cost[size]
            # A half-side crop covers one quarter of the region.
            value *= (size / self.size) ** 2 / max(
                0.05, (elapsed + 4 * (size / self.size) ** 2) / (n + 2)
            )
        return value

    def reserve(self, first, second):
        """Spend one feature pass per four updates. Only past fitting data can bid."""

        def bid(camera):
            if self.rested[camera] >= 2 or camera not in self.last:
                return math.inf
            return max(self.value(row, self.size) for row in self.state(camera))

        a, b = bid(first), bid(second)
        delay = b > a or (a == b and self.rng.random() < 0.5)
        winner, other = (second, first) if delay else (first, second)
        self.rested[other] += 1
        self.rested[winner] = 0
        self.deferred += int(delay)
        return 2 if delay else 0

    def quadrant(self, camera, h, w):
        """Leave the full updates untouched. Route only the extra crop."""
        if camera not in self.last:
            return None
        state = self.state(camera)
        idx = max(range(len(state)), key=lambda k: self.value(state[k], self.size))
        y, x = self.windows[idx]
        return 2 * int(2 * y + self.size >= h) + int(2 * x + self.size >= w)

    def choose(self, camera, i):
        state = self.state(camera)
        sizes = [self.size]
        if self.mode in ("cost", "conflict", "recovery", "budget") and self.size >= 64:
            sizes.append((self.size // 16) * 8)
        refresh = self.visits[camera] % 4 == 0
        self.visits[camera] += 1
        explore = not refresh and self.rng.random() < 0.33
        if self.mode == "random":
            idx = self.rng.randrange(len(state))
            reason = "random"
        elif refresh or explore:
            oldest = min(x["last"] for x in state)
            idx = self.rng.choice(
                [k for k, x in enumerate(state) if x["last"] == oldest]
            )
            reason = "refresh" if refresh else "explore"
        else:
            idx = max(
                range(len(state)),
                key=lambda k: max(self.value(state[k], s) for s in sizes),
            )
            reason = "exploit"
        peers = self.peers[idx]
        peer = (
            min(peers, key=lambda k: abs(state[k]["error"] - state[idx]["error"]))
            if peers
            else None
        )
        trial = explore and peer is not None
        if trial and self.rng.random() < 0.5:
            idx, peer = peer, idx
        size = (
            self.rng.choice(sizes)
            if explore
            else max(sizes, key=lambda v: self.value(state[idx], v))
        )
        self.trace[reason] += 1
        self.trace[str(size)] += 1
        y, x = self.windows[idx]
        offset = (self.size - size) // 2
        return (y + offset, x + offset, size), (
            idx,
            peer,
            trial,
            self.context(state[idx]),
            size,
        )

    def observe(self, camera, i, decision, values, conflict, ms):
        state = self.state(camera)
        if not (
            len(values) == len(state)
            and all(0 <= v < math.inf for pair in values for v in pair)
            and 0 <= conflict <= 1
            and 0 <= ms < math.inf
        ):
            raise ValueError("Invalid fitting observation")
        errors = [e + 0.5 * s for e, s in values]
        prev = self.last.get(camera)
        if prev:
            step, (idx, peer, trial, ctx, size) = prev
            if peer is not None:
                diff = (state[idx]["error"] - errors[idx]) - (
                    state[peer]["error"] - errors[peer]
                )
                self.outcomes += 1
                self.diff += diff
                self.lag += i - step
                if trial:
                    self.samples[ctx, size] += 1
                    self.effect[ctx, size] += diff
        for k, row in enumerate(state):
            old = row["error"] or errors[k]
            row.update(
                error=errors[k],
                structure=values[k][1],
                gain=0.5 * (row["gain"] + old - errors[k]),
                debt=max(0.0, 0.8 * row["debt"] + errors[k] - old),
            )
        idx, _, _, _, size = decision
        state[idx].update(last=i, conflict=conflict)
        self.cost[size][0] += ms
        self.cost[size][1] += 1
        self.cost_ms += ms
        self.last[camera] = (i, decision)

    def flush(self):
        if not self.pending:
            return
        import torch

        data = torch.stack([item[3] for item in self.pending]).tolist()
        conflicts = torch.stack([item[4] for item in self.pending]).tolist()
        for (cam, i, d, _, _, start, end), values, c in zip(
            self.pending, data, conflicts, strict=True
        ):
            self.observe(cam, i, d, values, c, start.elapsed_time(end))
        self.pending.clear()

    def report(self):
        return {
            "actions": dict(self.trace),
            "paired": self.outcomes,
            "randomized": sum(self.samples.values()),
            "mean_intervisit_steps": self.lag / max(self.outcomes, 1),
            "paired_delta": self.diff / max(self.outcomes, 1),
            "feature_ms": self.cost_ms,
            "deferred": self.deferred,
            "by_size": {str(k): v for k, v in self.cost.items()},
            "randomized_effects": {
                str(k): [n, self.effect[k] / n] for k, n in self.samples.items()
            },
        }


def crop(data, i, side=None):
    # Change the camera BEFORE rendering. Keep a full frame on alternating updates.
    h, w = data["image"].shape[:2]
    hh, ww = (h + 1) // 2, (w + 1) // 2
    if side is None:
        side = (i // 2) % 4
    top, left = (h - hh) * (side // 2), (w - ww) * (side % 2)
    K = data["K"].clone()
    K[0, 2] -= left
    K[1, 2] -= top
    return dict(data, K=K, image=data["image"][top : top + hh, left : left + ww])


def backward(rgb, target, cfg, i, weights, stats, patch, timers=None):
    import torch
    from quality_4z_engine import detail_scale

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
    if patch is None:
        loss.backward()
        return loss.detach()
    y, x, size = patch
    p = (slice(None), slice(y, y + size), slice(x, x + size))
    src, ref = rgb.detach()[p], target[p]
    residual = src - ref
    if aa.compressed(cfg, i):
        src, ref = src.clamp(0, 1) * 0.5 + 0.5, ref * 0.5 + 0.5
    if timers:
        timers[0].record()
    feature = t.q.feature_gradient(src, ref, weights)
    delta, conflict = t.q.local_direction(feature, residual, True)
    if cfg["detail"]:
        delta = delta * detail_scale(rgb.detach()[p], target[p])
    stats.append(conflict)
    if timers:
        timers[1].record()
    grad = torch.autograd.grad(loss, rgb)[0].contiguous()
    grad[p].add_(delta, alpha=cfg["gain"] / rgb.numel())
    rgb.backward(grad)
    return loss.detach()


def expected(cfg):
    clocks = t.q.p.expected(cfg)
    clocks["shN"] = (
        t.q.p.expected(dict(cfg, end=START))["shN"] + (END - START) // cfg["sh_stride"]
    )
    return clocks


def optimize(r, cfg, i, steps, others):
    if cfg["sh_stride"] == 2:
        return t.optimize(r, cfg, i, steps)
    # Accumulate four gradients on exactly the same rows before one Adam write.
    import torch
    from quality_4m_triton import update

    t.optimize(others, cfg, i, steps)
    if (i + 1 - START) % 4:
        return
    with torch.no_grad():
        opt = r.optimizers["shN"]
        p = r.splats["shN"]
        state = opt.state[p]
        steps["shN"] += 1
        state["step"].add_(1)
        group = opt.param_groups[0]
        group["lr"] = 2 * r.base_lr["shN"] * t.q.p.rates(cfg, i)[1]
        update(p, p.grad.mul_(0.25), state, steps["shN"], group["lr"], group["eps"])
        opt.zero_grad(set_to_none=True)


def relocate(r, ema, i):
    """Redistribute 10 bp from faint mature rows to stable high-pressure rows."""
    import torch

    from gsplat.strategy.ops import split

    with torch.no_grad():
        p = r.splats["means"]
        var = r.optimizers["means"].state[p]["exp_avg_sq"].sum(-1)
        radius = r.splats["scales"].exp().amax(-1).clamp_min(1e-8)
        drift = (p - ema["means"]).norm(dim=-1) / radius
        alpha = r.splats["opacities"].flatten().sigmoid()
        mature = r.lineage.birth <= i - 1500
        eligible = (
            (mature & (alpha > 0.15) & (drift < 0.15) & (var > 0)).nonzero().flatten()
        )
        donors = (mature & (alpha < 0.02)).nonzero().flatten()
        count = min(len(eligible), len(donors), len(p) // 1000)
        if not count:
            return 0
        strength = var.sqrt() * radius
        mask = torch.zeros_like(mature)
        discard = torch.zeros_like(mature)
        mask[eligible[strength[eligible].topk(count).indices]] = True
        discard[
            donors[(alpha * radius.square())[donors].topk(count, largest=False).indices]
        ] = True
        r.lineage.step = i
        strategy = r.cfg.strategy
        split(
            r.splats,
            r.optimizers,
            r.strategy_state,
            mask,
            mode="long_axis",
            scene=r.lineage,
            discard=discard,
            split_distance=strategy.split_distance,
            opacity_reduction=strategy.opacity_reduction,
        )
        for k, v in r.splats.items():
            ema[k] = torch.cat([ema[k][~(mask | discard)], v[-2 * count :]])
        if (
            len(p) != len(r.splats["means"])
            or not (r.lineage.birth[-2 * count :] == i).all()
        ):
            raise ValueError("Changed row count or lineage")
        r.scene.validate()
        return count


def calls(cfg):
    return 0 if cfg["features"] == "off" else (END - START) // cfg["every"]


def tiled(cfg, i):
    return cfg["tiles"] and i % 2 == 1 and i < END - 1800


def train(r, parent, folder, shared, cfg, registration, cache):
    import torch

    t.o.e.restore(r, parent / "fork.pt", START)
    ema = torch.load(parent / "ema.pt", map_location=r.device, weights_only=True)
    r.cfg.near_plane = shared["identity"]["band"]
    r.cfg.strategy.absgrad = False
    steps = t.n.clocks(r)
    if steps != shared["clocks"] or len(r.splats["means"]) != shared["gaussians"]:
        raise ValueError("Invalid starting state")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    shapes = {tuple(d["image"].shape[:2]) for d in cache}
    if len(shapes) != 1:
        raise ValueError("Expected one fitting image shape per scene")
    ((h, w),) = shapes
    router = None
    if cfg["route"] != "original":
        router = Router(h, w, cfg["route"], r.cfg.seed)
        indices = t.q.sample_indices(h, w, r.device)
    weights = t.feature_weights(r.device) if calls(cfg) else None
    stats, probes, edits, profile = [], [], [], []
    others = SimpleNamespace(
        optimizers={k: v for k, v in r.optimizers.items() if k != "shN"},
        splats=r.splats,
        base_lr=r.base_lr,
    )

    def probe(i):
        with torch.no_grad():
            values = []
            for camera in range(0, len(cache), max(1, len(cache) // 4)):
                d = cache[camera]
                rgb = t.o.render(r, d)
                ref = d["image"][None].float().div_(255)
                values.append((rgb - ref).square().mean())
            err = torch.stack(values).mean().item()
            if not 0 <= err < math.inf:
                raise ValueError("Invalid recovery measurement")
            probes.append([i, err])
            return err

    if cfg["edit"]:
        probe(START)
        edits.append(relocate(r, ema, START))
        probe(START)
    torch.cuda.synchronize()
    prep = perf_counter() - tic
    peak = torch.cuda.max_memory_allocated()

    def event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    phase = 0

    def step(i):
        nonlocal phase
        if router and i % 10 == 0:
            router.flush()
        if cfg["route"] == "budget" and (i - START) % 4 == 0:
            phase = router.reserve(r.order[i], r.order[i + 2])
        if cfg["edit"] and i - START in (100, 500, 1000, 1100, 1500, 2000, 4000):
            err = probe(i)
            if i == START + 1000:
                # Only the recovery arm gates its second split on the pre-edit error.
                allow = not cfg.get("gate_edit") or err <= probes[0][1]
                edits.append(relocate(r, ema, i) if allow else 0)
                probe(i)
        sampled = i % 100 < 4
        if sampled:
            begin = event()
        camera = r.order[i]
        data = cache[camera]
        r.check_camera(i, data["image_id"])
        if tiled(cfg, i):
            data = crop(data, i, router.quadrant(camera, h, w) if router else None)
        rgb = t.o.render(r, data)
        target = data["image"][None].float().div_(255)
        if sampled:
            rendered = event()
        patch = timers = None
        if weights is not None and (i - START) % cfg["every"] == phase:
            if router:
                patch, decision = router.choose(camera, i)
                values = scores(rgb, target, indices)
                timers = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
            else:
                patch = (*t.q.position("original", i, h, w), t.q.size_for(h, w))
        loss = backward(rgb, target, cfg, i, weights, stats, patch, timers)
        if patch and router:
            router.pending.append((camera, i, decision, values, stats[-1], *timers))
        if sampled:
            back = event()
        optimize(r, cfg, i, steps, others)
        if (i + 1 - START) % t.o.l.INTERVAL == 0:
            with torch.no_grad():
                for k, p in r.splats.items():
                    ema[k].lerp_(p, 1 - 2 ** (-t.o.l.INTERVAL / cfg["half_life"]))
        if sampled:
            profile.append((begin, rendered, back, event()))
        return loss

    timing = t.n.run_blocks(r, START, END, shared["seconds"] + prep, step)
    tic = perf_counter()
    if router:
        router.flush()
    profile_ms = {
        key: mean(p[j].elapsed_time(p[j + 1]) for p in profile)
        for j, key in enumerate(("render_target", "loss_backward", "optimizer_ema"))
    }
    conflict = torch.stack(stats).mean().item() if stats else None
    torch.cuda.synchronize()
    finish = perf_counter() - tic
    timing["seconds"] += finish
    timing["peak_bytes"] = max(
        timing["peak_bytes"],
        peak,
        shared["peak_bytes"],
        torch.cuda.max_memory_allocated(),
    )
    if (
        steps != expected(cfg)
        or steps != t.n.clocks(r)
        or len(stats) != calls(cfg)
        or any(p.grad is not None for p in r.splats.values())
        or len(r.splats["means"]) != shared["gaussians"]
    ):
        raise ValueError("Wrong optimizer clocks, population or feature count")
    r.scene.validate()
    path = folder / "final.pt"
    torch.save(
        t.a.s.d.offload(
            {"splats": ema, "step": END - 1, "near_plane": r.cfg.near_plane}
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
            start=START,
            updates=END,
            prefix_seconds=shared["seconds"],
            prep=prep,
            finish=finish,
            feature_calls=len(stats),
            conflict_fraction=conflict,
            clocks=steps,
            gaussians=shared["gaussians"],
            parent=shared["checkpoint"],
            ema_parent=shared["ema"],
            checkpoint=sha256(path),
            profile_ms=profile_ms,
            router=router.report() if router else None,
            probes=probes,
            edits=edits,
            crop_updates=sum(tiled(cfg, i) for i in range(START, END)),
            **timing,
        ),
    )


def validate(folder, parent, cfg, registration):
    from run_quality_4n import check_blocks

    rec = t.m.receipt(folder)
    fields = {
        "arm": folder.name,
        "config": cfg,
        "identity": parent["identity"],
        "registration": registration,
        "start": START,
        "updates": END,
        "prefix_seconds": parent["seconds"],
        "feature_calls": calls(cfg),
        "clocks": expected(cfg),
        "gaussians": parent["gaussians"],
        "parent": parent["checkpoint"],
        "ema_parent": parent["ema"],
        "checkpoint": sha256(folder / "final.pt"),
        "crop_updates": sum(tiled(cfg, i) for i in range(START, END)),
    }
    router = rec["router"]
    if (
        parent["updates"] != START
        or any(rec[k] != v for k, v in fields.items())
        or (router is None) != (cfg["route"] == "original")
        or (
            router
            and sum(
                router["actions"].get(k, 0)
                for k in ("exploit", "refresh", "explore", "random")
            )
            != calls(cfg)
        )
        or (
            not 0 <= rec["conflict_fraction"] <= 1
            if calls(cfg)
            else rec["conflict_fraction"] is not None
        )
        or not all(0 <= rec[k] < math.inf for k in ("prep", "finish"))
        or not all(0 <= v < math.inf for v in rec["profile_ms"].values())
        or len(rec["edits"]) != (2 if cfg["edit"] else 0)
        or rec["seconds"] != rec["blocks"][-1]["cumulative"] + rec["finish"]
    ):
        raise ValueError(f"Invalid continuation at {folder}")
    check_blocks(rec, START, parent["seconds"] + rec["prep"])
    return rec
