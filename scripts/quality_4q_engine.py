"""Stage 4Q. Matched Hybrid tails, with fitting-only spatial allocation in Q6."""

import math
from time import perf_counter

import quality_4p_engine as p
from quality_4p_engine import (
    END,
    FEATURE_START,
    PATCH,
    START,
    a,
    feature_gradient,
    feature_weights,
    local_direction,
    m,
    n,
    o,
    optimize,
    sha256,
)


def design(hybrid):
    if hybrid != {
        "control": "combined",
        "ssim": 0.32,
        "mse": 1.5,
        "shape": 1.6,
        "polish": True,
        "half_life": 64,
        "features": "guard",
        "period": 1,
        "end": END,
    }:
        raise ValueError("Expected the original 4P Hybrid design")
    arms = {}

    def branch(name, control, **changes):
        arms[name] = dict(arms.get(control, hybrid), control=control, **changes)

    branch("q0", "4p_hybrid", crop="original")
    branch("q1", "q0", period=2)
    branch("q2", "q1", mse=0.75)
    branch("q3", "q1", ssim=0.35)
    branch("q4", "q3", mse=0.75)
    branch("q5", "q3", crop="center")
    branch("q6", "q3", crop="progress")
    return arms


def size_for(h, w):
    size = min(PATCH, h // 8 * 8, w // 8 * 8)
    if not size:
        raise ValueError("Image too small for a feature block")
    return size


def position(mode, i, h, w):
    """Q0-Q4 exactly repeat the 4P sequence. Q5 samples centers over the image."""
    size = size_for(h, w)
    idx = (i - FEATURE_START) // 2 + 1

    def axis(n, stride):
        u = idx * stride % 1
        if mode == "original":
            return int(u * (n - size + 1))
        if mode == "center":
            return min(n - size, max(0, int(u * n) - size // 2))
        raise ValueError(mode)

    return axis(h, 0.7548776662466927), axis(w, 0.5698402909980532)


def grid(h, w):
    """Overlapping edge-aligned patches covering all fitting pixels."""
    size = size_for(h, w)

    def starts(n):
        count = math.ceil(n / size)
        return [round(k * (n - size) / max(1, count - 1)) for k in range(count)]

    return [(y, x) for y in starts(h) for x in starts(w)]


class History:
    """One camera. Decisions use only measurements from earlier batches."""

    def __init__(self, count):
        self.calls = 0
        self.last = [0] * count
        self.error = None
        self.gain = [0.0] * count

    def observe(self, values):
        if len(values) != len(self.last) or not all(0 <= x <= 2 for x in values):
            raise ValueError("Bad fitting SSIM proxy")
        if self.error is not None:
            self.gain = [
                0.5 * (g + old - new)
                for g, old, new in zip(self.gain, self.error, values, strict=True)
            ]
        self.error = values

    def choose(self, camera):
        # Rotate ties between cameras. Oldest-first refresh prevents starvation.
        n = len(self.last)
        order = [(camera + i) % n for i in range(n)]
        if self.error is None or self.calls % 3 == 0:
            idx = min(order, key=self.last.__getitem__)
            reason = "refresh"
        else:

            def utility(k):
                err = self.error[k]
                gain = max(0.0, self.gain[k])
                # An error floor preserves support for difficult, stalled patches.
                return (0.1 * err + math.sqrt(err * gain)) / (
                    2 if self.last[k] == self.calls else 1
                )

            idx = max(order, key=utility)
            reason = "progress"
        self.calls += 1
        self.last[idx] = self.calls
        return idx, reason


def sample_indices(h, w, device):
    """Sample a fixed lattice of local windows in each possible feature patch."""
    import torch

    size = size_for(h, w)
    centers = torch.arange(0, size, 16, device=device)
    # 4 x 4 samples of each 16 x 16 window (8 x 8 in the tiny CPU fixture).
    offset = torch.arange(4, device=device) * min(size, 16) // 4
    local = (centers[:, None] + offset).clamp_max(size - 1)
    rows = torch.tensor(grid(h, w), device=device)
    pixels = local[:, None, :, None] * w + local[None, :, None, :]
    return (rows[:, 0] * w + rows[:, 1])[:, None, None] + pixels.reshape(1, -1, 16)


def structural_errors(rgb, target, indices):
    """Detached, sampled SSIM proxy on mean RGB with uniform population moments."""
    import torch

    with torch.no_grad():

        def sample(t):
            return t.reshape(-1, 3).index_select(0, indices.flatten()).mean(-1).view_as(indices)

        x, y = sample(rgb), sample(target)
        a, b = x.mean(-1), y.mean(-1)
        dx, dy = x - a[..., None], y - b[..., None]
        luminance = (2 * a * b + 0.01**2) / (a.square() + b.square() + 0.01**2)
        structure = (2 * (dx * dy).mean(-1) + 0.03**2) / (
            (dx.square() + dy.square()).mean(-1) + 0.03**2
        )
        return (1 - (luminance * structure).mean(-1)).clamp(0, 2)


class Scheduler:
    def __init__(self, h, w, device):
        self.windows = grid(h, w)
        self.indices = sample_indices(h, w, device)
        self.history = {}
        self.pending = []
        self.trace = []

    def select(self, i, camera, rgb, target):
        if camera not in self.history:
            self.history[camera] = History(len(self.windows))
        idx, reason = self.history[camera].choose(camera)
        self.pending.append((i, camera, idx, reason, structural_errors(rgb, target, self.indices)))
        return self.windows[idx]

    def flush(self):
        # run_blocks already synchronizes every 10 steps. Transfer only the tiny summaries.
        if self.pending:
            import torch

            values = torch.stack([x[-1] for x in self.pending]).tolist()
            for (i, camera, idx, reason, _), v in zip(self.pending, values, strict=True):
                self.history[camera].observe(v)
                self.trace.append([i, camera, idx, reason, v])
            self.pending.clear()


def backward(rgb, target, cfg, i, weights, stats, scheduler, camera):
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
        # Only Q6 consults the fitting history when choosing the feature patch.
        h, w = target.shape[1:3]
        size = size_for(h, w)
        if scheduler is None:
            top, left = position(cfg["crop"], i, h, w)
        else:
            top, left = scheduler.select(i, camera, rgb, target)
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
    weights = feature_weights(r.device)
    shapes = {tuple(x["image"].shape[:2]) for x in cache}
    if len(shapes) != 1:
        raise ValueError("4Q requires common fitting dimensions per scene")
    ((h, w),) = shapes
    scheduler = Scheduler(h, w, r.device) if cfg["crop"] == "progress" else None
    torch.cuda.synchronize()
    prep = perf_counter() - tic
    peak = torch.cuda.max_memory_allocated()

    def average(elapsed):
        with torch.no_grad():
            for k, p in r.splats.items():
                ema[k].lerp_(p, 1 - 2 ** (-elapsed / cfg["half_life"]))

    def step(i):
        if scheduler is not None and i % 10 == 0:
            scheduler.flush()
        data = cache[r.order[i]]
        r.check_camera(i, data["image_id"])
        rgb = o.render(r, data)
        target = data["image"][None].float().div_(255)
        loss = backward(rgb, target, cfg, i, weights, stats, scheduler, data["image_id"])
        optimize(r, cfg, i, steps)
        if (i + 1 - START) % o.l.INTERVAL == 0:
            average(o.l.INTERVAL)
        return loss

    timing = n.run_blocks(r, START, end, shared["seconds"] + prep, step)
    torch.cuda.synchronize()
    tic = perf_counter()
    if scheduler is not None:
        scheduler.flush()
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
        or steps != p.expected(cfg)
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
            dimensions=[h, w],
            trace=[] if scheduler is None else scheduler.trace,
            conflict_fraction=conflict,
            parent=shared["checkpoint"],
            ema_parent=shared["ema"],
            checkpoint=sha256(folder / "final.pt"),
            clocks=steps,
            gaussians=shared["gaussians"],
            **timing,
        ),
    )
