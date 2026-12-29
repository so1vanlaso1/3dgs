"""Two independently tapered endpoints from one untapered D_dual_rms trajectory."""

import math
from time import perf_counter

import quality_4aa_engine as aa
from quality_4aa_engine import t
from run_a05_mip360 import sha256

FORK = 19000
ENDS = {"short": 21000, "long": 23000}
PRIMARY = "short"


def design(profile):
    if (profile["domain"], profile["rms"], profile["every"], profile["period"]) != (
        "dual",
        0.2,
        2,
        2,
    ):
        raise ValueError("Expected D_dual_rms")
    if FORK > min(ENDS.values()) - 1800 or any(
        (n - aa.PIVOT) % t.o.l.INTERVAL or n % 1000 for n in [FORK, *ENDS.values()]
    ):
        raise ValueError(
            "Fork must precede taper and use complete Adam, EMA and timing blocks"
        )
    # End controls LR. stop controls how much of that schedule runs in this process.
    return {
        arm: dict(profile, end=end, stop=FORK if arm == "shared" else end)
        for arm, end in {"shared": min(ENDS.values()), **ENDS}.items()
    }


def train(r, parent, folder, shared, cfg, registration, cache):
    import torch

    start, stop = shared["updates"], cfg["stop"]
    fork = folder.name == "shared"
    if (start, stop) != ((aa.PIVOT, FORK) if fork else (FORK, ENDS[folder.name])):
        raise ValueError("Wrong branch")
    t.o.e.restore(r, parent / "fork.pt", start)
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
    torch.cuda.synchronize()
    prep = perf_counter() - tic
    peak = torch.cuda.max_memory_allocated()

    def step(i):
        data = cache[r.order[i]]
        r.check_camera(i, data["image_id"])
        rgb = t.o.render(r, data)
        target = data["image"][None].float().div_(255)
        loss = aa.backward(rgb, target, cfg, i, weights, stats)
        t.optimize(r, cfg, i, steps)
        if (i + 1 - aa.START) % t.o.l.INTERVAL == 0:
            with torch.no_grad():
                for k, p in r.splats.items():
                    ema[k].lerp_(p, 1 - 2 ** (-t.o.l.INTERVAL / cfg["half_life"]))
        return loss

    timing = t.n.run_blocks(r, start, stop, shared["seconds"] + prep, step)
    torch.cuda.synchronize()
    tic = perf_counter()
    conflict = torch.stack(stats).mean().item()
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
        steps != t.q.p.expected(dict(cfg, end=stop))
        or t.n.clocks(r) != steps
        or len(stats) != (stop - start) // cfg["every"]
        or not 0 <= conflict <= 1
        or any(p.grad is not None for p in r.splats.values())
        or len(r.splats["means"]) != shared["gaussians"]
    ):
        raise ValueError("Invalid updates, feature gradients or population")
    r.scene.validate()
    extra = {}
    if fork:
        path = folder / "fork.pt"
        t.o.e.save_fork(r, path, stop)
        torch.save(t.a.s.d.offload(ema), folder / "ema.pt")
        extra["ema"] = sha256(folder / "ema.pt")
    else:
        path = folder / "final.pt"
        model = {"splats": ema, "step": stop - 1, "near_plane": r.cfg.near_plane}
        torch.save(t.a.s.d.offload(model), path)
    t.m.seal(
        folder,
        dict(
            arm=folder.name,
            config=cfg,
            identity=shared["identity"],
            registration=registration,
            start=start,
            updates=stop,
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


def validate(root, shared, cfg, registration):
    rec = t.m.receipt(root)
    fork = root.name == "shared"
    start, stop = (aa.PIVOT, FORK) if fork else (FORK, ENDS[root.name])
    if (
        rec["arm"] != root.name
        or shared["updates"] != start
        or rec["start"] != start
        or rec["updates"] != stop
        or rec["config"] != cfg
        or cfg["stop"] != stop
        or rec["identity"] != shared["identity"]
        or rec["parent"] != shared["checkpoint"]
        or rec["ema_parent"] != shared["ema"]
        or rec["registration"] != registration
        or rec["prefix_seconds"] != shared["seconds"]
        or rec["gaussians"] != shared["gaussians"]
        or rec["clocks"] != t.q.p.expected(dict(cfg, end=stop))
        or rec["feature_calls"] != (stop - start) // cfg["every"]
        or not 0 <= rec["conflict_fraction"] <= 1
        or not all(0 <= rec[key] < math.inf for key in ("prep", "finish"))
        or rec["seconds"] != rec["blocks"][-1]["cumulative"] + rec["finish"]
        or rec["checkpoint"] != sha256(root / ("fork.pt" if fork else "final.pt"))
        or (fork and rec["ema"] != sha256(root / "ema.pt"))
    ):
        raise ValueError(f"Invalid training receipt at {root}")
    from run_quality_4y import prior

    prior.prior.check_blocks(rec, start, shared["seconds"] + rec["prep"])
    return rec
