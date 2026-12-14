"""Stage 4M-A. One edit, two treatments and two fixed development endpoints."""

import math
from time import perf_counter

import quality_4l_engine as l
from quality_4l_engine import FORK, GROW_STOP, a, e
from run_a05_mip360 import read_json, sha256, write_json

START = FORK + 1
ENDS = (e.END, 30000)
ARMS = ("off", "reset")
HORIZONS = (0, 25, 50, 100, 200, 400, 800, 1500, 2999)


def seal(folder, rec):
    path = folder / "trained.json"
    write_json(path, rec)
    (folder / "trained.sha256").write_text(sha256(path))


def receipt(folder):
    path = folder / "trained.json"
    if (folder / "trained.sha256").read_text() != sha256(path):
        raise ValueError(f"Changed training record at {folder}")
    return read_json(path)


def probe(r, step, phase, clock):
    # Reuse the Stage 2 two-camera x 16-tile RGB and residual-gradient measurements.
    r.probe_rows = []
    r.clock_excluded = 0.0
    r.clock_origin = perf_counter() - clock
    r.probe(step, phase)
    return r.probe_rows


def branch_point(r, root, source, parent, registration):
    import torch

    folder = root / "shared"
    path = folder / "fork.pt"
    folder.mkdir(parents=True, exist_ok=True)
    e.restore(r, source / "fork.pt", FORK)
    r.cfg.near_plane = parent["identity"]["band"]
    policy = e.Schedule("dense_growth", len(r.trainset))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    ema = {k: p.detach().clone() for k, p in r.splats.items()}
    loss = e.suffix(r, policy, FORK, ema)
    torch.cuda.synchronize()
    sec = parent["seconds"] + perf_counter() - start
    if (
        not math.isfinite(loss.item())
        or r.reset_steps != [3000, 6000]
        or dict(policy.counts) != {"full": 1}
        or r.strategy_state["growth_history"][-1]["step"] != FORK
    ):
        raise ValueError("Expected one full-view edit before the intervention")
    peak = max(parent["peak_bytes"], torch.cuda.max_memory_allocated())
    e.save_fork(r, path, START)
    seal(
        folder,
        {
            "identity": parent["identity"],
            "parent": parent["checkpoint"],
            "registration": registration,
            "seconds": sec,
            "updates": START,
            "checkpoint": sha256(path),
            "peak_bytes": peak,
            "growth": r.strategy_state["growth_history"],
            "next_id": r.lineage.next_id,
            "probes": probe(r, FORK, "before_reset", sec),
        },
    )


def intervene(r, arm):
    from gsplat.strategy.ops import reset_opa

    if arm not in ARMS or r.reset_steps != [3000, 6000]:
        raise ValueError("Unexpected treatment or previous resets")
    if arm == "reset":
        reset_opa(r.splats, r.optimizers, r.strategy_state, value=2 * r.cfg.strategy.prune_opa)
        r.reset_steps.append(FORK)
    # The common edit restarts EMA. Both branches start EMA from their own
    # post-intervention tensors, with the same eight-update clock as 4L.
    return {k: p.detach().clone() for k, p in r.splats.items()}


def train(r, root, arm, parent, shared, previous):
    import torch

    start = previous["updates"]
    first = start == START
    if first:
        e.restore(r, root / "shared/fork.pt", START)
    else:
        ema = l.restore(r, root / arm / str(start), previous)
    r.cfg.near_plane = parent["identity"]["band"]
    policy = e.Schedule("dense_growth", len(r.trainset))
    probes = []
    survival = None if first else previous["survival"]
    for n in ENDS:
        if start >= n:
            continue
        folder = root / arm / str(n)
        folder.mkdir(parents=True, exist_ok=True)
        blocks = []
        telemetry = []
        clock = previous["seconds"]
        left = start
        with l.monitor(parent["identity"]["device"], telemetry):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tick = perf_counter()
            if start == START:
                ema = intervene(r, arm)
                torch.cuda.synchronize()
                clock += perf_counter() - tick
                probes.extend(probe(r, FORK, "after_reset", clock))
                tick = perf_counter()
            anchor = previous["seconds"]
            for i in range(start, n):
                if i < GROW_STOP:
                    loss = e.suffix(r, policy, i, ema)
                else:
                    loss = l.dense_step(r, i, ema)
                u = i + 1
                sample = i - FORK in HORIZONS
                if u % 10 and u != n and not sample:
                    continue
                torch.cuda.synchronize()
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(i)
                if sample or u % 1000 == 0 or u == n:
                    clock += perf_counter() - tick
                    if sample:
                        probes.extend(probe(r, i, "followup", clock))
                    if u % 1000 == 0 or u == n:
                        blocks.append(
                            {
                                "start": left,
                                "end": u,
                                "seconds": clock - anchor,
                                "cumulative": clock,
                                "gaussians": len(r.splats["means"]),
                            }
                        )
                        print(
                            arm,
                            u,
                            round(clock, 3),
                            "seconds",
                            blocks[-1]["gaussians"],
                            "Gaussians",
                            flush=True,
                        )
                        left, anchor = u, clock
                    tick = perf_counter()
            snapshot = l.endpoint_ema(r.splats, ema, n)
            torch.cuda.synchronize()
            clock += perf_counter() - tick
            peak = max(previous["peak_bytes"], torch.cuda.max_memory_allocated())
        if start == START:
            if dict(policy.counts) != {"full": GROW_STOP - START}:
                raise ValueError("Unexpected growth visits")
            born = r.lineage.next_id - shared["next_id"]
            alive = int((r.lineage.ids >= shared["next_id"]).sum().item())
            if alive != int((r.lineage.birth > FORK).sum().item()):
                raise ValueError("Lineage mismatch")
            survival = {"created": born, "surviving": alive, "retained": len(r.lineage.ids) - alive}
        r.scene.validate()
        model = {
            "splats": snapshot,
            "raw": r.splats.state_dict(),
            "ids": r.lineage.ids,
            "birth": r.lineage.birth,
            "step": n - 1,
            "near_plane": r.cfg.near_plane,
        }
        if snapshot is not ema:
            model["live_ema"] = ema
        torch.save(a.s.d.offload(model), folder / "final.pt")
        del model, snapshot
        resume = None
        if n != ENDS[-1]:
            e.save_fork(r, folder / "resume.pt", n)
            resume = sha256(folder / "resume.pt")
        rec = {
            "arm": arm,
            "updates": n,
            "start": start,
            "identity": parent["identity"],
            "registration": shared["registration"],
            "parent": shared["checkpoint"],
            "previous": previous["checkpoint"],
            "checkpoint": sha256(folder / "final.pt"),
            "resume": resume,
            "seconds": clock,
            "prefix_seconds": parent["seconds"],
            "peak_bytes": peak,
            "blocks": blocks,
            "resets": list(r.reset_steps),
            "full_updates": n - FORK,
            "shN_steps": n - FORK,
            "ema_partial": (n - FORK) % l.INTERVAL,
            "gaussians": len(r.splats["means"]),
            "growth": r.strategy_state["growth_history"],
            "probes": probes,
            "survival": survival,
            "telemetry": telemetry,
        }
        seal(folder, rec)
        previous, start, probes = rec, n, []


def recovery(before, rows):
    """First observed return to both pre-intervention errors, censored at last probe."""
    from statistics import mean

    keys = ("rgb_mse", "gradient_mse")

    def index(group):
        result = {(x["camera"], x["patch"]): x for x in group}
        if (
            len(result) != 32
            or len(group) != 32
            or any(not 0 <= row[k] < math.inf for row in group for k in keys)
        ):
            raise ValueError("Invalid fitting probes")
        return result

    base = index(before)
    output = []
    hits = {key: None for key in base}
    for lag in HORIZONS:
        current = index([x for x in rows if x["step_index"] == FORK + lag])
        if current.keys() != base.keys():
            raise ValueError("Unpaired recovery cameras")
        for i, x in current.items():
            if hits[i] is None and all(x[k] <= base[i][k] for k in keys):
                hits[i] = lag
        output.append(
            dict(
                lag=lag,
                returned=sum(v is not None for v in hits.values()),
                currently_recovered=sum(
                    all(x[k] <= base[i][k] for k in keys) for i, x in current.items()
                ),
                **{k: mean(x[k] - base[i][k] for i, x in current.items()) for k in keys},
            )
        )
    if len(rows) != len(base) * len(HORIZONS):
        raise ValueError("Unexpected probes")
    return output
