"""A07 4G paired Bonsai pilot. Only --run executes optimizer steps."""

import argparse
import math
import random
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import a07_stage4 as s
import probe_a07_stage4g as probe
from a07_stage4 import REPO, read_json, sha256, write_csv, write_json

FORK = 9000
N = s.d.CAMERAS
FIRST = FORK + (-FORK) % N
POLISH = FIRST + 42 * N
END = POLISH + 3 * N
ARMS = ("uniform", "recovery")
PROBE = REPO / "results/a07_stage4g_probe"
INTERVAL = 60


def blocks():
    for i in range(46):
        a = FORK if not i else FIRST + (i - 1) * N
        yield a, FIRST + i * N, ARMS if (i + i // 6) % 2 == 0 else ARMS[::-1]


def rates(step):
    if not FORK <= step < END:
        raise ValueError(step)
    fraction = (step - FORK) / (END - FORK - 1)
    return 0.01 ** (FORK / s.END + (1 - FORK / s.END) * fraction), 0.6 + 0.4 * math.cos(
        math.pi * fraction
    )


def priority(current, old):
    """Score the worst four newly exposed regions and reward persistent damage."""
    if len(current) != 96 or any(not math.isfinite(v) or v < 0 for v in current):
        raise ValueError("Expected 8x12 nonnegative regional damage")
    values = [v + min(v, u) for v, u in zip(current, old or [0.0] * 96, strict=True)]
    return sum(sorted(values)[-4:])


class Policy:
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.visits = Counter()
        self.history = {}
        self.scores = {}
        self.selected = set()
        self.rows = []

    def choose(self, step, index):
        phase, measure = -1, False
        if FIRST <= step < POLISH:
            epoch, offset = divmod(step - FIRST, N)
            slot = epoch % 6
            measure = not slot and self.arm == "recovery"
            if slot in (2, 4) and offset == 0:
                cams = list(range(N))
                random.Random(42 + epoch).shuffle(cams)
                if self.arm == "recovery":
                    if len(self.scores) != N:
                        raise ValueError("Missing anchor evidence")
                    cams.sort(key=self.scores.__getitem__, reverse=True)
                self.selected = set(cams[: N // 2])
            if slot and not (slot in (2, 4) and index in self.selected):
                phase = (0, 3, 1, 2)[(index + self.visits[index]) % 4]
                self.visits[index] += 1
        self.rows.append({"step": step, "camera": index, "phase": phase})
        return phase, measure

    def observe(self, index, current):
        self.scores[index] = priority(current, self.history.get(index))
        self.history[index] = current
        self.rows[-1]["damage"] = current


def replay(arm, rows, order):
    p = Policy(arm)
    if len(rows) != END - FORK:
        raise ValueError("Missing visits")
    for step, row in enumerate(rows, FORK):
        index = order[step]
        _, measure = p.choose(step, index)
        if measure:
            p.observe(index, row["damage"])
        if p.rows[-1] != row:
            raise ValueError(f"Changed visit {step}")
    if sum(x["phase"] != -1 for x in rows) != 6251:
        raise ValueError("Unmatched pixel budgets")


def damage(r, data, clipped, near):
    """Only fitting images. Attribute the error increase to the near-layer intervention."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        truth = data["image"][None].to(r.device).float() / 255
        full, _, _ = r.stage.render(
            r.scene.id,
            camtoworlds=data["camtoworld"][None].to(r.device),
            Ks=data["K"][None].to(r.device),
            width=truth.shape[2],
            height=truth.shape[1],
            sh_degree=3,
            near_plane=near,
            far_plane=r.cfg.far_plane,
        )
        delta = (clipped.clamp(0, 1) - truth).square() - (full.clamp(0, 1) - truth).square()
        return (
            F.adaptive_avg_pool2d(delta.mean(-1, keepdim=True).movedim(-1, 1), (8, 12))
            .clamp_min(0)
            .flatten()
            .tolist()
        )


def visit(r, p, step, near, ema, dry=False):
    idx = r.order[step]
    data = r.trainset[idx]
    r.check_camera(step, int(data["image_id"]))
    phase, measure = p.choose(step, idx)
    loss, rgb, _ = s.g.compute(r, data, step, phase, fast=True)
    if measure:
        p.observe(idx, damage(r, data, rgb, near))
    pos, other = rates(step)
    for k, opt in r.optimizers.items():
        if not dry:
            opt.param_groups[0]["lr"] = r.base_lr[k] * (pos if k == "means" else other)
            opt.step()
        opt.zero_grad(set_to_none=True)
    elapsed = (step + 1 - FORK) % s.d.EMA_INTERVAL
    if not dry and (not elapsed or step + 1 == END):
        s.d.average(r.splats, ema, elapsed or s.d.EMA_INTERVAL)
    return loss


def register():
    plan = s.registration()
    if plan != read_json(probe.SOURCE / "protocol.json"):
        raise ValueError("Stage 4 registration changed")
    if sha256(Path(probe.__file__)) != read_json(PROBE / "protocol.json")["probe"]:
        raise ValueError("Depth probe changed")
    source = read_json(PROBE / "a0/source.json")
    if source["checkpoint"] != sha256(s.A0 / "ckpts/final_post_update.pt") or source[
        "probe"
    ] != sha256(Path(probe.__file__)):
        raise ValueError("A0 source changed")
    return {
        "stage4": plan,
        "runner": sha256(Path(__file__)),
        "probe": source,
        "control": sha256(PROBE / "a0/quality.csv"),
        "archive": sha256(s.A0 / "completed.json"),
        "fork": FORK,
        "end": END,
        "arms": list(ARMS),
        "primary": "EMA with common fitting-derived clip",
        "interval": INTERVAL,
    }


def controls():
    base = read_json(s.A0 / "completed.json")
    a0 = base["evaluations"][-1]
    filtered = read_json(PROBE / "a0/clip/stats/metrics_30000.json")
    s.check_views(PROBE / "a0/clip", filtered, probe.reference())
    row = next(x for x in s.stage.csv_rows(PROBE / "a0/quality.csv") if x["mode"] == "clip")
    if any(filtered[k] != float(row[k]) for k in s.METRICS):
        raise ValueError("A0 depth control changed")
    return a0, filtered, float(row["band"])


def suffix(r, root, p, start, stop, elapsed, near, ema, target, records, ref):
    import torch

    torch.cuda.synchronize()
    tic = perf_counter()
    for step in range(start, stop):
        loss = visit(r, p, step, near, ema)
        u = step + 1
        if u % 10 and u != stop:
            continue
        torch.cuda.synchronize()
        if not math.isfinite(loss.item()):
            raise FloatingPointError(u)
        now = perf_counter()
        elapsed += now - tic
        tic = now
        if elapsed >= target or u == END:
            raw = {k: t.detach().clone() for k, t in r.splats.items()}
            try:
                r.splats.load_state_dict(ema)
                for label in ([str(target)] if elapsed >= target else []) + (
                    ["end"] if u == END else []
                ):
                    r.output = root / p.arm / label
                    for name in ("stats", "renders"):
                        (r.output / name).mkdir(parents=True, exist_ok=True)
                    with s.park_moments([r]):
                        r.eval(
                            u - 1, save_images=label == "end", train_seconds=r.prefix_time + elapsed
                        )
                    row = r.evaluations[-1]
                    s.check_views(r.output, row, ref)
                    records[label] = row
                    if label == "end":
                        r.scene.validate()
                        torch.save(
                            {
                                "step": step,
                                "splats": ema,
                                "ids": r.lineage.ids,
                                "birth": r.lineage.birth,
                                "near_plane": r.cfg.near_plane,
                            },
                            r.output / "final.pt",
                        )
                        with s.park_moments([r]), probe.intervention(r, "clip", near, None):
                            row = probe.evaluate(
                                r,
                                root / p.arm,
                                u,
                                r.prefix_time + elapsed,
                                "native",
                                near,
                                None,
                                ref,
                            )
                        records["original_plane"] = row
                    else:
                        target += INTERVAL
            finally:
                r.splats.load_state_dict(raw)
                del raw
            torch.cuda.synchronize()
            tic = perf_counter()
    return elapsed, target


def worker(root, plan, dry):
    import torch

    r = s.make_runner(root / "prefix", plan["stage4"], "fast")
    try:
        if (
            len(r.trainset) != N
            or r.init_hash
            != read_json(probe.SOURCE / "paired/completed.json")["arms"]["fast"]["initial"]
        ):
            raise ValueError("Different initialization")
        r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
        near = r.cfg.near_plane
        _, _, expected = controls()
        ref = probe.reference()
        tic = perf_counter()
        band = probe.fitting_band(r)
        setup = perf_counter() - tic
        if band != expected:
            raise ValueError("Different training tracks")
        s.g.compute(r, r.trainset[r.order[0]], 0)
        r.splats.zero_grad(set_to_none=True)
        if dry:
            for step in (0, 3310, FORK - 1):
                if not torch.isfinite(s.visit(r, step, dry=True)):
                    raise ValueError("Prefix dry loss")
            with probe.intervention(r, "clip", band, None):
                for arm in ARMS:
                    p = Policy(arm)
                    for i in (FORK, FIRST, FIRST + N, END - 1):
                        if not torch.isfinite(visit(r, p, i, near, None, dry=True)):
                            raise ValueError("Suffix dry loss")
                    if arm == "recovery" and len(p.history) != 1:
                        raise ValueError("Missing intervention")
            if s.fingerprint(r.splats) != r.init_hash or any(
                o.state for o in r.optimizers.values()
            ):
                raise ValueError("Dry run mutated parameters")
            print("Frozen preflight passed", band)
            return
        r.elapsed = setup
        r.target = math.inf
        for start in range(0, FORK, 500):
            s.run_block(r, start, start + 500, [r])
            print("Prefix", start + 500, round(r.elapsed, 2), flush=True)
        if r.reset_steps != [3000, 6000]:
            raise ValueError("Wrong resets")
        r.prefix_time = r.elapsed
        r.cfg.near_plane = band
        r.cfg.max_steps = END
        r.cfg.strategy.absgrad = False
        write_json(root / "prefix/growth.json", r.strategy_state["growth_history"])
        before = s.fingerprint(r.splats)
        clocks = dict.fromkeys(ARMS, 0.0)
        targets = dict.fromkeys(ARMS, INTERVAL)
        records = {a: {} for a in ARMS}
        policies = {a: Policy(a) for a in ARMS}
        # Independent CPU snapshots, one active GPU model, no edits after the fork.
        states = {
            a: (s.d.offload(s.c.capture(r, r.scheduler)), s.d.offload(r.splats.state_dict()))
            for a in ARMS
        }
        ledger = []
        for start, stop, order in blocks():
            for arm in order:
                state, shadow = states.pop(arm)
                s.c.restore(r, r.scheduler, state)
                ema = {k: t.to(r.device) for k, t in shadow.items()}
                del state, shadow
                if start == FORK and s.fingerprint(r.splats) != before:
                    raise ValueError("Fork mismatch")
                for k, opt in r.optimizers.items():
                    if opt.state[r.splats[k]]["step"].item() != start:
                        raise ValueError(f"Wrong {k} optimizer step")
                t = clocks[arm]
                clocks[arm], targets[arm] = suffix(
                    r,
                    root,
                    policies[arm],
                    start,
                    stop,
                    t,
                    near,
                    ema,
                    targets[arm],
                    records[arm],
                    ref,
                )
                ledger.append(
                    {"arm": arm, "start": start, "stop": stop, "seconds": clocks[arm] - t}
                )
                if stop != END:
                    states[arm] = (s.d.offload(s.c.capture(r, r.scheduler)), s.d.offload(ema))
                del ema
            write_csv(root / "blocks.csv", ledger)
            print(
                "Through",
                stop,
                {a: round(r.prefix_time + v, 2) for a, v in clocks.items()},
                flush=True,
            )
        write_json(root / "decisions.json", {k: v.rows for k, v in policies.items()})
        files = [
            "decisions.json",
            "blocks.csv",
            "prefix/growth.json",
            "prefix/camera_order.json",
            "prefix/development_split.json",
        ] + [a + "/end/final.pt" for a in ARMS]
        write_json(
            root / "completed.json",
            {
                "protocol": sha256(root / "protocol.json"),
                "files": {k: sha256(root / k) for k in files},
                "prefix": r.prefix_time,
                "fork": before,
                "initial": r.init_hash,
                "band": band,
                "evaluations": records,
            },
        )
    finally:
        r.writer.close()


def score(root, plan):
    import torch

    torch.set_num_threads(5)
    run = read_json(root / "completed.json")
    old = s.old_plan(plan["stage4"])
    if (
        read_json(root / "protocol.json") != plan
        or sha256(root / "protocol.json") != run["protocol"]
        or any(sha256(root / k) != v for k, v in run["files"].items())
        or sha256(root / "prefix/development_split.json") != old["split_sha256"]
        or sha256(root / "prefix/camera_order.json") != old["order_sha256"]
    ):
        raise ValueError("Changed run or protocol")
    ledger = s.stage.csv_rows(root / "blocks.csv")
    if [(int(x["start"]), int(x["stop"]), x["arm"]) for x in ledger] != [
        (i, j, a) for i, j, arms in blocks() for a in arms
    ]:
        raise ValueError("Block order differs")
    order = read_json(s.c.prior.PREFIX / "camera_order.json") + read_json(
        s.c.prior.BASE / "a3/camera_order.json"
    )
    decisions = read_json(root / "decisions.json")
    growth = read_json(root / "prefix/growth.json")
    if [x["step"] for x in growth] != list(range(600, FORK, 100)):
        raise ValueError("Growth changed")
    a0, filtered, band = controls()
    seconds = old["prefix_seconds"] + read_json(s.A0 / "completed.json")["elapsed_seconds"]
    ref = probe.reference()
    records = run["evaluations"]
    results = {}
    identity = None
    if not 0 < run["prefix"] < math.inf or band != run["band"]:
        raise ValueError("Invalid prefix")
    for arm in ARMS:
        replay(arm, decisions[arm], order)
        times = [float(x["seconds"]) for x in ledger if x["arm"] == arm]
        if not all(0 < t < math.inf for t in times):
            raise ValueError("Clock error")
        suffix_time = sum(times)
        t = run["prefix"] + suffix_time
        rows = records[arm]
        expected = [str(i) for i in range(INTERVAL, int(suffix_time) + 1, INTERVAL)]
        if set(rows) != set(expected) | {"end", "original_plane"}:
            raise ValueError("Missing samples")
        last = FORK
        for label in expected + ["end", "original_plane"]:
            row = rows[label]
            folder = "native" if label == "original_plane" else label
            s.check_views(root / arm / folder, row, ref)
            if not last <= row["updates"] <= END or row["gaussians"] != growth[-1]["after"]:
                raise ValueError("Invalid population or updates")
            last = row["updates"]
            if label.isdigit():
                if not -1e-6 <= row["training_seconds"] - run["prefix"] - int(label) < 5:
                    raise ValueError("Clock mismatch")
            elif not math.isclose(row["training_seconds"], t) or last != END:
                raise ValueError("Wrong endpoint")
        checkpoint = torch.load(root / arm / "end/final.pt", map_location="cpu", weights_only=True)
        n = growth[-1]["after"]
        ids = checkpoint["ids"]
        if (
            checkpoint["step"] != END - 1
            or checkpoint["near_plane"] != band
            or len(ids) != n
            or len(ids.unique()) != n
            or (identity is not None and not torch.equal(ids, identity))
            or set(checkpoint["splats"]) != {"means", "quats", "opacities", "scales", "sh0", "shN"}
            or any(
                len(v) != n or not torch.isfinite(v).all() for v in checkpoint["splats"].values()
            )
        ):
            raise ValueError("Invalid EMA checkpoint")
        identity = ids
        base = s.delta(rows["end"], a0)
        matched = s.delta(rows["end"], filtered)
        results[arm] = {
            "seconds": t,
            "speedup": seconds / t,
            "vs_a0": base,
            "vs_clipped_a0": matched,
            "original_plane_vs_a0": s.delta(rows["original_plane"], a0),
            "budget_screen_pass": t <= seconds / 2 and base["joint_win"] and matched["joint_win"],
        }
    u, v = (records[a] for a in ARMS)
    pairs = [dict(seconds=int(k), **s.delta(v[k], u[k])) for k in u if k.isdigit() and k in v]
    wins = sum(x["joint_win"] for x in pairs)
    results.update(
        joint_wins=wins,
        matched=len(pairs),
        endpoint=s.delta(v["end"], u["end"]),
        recovery_supported=results["recovery"]["budget_screen_pass"]
        and len(pairs) >= 3
        and wins > len(pairs) / 2
        and s.delta(v["end"], u["end"])["joint_win"],
    )
    write_csv(root / "differences.csv", pairs)
    write_csv(
        root / "quality.csv",
        [dict(arm=a, label=k, **row) for a in ARMS for k, row in records[a].items()],
    )
    write_json(root / "summary.json", results)
    print(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check", "run", "score"):
        group.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    if not args.score:
        s.d.environment()
    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = register()
    if args.check:
        with TemporaryDirectory() as tmp:
            worker(Path(tmp), plan, True)
        return
    root = args.out.resolve()
    if root.parent != REPO / "results" or not root.name.startswith("a07_stage4g_bonsai"):
        raise ValueError("Use results/a07_stage4g_bonsai*")
    with s.lock(root / ".lock"):
        if args.run and not (root / "completed.json").exists():
            if any(p.name != ".lock" for p in root.iterdir()):
                raise ValueError("Partial run preserved. Use a fresh a07_stage4g_bonsai* folder")
            write_json(root / "protocol.json", plan)
            worker(root, plan, False)
        score(root, plan)


if __name__ == "__main__":
    main()
