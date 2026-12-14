"""Stage 3E. Compare staggered native SSIM anchors with Stage 3D Fixed and Cool."""

import argparse
from collections import Counter
from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import a07_stage3d as d
from a07_stage3d import (START, END, FIRST, CAMERAS, BRIDGE, EMA_INTERVAL, REPO,
                        average, c, evaluate, offload, read_json, run_logged, sha256,
                        stage, write_csv, write_json)
import probe_a07_stage3e as probe

ARMS = ("cool", "fixed", "balanced")
POLISH = FIRST + 40 * CAMERAS
PREVIOUS = REPO / "results/a07_stage3d_bonsai"


def controls():
    previous = d.controls()
    if previous != read_json(PREVIOUS / "protocol.json"):
        raise ValueError("Stage 3D registration changed")
    return dict(source=previous, runner=sha256(Path(__file__)),
                loader=sha256(Path(probe.__file__)), arms=list(ARMS), polish=POLISH,
                primary="ema", adaptive=False, cycle_weights=[.4, .15, .15, .15, .15])


def blocks():
    for start, stop, order in d.blocks():
        yield start, stop, tuple("balanced" if a == "adaptive" else a for a in order)


def schedule(arm, order):
    """Replay each control exactly. Stagger the balanced anchors across five cohorts."""
    if len(order) != END - START or arm not in ARMS:
        raise ValueError("Invalid schedule inputs")
    policy = d.Schedule(arm)
    rows = []
    for step, camera in enumerate(order, START):
        weight = .2
        if arm != "balanced":
            phase, measure = policy.choose(step, camera)
            if measure:
                raise ValueError("Unexpected online evidence request")
            reason = policy.rows[-1]["reason"]
        elif FIRST <= step < POLISH:
            epoch = (step - FIRST) // CAMERAS
            slot = (epoch - camera) % 5
            # Each non-anchor slot corresponds to a distinct pixel in the 2x2 cell.
            phase = -1 if slot == 0 else (0, 3, 1, 2)[(camera + slot - 1) % 4]
            reason = "anchor" if not slot else "interlaced"
            weight = .4 if not slot else .15
        else:
            phase, reason = -1, "full"
        rows.append(dict(step=step, camera=camera, phase=phase, reason=reason, weight=weight))
    if arm == "balanced":
        for i in range(FIRST - START, POLISH - START, 5 * CAMERAS):
            visits = Counter((r["camera"], r["phase"]) for r in rows[i:i+5*CAMERAS])
            if visits != Counter((cam, phase) for cam in range(CAMERAS) for phase in range(-1,4)):
                raise ValueError("Missing camera or phase")
    return rows


def worker(root, plan, checking):
    import torch

    with probe.bridge_runner(root, plan["source"]) as (runner, sched, ids, birth):
        if runner.cfg.ssim_lambda != .2:
            raise ValueError("Unexpected base SSIM weight")
        if not checking:
            paired(runner, sched, root, ids, birth)
            return
        before = offload(c.capture(runner, sched))
        paired(runner, sched, root, ids, birth, dry=True)
        for k, p in runner.splats.items():
            if (not torch.equal(p.cpu(), before["splats"][k])
                    or runner.optimizers[k].state[p]["step"].item() != START):
                raise RuntimeError(f"Unexpected update for {k}")
        evals = {"balanced": dict(raw=[], ema=[])}
        evaluate(runner, root / "paired", "balanced", before["splats"], evals, START,
                 0., None, ids, birth)
        for group in evals["balanced"].values():
            for metric in d.METRICS:
                if abs(group[0][metric] - plan["source"]["bridge"]["evaluations"][-1][metric]) > 1e-5:
                    raise ValueError(f"Bridge {metric} failed reproduction")
        print("Passed frozen bridge, weighted losses, swaps and both evaluation paths")


def paired(runner, sched, root, ids, birth, dry=False):
    import torch

    folder = root / "paired"
    folder.mkdir()
    states, decisions, evaluations = {}, {}, {}
    initial = offload(c.capture(runner, sched))
    for arm in ARMS:
        for kind in ("raw", "ema"):
            for sub in ("stats", "renders"):
                (folder / arm / kind / sub).mkdir(parents=True)
        states[arm] = (deepcopy(initial), deepcopy(initial["splats"]))
        decisions[arm] = schedule(arm, runner.order[START:END])
        evaluations[arm] = dict(raw=[], ema=[])
    del initial
    base = {k: opt.param_groups[0]["lr"] for k, opt in runner.optimizers.items()}
    clocks = dict.fromkeys(ARMS, 0.)
    targets = dict.fromkeys(ARMS, 60)
    ledger = []
    intervals = list(blocks())
    if dry:
        # Include every phase and at least one anchor, with a second swap.
        intervals = [(FIRST, FIRST + 32, ARMS), (POLISH, POLISH + 2, ARMS[::-1])]
        if {r["phase"] for r in decisions["balanced"][FIRST-START:FIRST-START+32]} != set(range(-1, 4)):
            raise ValueError("Insufficient dry coverage")
    for start, stop, order in intervals:
        for position, arm in enumerate(order):
            state, shadow = states.pop(arm)
            c.restore(runner, sched, state)
            ema = {k: t.to(runner.device) for k, t in shadow.items()}
            del state, shadow
            for k, opt in runner.optimizers.items():
                p = runner.splats[k]
                if (opt.param_groups[0]["params"][0] is not p
                        or opt.state[p]["exp_avg"].device != p.device
                        or opt.state[p]["step"].item() != (START if dry else start)):
                    raise ValueError(f"Incorrect optimizer state for {k} at {start}")
            rows = decisions[arm]
            before = clocks[arm]
            torch.cuda.synchronize()
            tic = perf_counter()
            for step in range(start, stop):
                index = runner.order[step]
                data = runner.trainset[index]
                runner.check_camera(step, data["image_id"])
                row = rows[step - START]
                runner.cfg.ssim_lambda = row["weight"]
                loss, _, _ = d.backward(runner, data, row["phase"])
                if dry and not math.isfinite(loss.item()):
                    raise ValueError("Invalid weighted loss")
                factor = c.rate("cool", step)
                for k, opt in runner.optimizers.items():
                    if k != "means":
                        opt.param_groups[0]["lr"] = base[k] * factor
                    if not dry:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                if not dry:
                    sched.step()
                update = step + 1
                elapsed = (update - START) % EMA_INTERVAL
                if not elapsed or update == END or dry:
                    average(runner.splats, ema, elapsed or EMA_INTERVAL)
                milestone = update in (25000, END)
                if update % 10 and update != stop and not milestone:
                    continue
                torch.cuda.synchronize()
                now = perf_counter()
                clocks[arm] += now - tic
                tic = now
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"Nonfinite loss at {update}")
                if clocks[arm] >= targets[arm] or milestone:
                    if clocks[arm] >= targets[arm]:
                        evaluate(runner, folder, arm, ema, evaluations, update, clocks[arm],
                                 targets[arm], ids, birth)
                        targets[arm] += 60
                    if milestone:
                        evaluate(runner, folder, arm, ema, evaluations, update, clocks[arm],
                                 None, ids, birth)
                    torch.cuda.synchronize()
                    tic = perf_counter()
            ledger.append(dict(arm=arm, start=start, stop=stop, position=position,
                               seconds=clocks[arm]-before))
            if stop != END:
                states[arm] = (offload(c.capture(runner, sched)), offload(ema))
            del ema
        write_csv(folder / "blocks.csv", ledger)
        print("Through", stop, {k: round(v, 2) for k, v in clocks.items()}, flush=True)
    if dry:
        return
    write_json(folder / "decisions.json", decisions)
    write_json(folder / "completed.json", dict(
        bridge_sha256=sha256(BRIDGE / "fork.pt"), seconds=clocks, evaluations=evaluations,
        checkpoints={a: {v: sha256(folder / a / v / "final.pt") for v in evaluations[a]}
                     for a in ARMS}))


def compare(samples, times, shared):
    # Reuse the frozen joint-win rule verbatim. Stage 3D names its candidate
    # "adaptive". This experiment is fixed, so translate that slot in both directions.
    def slots(source):
        return dict(cool=source["cool"], fixed=source["fixed"], adaptive=source["balanced"])
    report, rows = d.compare(slots(samples), slots(times), shared)
    for row in rows:
        if row["candidate"] == "adaptive":
            row["candidate"] = "balanced"
    return {k.replace("adaptive", "balanced"): v for k, v in report.items()}, rows


def score(root, plan):
    source = plan["source"]
    bridge = source["bridge"]
    folder = root / "paired"
    run = read_json(folder / "completed.json")
    ledger = stage.csv_rows(folder / "blocks.csv")
    expected = [(a, s, e, i) for s, e, order in blocks() for i, a in enumerate(order)]
    if (run["bridge_sha256"] != bridge["fork_sha256"]
            or sha256(root / "setup/development_split.json") != bridge["split_sha256"]
            or sha256(root / "setup/camera_order.json") != source["previous"]["order_sha256"]
            or [(r["arm"], int(r["start"]), int(r["stop"]), int(r["position"]))
                for r in ledger] != expected):
        raise ValueError("Invalid paired experiment")
    decisions = read_json(folder / "decisions.json")
    order = read_json(BRIDGE / "camera_order.json")
    counts = {}
    for arm in ARMS:
        expected_rows = schedule(arm, order[START-stage.FORK:])
        if decisions[arm] != expected_rows:
            raise ValueError(f"Changed {arm} schedule")
        counts[arm] = Counter(r["reason"] for r in expected_rows)
    shared = source["previous"]["prefix_seconds"] + bridge["elapsed_seconds"]
    ref = stage.csv_rows(c.prior.BASE / "a3/stats/views_30000.csv")
    reference = {r["name"]: r["decoded_rgb_sha256"] for r in ref}
    times, samples, quality = {}, {}, []
    for a in ARMS:
        times[a] = [float(r["seconds"]) for r in ledger if r["arm"] == a]
        seconds = run["seconds"][a]
        if (not all(t > 0 and math.isfinite(t) for t in times[a])
                or not math.isclose(sum(times[a]), seconds)):
            raise ValueError(f"Invalid clock for {a}")
        samples[a] = {}
        for kind in ("raw", "ema"):
            path = folder / a / kind
            if sha256(path / "final.pt") != run["checkpoints"][a][kind]:
                raise ValueError(f"Changed checkpoint for {a}/{kind}")
            records = run["evaluations"][a][kind]
            samples[a][kind] = d.validate_views(path, records, reference, bridge, seconds)
            quality.extend(dict(arm=a, model=kind, total_minutes=(shared+r["training_seconds"])/60,
                                **r) for r in records)
        for key, r in samples[a]["raw"].items():
            avg = samples[a]["ema"][key]
            if any(r[k] != avg[k] for k in ("training_seconds", "updates")):
                raise ValueError("Unpaired EMA and raw measurements")
    report, differences = compare(samples, times, shared)
    report.update(counts=counts, balanced_pass=all(
        report[f"ema_balanced_vs_{arm}"]["pilot_pass"] for arm in ("cool", "fixed")))
    write_csv(root / "quality.csv", quality)
    write_csv(root / "differences.csv", differences)
    write_json(root / "summary.json", report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", action="store_true", help="Run paired continuations and score")
    modes.add_argument("--score", action="store_true")
    modes.add_argument("--check", action="store_true", help="Frozen-weight checks only")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.out.resolve()
    for source in (PREVIOUS, d.SOURCE, c.prior.SOURCE, REPO / "results/a07_stage3_bonsai",
                   REPO / "results/a07_stage3b_bonsai"):
        if root == source or source in root.parents:
            raise ValueError("Keep previous experiments separate")
    plan = controls()
    protocol = root / "protocol.json"
    if args.worker or args.score or protocol.exists():
        if read_json(protocol) != plan:
            raise ValueError("Stage 3E registration changed. Use a fresh directory.")
    if args.worker:
        worker(root, plan, False)
        return
    if not args.score:
        d.environment()
    with d.lock(root / ".stage3e.lock"):
        if args.check:
            with TemporaryDirectory() as temp:
                worker(Path(temp), plan, True)
            return
        if not protocol.exists():
            if any(p.name != ".stage3e.lock" for p in root.iterdir()):
                raise ValueError("Choose an empty Stage 3E output directory")
            write_json(protocol, plan)
        if read_json(protocol) != plan:
            raise ValueError("Registration changed")
        paired_dir = root / "paired"
        if args.run and not (paired_dir / "completed.json").exists():
            if paired_dir.exists():
                paired_dir.rename(root / f"interrupted_{uuid4().hex[:8]}")
            print("Starting Stage 3E from the Stage 3C bridge", flush=True)
            run_logged([sys.executable, "-u", str(Path(__file__).resolve()), str(root), "--worker"],
                       os.environ.copy(), root / "paired.log")
        score(root, plan)


if __name__ == "__main__":
    main()
