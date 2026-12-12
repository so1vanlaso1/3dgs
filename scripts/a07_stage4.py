"""Bonsai Stage 4. Profile / preflight separately. Only --run trains."""

import argparse
import math
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256 as digest
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import a07_stage4_engine as g
from a07_stage3e import END, REPO
from a07_stage4_engine import FORK, START, c, d, e, stage
from run_a05_mip360 import lock, read_json, sha256, write_csv, write_json

ARMS = ("fixed", "fast")
PROFILE = REPO / "results/a07_stage4_profile"
INTERVAL = 120
MILESTONES = (3000, 7000, FORK, START, 25000, END)
BLOCK = 500
METRICS = stage.METRICS
A0 = c.prior.BASE / "a0"


def schedule(arm, order):
    if arm not in ARMS or len(order) != END or set(order) != set(range(d.CAMERAS)):
        raise ValueError("Invalid training sequence")
    visits = Counter()
    phases = []
    for step, camera in enumerate(order[:START]):
        # Keep warmup, the first 300 visits following each actual opacity
        # reset, and every multiview evidence visit at native resolution.
        full = (
            arm == "fixed"
            or step <= 3000
            or (step < FORK and (step % 3000 <= 300 or step % 10 == 0))
        )
        if not full:
            v = visits[camera]
            visits[camera] += 1
            # One native update and two complementary phases per three eligible visits.
            full = v % 3 == 0
        if full:
            phases.append(-1)
        else:
            phases.append((0, 3, 1, 2)[(camera + 2 * (v // 3) + (v % 3) - 1) % 4])
    phases.extend(row["phase"] for row in e.schedule("fixed", order[START:]))
    return phases


def blocks():
    for i, start in enumerate(range(0, END, BLOCK)):
        yield start, start + BLOCK, ARMS if i % 2 == 0 else ARMS[::-1]


def verify_profile(plan):
    receipt = read_json(PROFILE / "profile.json")
    if (
        receipt["plan"] != plan
        or receipt["engine"] != sha256(Path(g.__file__))
        or receipt["profiler"] != sha256(REPO / "scripts/profile_a07_stage4.py")
    ):
        raise ValueError("Profile and registered source differ")
    checks = stage.csv_rows(PROFILE / "correctness.csv")
    evidence = stage.csv_rows(PROFILE / "evidence.csv")
    timing = stage.csv_rows(PROFILE / "timings.csv")
    if (
        len(checks) != 48
        or len(evidence) != 24
        or len(timing) != 216
        or len({(x["step"], x["camera"], x["phase"]) for x in checks}) != 48
        or len({x["camera"] for x in evidence}) != 24
    ):
        raise ValueError("Incomplete profile")
    for v in checks:
        if (
            not 0 <= float(v["pixel_mae"]) < 1e-5
            or not 0 <= float(v["loss_delta"]) < 1e-5
            or any(
                not 0 <= float(v[k]) < 0.005
                for k in ("means", "quats", "scales", "opacities", "sh0", "shN", "absgrad")
            )
        ):
            raise ValueError("Gradient or pixel comparison failed")
    for v in evidence:
        if any(not 0 <= float(x) < 1e-4 for k, x in v.items() if k != "camera"):
            raise ValueError("Attribution mismatch")
    return {
        f: sha256(PROFILE / f)
        for f in ("profile.json", "correctness.csv", "evidence.csv", "timings.csv", "adam.csv")
    }


def registration():
    old = e.controls()
    if old != read_json(REPO / "results/a07_stage3e_bonsai/protocol.json"):
        raise ValueError("Stage 3E registration changed")
    return {
        "previous": old,
        "profile": verify_profile(old),
        "runner": sha256(Path(__file__)),
        "arms": list(ARMS),
        "block": BLOCK,
        "milestones": list(MILESTONES),
        "interval": INTERVAL,
        "primary": "raw through 20001 then EMA",
        "reference": "Stage 2 A0 archive",
        "required_speedup": 2.0,
        "quality": "strict joint endpoint vs A0",
    }


def old_plan(plan):
    return plan["previous"]["source"]["previous"]


def fingerprint(splats):
    h = digest()
    for key in sorted(splats):
        h.update(key.encode())
        h.update(splats[key].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_runner(out, plan, arm):
    import torch
    from a05_mip360_worker import Config

    old = old_plan(plan)
    spec = old["spec"]
    if (
        str(torch.cuda.get_device_properties(0).uuid) != spec["device_uuid"]
        or torch.__version__ != spec["torch"]
        or torch.version.cuda != spec["cuda"]
    ):
        raise ValueError("GPU or runtime changed")
    strategy, runner = stage.worker_types()
    cfg = read_json(Path(spec["config"]))
    s = strategy(**cfg.pop("strategy"))
    if (
        s.refine_stop_iter != START
        or s.refine_every != 100
        or s.reset_every != 3000
        or s.refine_start_iter != 500
        or s.refine_scale2d_stop_iter
        or s.score_every != 10
        or s.pause_refine_after_reset
        or s.split_mode != "long_axis"
        or s.clone_policy != "split"
        or not s.absgrad
        or cfg["batch_size"] != 1
        or not cfg["packed"]
        or cfg["max_steps"] != END
        or cfg["ssim_lambda"] != 0.2
    ):
        raise ValueError("Expected frozen A06 Bonsai configuration")
    s.fused_recycling = arm == "fast"
    cfg.update(
        strategy=s,
        result_dir=str(out),
        data_dir=spec["data"],
        record_experiment=False,
        timed_eval_seconds=[],
    )
    r = runner(Config(**cfg), "a3", spec, old["prefix_runner_sha256"])
    if (
        sha256(out / "development_split.json") != old["split_sha256"]
        or sha256(out / "camera_order.json") != old["order_sha256"]
        or r.camera_sha != plan["previous"]["source"]["bridge"]["camera_sequence_sha256"]
    ):
        raise ValueError("Camera order or split differs")
    r.scheduler = torch.optim.lr_scheduler.ExponentialLR(r.optimizers["means"], 0.01 ** (1 / END))
    r.base_lr = {k: opt.param_groups[0]["lr"] for k, opt in r.optimizers.items()}
    r.phases = schedule(arm, r.order)
    r.elapsed, r.target, r.ema = 0.0, INTERVAL, None
    r.arm = arm
    r.init_hash = fingerprint(r.splats)
    write_json(out / "phases.json", r.phases)
    return r


def refine(r, step):
    """A06 through 14,999, then only opacity/scale pruning through 20,000."""
    import torch

    from gsplat.strategy.ops import reset_opa

    if not 500 < step < START or step % 100:
        return
    s, state = r.cfg.strategy, r.strategy_state
    r.lineage.step = step
    args = (r.splats, r.optimizers, state, step)
    if step < FORK or r.arm == "fixed":
        s._grow_gs(*args, scene=r.lineage)
    else:
        state["growth_history"].append(
            {"step": step, "before": len(r.splats["means"]), "added": 0, "recycled": 0}
        )
    s._prune_gs(*args, scene=r.lineage)
    if step < FORK or r.arm == "fixed":
        state["grad2d"].zero_()
        state["count"].zero_()
    if r.arm == "fixed":
        torch.cuda.empty_cache()
    if step < FORK and step % 3000 == 0:
        reset_opa(r.splats, r.optimizers, state, value=s.prune_opa * 2.0)
        r.reset_steps.append(step)


def visit(r, step, dry=False):
    fast = r.arm == "fast"
    data = r.trainset[r.order[step]]
    r.check_camera(step, int(data["image_id"]))
    stats = step < (FORK if fast else START)
    loss, _, info = g.compute(
        r, data, step, r.phases[step], stats=stats, absolute=not fast, fast=fast
    )
    del info, _
    if dry:
        r.splats.zero_grad(set_to_none=True)
        return loss
    factor = c.rate("cool", step) if step >= START else 1.0
    for k, opt in r.optimizers.items():
        if k != "means":
            opt.param_groups[0]["lr"] = r.base_lr[k] * factor
        opt.step()
        opt.zero_grad(set_to_none=True)
    r.scheduler.step()
    refine(r, step)
    update = step + 1
    if update == START:
        r.ema = {k: p.detach().clone() for k, p in r.splats.items()}
    elif update > START:
        elapsed = (update - START) % d.EMA_INTERVAL
        if not elapsed or update == END:
            d.average(r.splats, r.ema, elapsed or d.EMA_INTERVAL)
    return loss


@contextmanager
def park_moments(runners):
    """Give full-resolution VGG the memory used by both sets of Adam moments."""
    import torch

    parked = []
    try:
        for runner in runners:
            for opt in runner.optimizers.values():
                for state in opt.state.values():
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key in state and state[key].is_cuda:
                            device = state[key].device
                            state[key] = state[key].cpu()
                            parked.append((state, key, device))
        torch.cuda.empty_cache()
        yield
    finally:
        torch.cuda.empty_cache()
        for state, key, device in parked:
            state[key] = state[key].to(device)
        torch.cuda.reset_peak_memory_stats()


def evaluate(r, update, target=None):
    import torch

    raw = None
    if update > START:
        raw = {k: p.detach().clone() for k, p in r.splats.items()}
        r.splats.load_state_dict(r.ema)
    try:
        r.eval(
            update - 1,
            stage="time" if target else "val",
            save_images=not target and update == END,
            train_seconds=r.elapsed,
            target_seconds=target,
        )
        r.evaluations[-1]["model"] = "ema" if raw else "raw"
        if not target and update == END:
            r.scene.validate()
            if any(not torch.isfinite(t).all() for t in (*r.splats.values(), *raw.values())):
                raise FloatingPointError("Invalid final parameters")
            torch.save(
                {
                    "step": update - 1,
                    "splats": r.splats.state_dict(),
                    "raw": raw,
                    "ids": r.lineage.ids,
                    "birth": r.lineage.birth,
                },
                r.output / "final.pt",
            )
    finally:
        if raw:
            r.splats.load_state_dict(raw)


def run_block(r, start, stop, runners):
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    peak = 0
    tic = perf_counter()
    before = r.elapsed
    for step in range(start, stop):
        loss = visit(r, step)
        update = step + 1
        if update % 10 and update not in MILESTONES:
            continue
        torch.cuda.synchronize()
        now = perf_counter()
        r.elapsed += now - tic
        tic = now
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"Invalid loss at {update}")
        if r.elapsed >= r.target or update in MILESTONES:
            peak = max(peak, torch.cuda.max_memory_allocated())
            with park_moments(runners):
                if r.elapsed >= r.target:
                    evaluate(r, update, r.target)
                    r.target += INTERVAL
                if update in MILESTONES:
                    evaluate(r, update)
            torch.cuda.synchronize()
            tic = perf_counter()
    return r.elapsed - before, max(peak, torch.cuda.max_memory_allocated())


def worker(root, plan, dry):
    for path in (REPO, REPO / "examples"):
        sys.path.insert(0, str(path))
    import torch

    with ExitStack() as stack:
        runners = {}
        for arm in ARMS:
            r = make_runner(root / arm, plan, arm)
            stack.callback(r.writer.close)
            runners[arm] = r
        a, b = runners.values()
        if a.init_hash != b.init_hash or any(
            a.splats[k].data_ptr() == b.splats[k].data_ptr() for k in a.splats
        ):
            raise RuntimeError("Mismatched initialization or shared parameter storage")
        a.trainset.preload_images(num_workers=a.cfg.image_cache_workers)
        b.trainset = a.trainset
        for r in runners.values():
            if dry:
                sample = [
                    0,
                    500,
                    3001,
                    3310,
                    6001,
                    14999,
                    15000,
                    15011,
                    20000,
                    START,
                    23001,
                    END - 1,
                ]
                sample += (
                    [r.phases.index(v, 3301, FORK) for v in range(4)] if r.arm == "fast" else []
                )
                for step in sample:
                    if not torch.isfinite(visit(r, step, dry=True)):
                        raise FloatingPointError(f"Dry loss failed at {step}")
                if r.init_hash != fingerprint(r.splats) or any(
                    x.state for x in r.optimizers.values()
                ):
                    raise RuntimeError("Preflight changed training state")
                print(r.arm, "preflight passed", Counter(r.phases))
            else:
                # Prime the extension and image loss before either arm's clock.
                # No evidence or parameter update on this discarded render.
                g.compute(r, r.trainset[r.order[0]], 0)
                r.splats.zero_grad(set_to_none=True)
        if dry:
            return
        ledger = []
        for start, stop, order in blocks():
            for pos, arm in enumerate(order):
                r = runners[arm]
                elapsed, peak = run_block(r, start, stop, runners.values())
                ledger.append(
                    {
                        "arm": arm,
                        "start": start,
                        "stop": stop,
                        "position": pos,
                        "seconds": elapsed,
                        "gaussians": len(r.splats["means"]),
                        "paired_peak_allocated_bytes": peak,
                    }
                )
            write_csv(root / "blocks.csv", ledger)
            print("Through", stop, {k: round(r.elapsed, 2) for k, r in runners.items()}, flush=True)
        runs = {}
        for arm, r in runners.items():
            write_json(r.output / "growth.json", r.strategy_state["growth_history"])
            write_csv(r.output / "lineage.csv", r.lineage.rows)
            runs[arm] = {
                "initial": r.init_hash,
                "resets": r.reset_steps,
                "evaluations": r.evaluations,
                "seconds": r.elapsed,
                "camera_sha": r.camera_sha,
                "files": {
                    name: sha256(r.output / name)
                    for name in ("final.pt", "phases.json", "growth.json", "lineage.csv")
                },
            }
        write_json(
            root / "completed.json",
            {
                "arms": runs,
                "ledger": sha256(root / "blocks.csv"),
                "registration": sha256(root.parent / "protocol.json"),
            },
        )


def delta(a, b):
    diff = {k: a[k] - b[k] for k in METRICS}
    return dict(**diff, joint_win=diff["psnr"] > 0 and diff["ssim"] > 0 and diff["lpips_vgg"] < 0)


def compare(samples, times, archive, archive_seconds):
    fixed, fast = (samples[k] for k in ARMS)
    common = sorted(set(fixed) & set(fast))
    differences = [dict(kind=k, target=t, **delta(fast[k, t], fixed[k, t])) for k, t in common]
    timed = [x["joint_win"] for x in differences if x["kind"] == "seconds"]
    total = {a: sum(times[a]) for a in ARMS}
    faster = sum(x < y for x, y in zip(times["fast"], times["fixed"], strict=True))
    speedup = archive_seconds / total["fast"]
    final = delta(fast["updates", END], archive)
    pilot = (
        total["fast"] < total["fixed"]
        and faster > len(times["fast"]) / 2
        and len(timed) >= 3
        and sum(timed) > len(timed) / 2
    )
    return {
        "seconds": total,
        "paired_saving": 1 - total["fast"] / total["fixed"],
        "faster_blocks": faster,
        "blocks": len(times["fast"]),
        "joint_wins": sum(timed),
        "matched_times": len(timed),
        "fixed_pilot_pass": pilot,
        "archived_a0_seconds": archive_seconds,
        "archived_a0_speedup": speedup,
        "endpoint_vs_a0": final,
        "endpoint_vs_fixed": delta(fast["updates", END], fixed["updates", END]),
        "twofold_screen_pass": speedup >= 2 and final["joint_win"],
        "stage4_bonsai_pass": pilot and speedup >= 2 and final["joint_win"],
    }, differences


def check_views(path, sample, reference):
    views = stage.csv_rows(path / "stats" / f"views_{sample['updates']:05}.csv")
    if (
        len(views) != 32
        or sample["views"] != 32
        or len(reference) != 32
        or {v["name"]: v["decoded_rgb_sha256"] for v in views} != reference
    ):
        raise ValueError("Development views changed")
    for k in (*METRICS, "lpips_alex"):
        observed = mean(float(v[k]) for v in views)
        if not math.isfinite(observed) or not math.isclose(observed, sample[k], abs_tol=1e-7):
            raise ValueError(f"Invalid {k} at {path}")


def validate_samples(folder, rows, reference, seconds):
    result = {}
    last = last_step = 0
    for sample in rows:
        t = sample["training_seconds"]
        update = sample["updates"]
        target = sample.get("target_seconds")
        key = ("seconds", target) if target else ("updates", update)
        if (
            key in result
            or not last <= t <= seconds
            or not last_step <= update <= END
            or sample["model"] != ("ema" if update > START else "raw")
            or sample["gaussians"] <= 0
            or (target and not 0 <= t - target < 5)
        ):
            raise ValueError(f"Invalid snapshot {key}")
        check_views(folder / f"time_{target:04}" if target else folder, sample, reference)
        result[key] = sample
        last, last_step = t, update
    expected = {("seconds", t) for t in range(INTERVAL, int(seconds) + 1, INTERVAL)}
    if (
        set(result) != expected | {("updates", i) for i in MILESTONES}
        or result["updates", END]["training_seconds"] != seconds
    ):
        raise ValueError("Incomplete measurements")
    return result


def score(root, plan):
    import torch

    torch.set_num_threads(5)
    folder = root / "paired"
    run = read_json(folder / "completed.json")
    ledger = stage.csv_rows(folder / "blocks.csv")
    old = old_plan(plan)
    expected = [(a, s, t, i) for s, t, order in blocks() for i, a in enumerate(order)]
    if (
        sha256(root / "protocol.json") != run["registration"]
        or read_json(root / "protocol.json") != plan
        or sha256(folder / "blocks.csv") != run["ledger"]
        or [(x["arm"], int(x["start"]), int(x["stop"]), int(x["position"])) for x in ledger]
        != expected
        or len({run["arms"][a]["initial"] for a in ARMS}) != 1
    ):
        raise ValueError("Invalid paired run or initialization")
    reference = {
        v["name"]: v["decoded_rgb_sha256"]
        for v in stage.csv_rows(c.prior.BASE / "a3/stats/views_30000.csv")
    }
    baseline = read_json(A0 / "completed.json")
    archive = baseline["evaluations"][-1]
    check_views(A0, archive, reference)
    order = read_json(c.prior.PREFIX / "camera_order.json") + read_json(
        c.prior.BASE / "a3/camera_order.json"
    )
    times, samples, quality = {}, {}, []
    for arm in ARMS:
        branch = folder / arm
        receipt = run["arms"][arm]
        times[arm] = [float(v["seconds"]) for v in ledger if v["arm"] == arm]
        seconds = receipt["seconds"]
        if (
            not all(0 < x < math.inf for x in times[arm])
            or not math.isclose(seconds, sum(times[arm]))
            or receipt["resets"] != [3000, 6000, 9000, 12000]
            or receipt["camera_sha"] != baseline["camera_sequence_sha256"]
            or sha256(branch / "development_split.json") != old["split_sha256"]
            or sha256(branch / "camera_order.json") != old["order_sha256"]
            or set(receipt["files"]) != {"final.pt", "phases.json", "growth.json", "lineage.csv"}
            or any(sha256(branch / k) != v for k, v in receipt["files"].items())
            or read_json(branch / "phases.json") != schedule(arm, order)
        ):
            raise ValueError(f"Invalid {arm} provenance")
        edits = read_json(branch / "growth.json")
        if [q["step"] for q in edits] != list(range(600, START, 100)) or any(
            q["added"] or q["recycled"] for q in edits if q["step"] >= FORK
        ):
            raise ValueError("Structural schedule changed")
        samples[arm] = validate_samples(branch, receipt["evaluations"], reference, seconds)
        quality.extend(dict(arm=arm, **v) for v in receipt["evaluations"])
        state = torch.load(branch / "final.pt", map_location="cpu", weights_only=True)
        n = samples[arm]["updates", END]["gaussians"]
        if (
            state["step"] != END - 1
            or len(state["ids"]) != n
            or len(state["birth"]) != n
            or len(torch.unique(state["ids"])) != n
            or edits[-1]["after"] != n
            or any(
                set(state[k]) != {"means", "quats", "scales", "opacities", "sh0", "shN"}
                or any(len(t) != n or not torch.isfinite(t).all() for t in state[k].values())
                for k in ("raw", "splats")
            )
        ):
            raise ValueError("Invalid endpoint")
        del state
    summary, diffs = compare(
        samples, times, archive, old["prefix_seconds"] + baseline["elapsed_seconds"]
    )
    write_csv(root / "quality.csv", quality)
    write_csv(root / "differences.csv", diffs)
    write_json(root / "summary.json", summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check", "run", "score"):
        modes.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    if not args.score:
        d.environment()
    plan = registration()
    if args.check:
        with TemporaryDirectory() as tmp:
            worker(Path(tmp), plan, True)
        return
    if root.parent != (REPO / "results").resolve() or not root.name.startswith("a07_stage4_bonsai"):
        raise ValueError("Choose a fresh results/a07_stage4_bonsai* directory")
    with lock(root / ".lock"):
        protocol = root / "protocol.json"
        if not protocol.exists() and args.run:
            if any(q.name != ".lock" for q in root.iterdir()):
                raise ValueError("Output directory is not empty")
            write_json(protocol, plan)
        if read_json(protocol) != plan:
            raise ValueError("Changed registration")
        folder = root / "paired"
        if args.run and not (folder / "completed.json").exists():
            if folder.exists():
                folder.rename(root / ("interrupted_" + uuid4().hex[:8]))
            folder.mkdir()
            worker(folder, plan, False)
        score(root, plan)


if __name__ == "__main__":
    main()
