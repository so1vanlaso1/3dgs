"""Matched A0 and Uniform training on two GPUs, then frozen Peak conversion."""

import argparse
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import a07_stage2 as stage
import probe_a07_stage4h_peak as peak
from run_a05_mip360 import (
    REPO,
    SCENES,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)

g, s = peak.g, peak.s
OTHER = tuple(x for x in SCENES if x != "bonsai")
ROOT = REPO / "results/a07_generalization"
ARMS = ("a0", "uniform")


def split_for(scene):
    manifest = read_json(stage.A06_ARCHIVE / "datasets" / f"{scene}.json")
    names = [v["name"] for v in manifest["views"]]
    train = [name for i, name in enumerate(names) if i % 8]
    return {
        "train": [x for i, x in enumerate(train) if i % 8],
        "development": train[::8],
        "test": names[::8],
    }


def plan():
    base = stage.plan(OTHER)
    files = [
        Path(__file__),
        REPO / "scripts" / "a06_source_hashes_lf.json",
        *(
            REPO / "scripts" / name
            for name in (
                "a05_mip360_worker.py",
                "a07_stage3d.py",
                "a07_stage4.py",
                "a07_stage4_engine.py",
                "a07_stage4g.py",
                "probe_a07_stage4g.py",
                "a07_stage4h.py",
                "probe_a07_stage4h_peak.py",
            )
        ),
    ]
    return {
        "jobs": base["jobs"],
        "archive": base["archive_sha256"],
        "stage2": base["runner_sha256"],
        "sources": {f.name: sha256(f) for f in files},
        "seed": 42,
        "fork": g.FORK,
        "updates": [stage.END, g.END],
        "criterion": "2x and strict joint endpoint wins versus native and clipped A0 per scene",
    }


def configure(n):
    # Each worker owns one scene. Retain the original update budget and last three dense epochs.
    s.d.CAMERAS = g.N = n
    g.FIRST = g.FORK + (-g.FORK) % n
    g.POLISH = g.END - 3 * n
    if not g.FIRST < g.POLISH:
        raise ValueError("Insufficient steps")


def runner(folder, job, scene, arm):
    import torch
    from a05_mip360_worker import Config

    cfg = read_json(Path(job["config"]))
    strategy, run = stage.worker_types()
    st = strategy(**cfg.pop("strategy"))
    if (
        cfg["seed"] != 42
        or cfg["max_steps"] != stage.END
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
        strategy=st,
        load_exposure=False,
        data_dir=job["data"],
        result_dir=str(folder),
        record_experiment=False,
        timed_eval_seconds=[],
    )
    r = run(Config(**cfg), "a0", job, None)
    if read_json(folder / "development_split.json") != split_for(scene):
        raise ValueError("Unexpected camera split")
    configure(len(r.trainset))
    r.arm = "fast" if arm == "uniform" else "fixed"
    r.phases = s.schedule(r.arm, r.order)[: g.FORK]
    r.base_lr = {k: o.param_groups[0]["lr"] for k, o in r.optimizers.items()}
    r.scheduler = torch.optim.lr_scheduler.ExponentialLR(
        r.optimizers["means"], 0.01 ** (1 / stage.END)
    )
    write_json(folder / "camera_order.json", r.order)
    return r


def baseline(r, step, dry=False):
    from gsplat.strategy.budget import BudgetStrategy

    data = r.trainset[r.order[step]]
    r.check_camera(step, int(data["image_id"]))
    stats = step < r.cfg.strategy.refine_stop_iter
    loss, _, info = s.g.compute(r, data, step, stats=stats, absolute=True)
    del _, info
    if dry:
        r.splats.zero_grad(set_to_none=True)
        return loss
    for opt in r.optimizers.values():
        opt.step()
        opt.zero_grad(set_to_none=True)
    r.scheduler.step()
    if stats:
        # Use the original A06 edits, including 15K and 18K resets, without Stage 2 probes.
        r.lineage.step = step
        BudgetStrategy._apply_refinement(
            r.cfg.strategy, r.splats, r.optimizers, r.strategy_state, step, r.lineage
        )
    return loss


def train(r, folder, arm, band, setup):
    import torch

    candidate = arm == "uniform"
    end = g.END if candidate else stage.END
    policy = g.Policy("uniform")
    near = r.cfg.near_plane
    ema = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    for step in range(end):
        if not candidate:
            loss = baseline(r, step)
        elif step < g.FORK:
            loss = s.visit(r, step)
        else:
            if step == g.FORK:
                if r.reset_steps != [3000, 6000]:
                    raise ValueError("Unexpected prefix resets")
                r.cfg.near_plane = band
                r.cfg.strategy.absgrad = False
                ema = {k: p.detach().clone() for k, p in r.splats.items()}
            loss = g.visit(r, policy, step, near, ema)
        if (step + 1) % 10 == 0 or step + 1 == end:
            torch.cuda.synchronize()
            if not math.isfinite(loss.item()):
                raise FloatingPointError(step)
            if (step + 1) % 1000 == 0 or step + 1 == end:
                print(
                    step + 1,
                    end,
                    round(perf_counter() - tic, 2),
                    len(r.splats["means"]),
                    flush=True,
                )
    seconds = perf_counter() - tic + (setup if candidate else 0)
    mem = torch.cuda.max_memory_allocated()
    r.scene.validate()
    history = r.strategy_state["growth_history"]
    if [x["step"] for x in history] != list(range(600, g.FORK if candidate else 20001, 100)):
        raise ValueError("Unexpected refinement cadence")
    write_json(folder / "growth.json", history)
    if candidate:
        write_json(folder / "decisions.json", policy.rows)
    state = {
        "step": end - 1,
        "near_plane": r.cfg.near_plane,
        "ids": r.lineage.ids,
        "birth": r.lineage.birth,
        "splats": ema if candidate else r.splats.state_dict(),
    }
    torch.save(s.d.offload(state), folder / "final.pt")
    return {
        "seconds": seconds,
        "peak_bytes": mem,
        "updates": end,
        "checkpoint": sha256(folder / "final.pt"),
    }


def evaluate(r, folder, name, plane, end, seconds):
    r.output = folder / name
    (r.output / "stats").mkdir(parents=True, exist_ok=True)
    r.cfg.near_plane = plane
    r.cfg.max_steps = end
    r.eval(end - 1, train_seconds=seconds, save_images=False)
    return r.evaluations[-1]


def view_hashes(folder, name, row):
    data = stage.csv_rows(folder / name / "stats" / f"views_{row['updates']:05}.csv")
    if len(data) != row["views"] or any(
        not math.isclose(mean(float(v[k]) for v in data), row[k], abs_tol=1e-7) for k in s.METRICS
    ):
        raise ValueError("Invalid development metrics")
    return {v["name"]: v["decoded_rgb_sha256"] for v in data}


def worker(root, scene, arm, folder, dry):
    import torch

    job = read_json(root / "protocol.json")["jobs"][scene]
    r = runner(folder, job, scene, arm)
    try:
        initial = s.fingerprint(r.splats)
        identity = {
            "scene": scene,
            "arm": arm,
            "initial": initial,
            "order": r.camera_sha,
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "torch": str(torch.__version__),
            "protocol": sha256(root / "protocol.json"),
        }
        near = r.cfg.near_plane
        tic = perf_counter()
        band = g.probe.fitting_band(r)
        setup = perf_counter() - tic
        identity["band"] = band
        if dry:
            tests = [baseline(r, 0, True), s.visit(r, 3310, True)]
            r.cfg.near_plane = band
            tests.append(g.visit(r, g.Policy("uniform"), g.FIRST + g.N, near, None, dry=True))
            if (
                not all(torch.isfinite(x) for x in tests)
                or s.fingerprint(r.splats) != initial
                or any(o.state for o in r.optimizers.values())
            ):
                raise ValueError("Preflight failed")
            print("Frozen GPU check passed", scene, band, flush=True)
            return
        r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
        path = folder / "trained.json"
        if not path.exists():
            s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            write_json(path, {"identity": identity, **train(r, folder, arm, band, setup)})
        rec = read_json(path)
        if rec["identity"] != identity or rec["checkpoint"] != sha256(folder / "final.pt"):
            raise ValueError("Saved training receipt differs")
        # Free Adam and strategy buffers before VGG and peak conversion on a 6 GiB GPU.
        for opt in r.optimizers.values():
            opt.state.clear()
        r.strategy_state.clear()
        r.cfg.strategy.absgrad = False
        torch.cuda.empty_cache()
        with torch.no_grad():
            model = torch.load(folder / "final.pt", weights_only=True, map_location=r.device)
            for k, p in r.splats.items():
                p.data = model["splats"][k]
                if not torch.isfinite(p).all():
                    raise ValueError("Nonfinite model")
            end, seconds = rec["updates"], rec["seconds"]
            rows = {}
            if arm == "uniform":
                r.cfg.near_plane = near
                torch.cuda.synchronize()
                tic = perf_counter()
                close, far = peak.peak(r, band)
                converted = peak.h.convert(model, close, far, near, "soft")
                torch.cuda.synchronize()
                extra = perf_counter() - tic
                torch.save(s.d.offload(converted), folder / "peak.pt")
                rec.update(conversion=extra, peak_sha256=sha256(folder / "peak.pt"))
            rows["native"] = evaluate(r, folder, "native", near, end, seconds)
            rows["clip"] = evaluate(r, folder, "clip", band, end, seconds)
            if arm == "uniform":
                peak.h.install(
                    r, torch.load(folder / "peak.pt", weights_only=True, map_location=r.device)
                )
                rows["peak"] = evaluate(r, folder, "peak", near, end, seconds + extra)
            write_json(folder / "completed.json", dict(rec, rows=rows))
    finally:
        r.writer.close()


def score(root, scene):
    data = {}
    reference = None
    keys = []
    for arm in ARMS:
        folder = root / scene / arm
        rec = read_json(folder / "completed.json")
        who = rec["identity"]
        if (
            who["protocol"] != sha256(root / "protocol.json")
            or who["scene"] != scene
            or who["arm"] != arm
            or rec["checkpoint"] != sha256(folder / "final.pt")
            or not 0 < rec["seconds"] < math.inf
            or read_json(folder / "development_split.json") != split_for(scene)
        ):
            raise ValueError(f"Invalid receipt {scene}/{arm}")
        keys.append({k: v for k, v in who.items() if k != "arm"})
        if arm == "uniform" and (
            rec["peak_sha256"] != sha256(folder / "peak.pt") or not 0 < rec["conversion"] < math.inf
        ):
            raise ValueError("Invalid conversion")
        for name, row in rec["rows"].items():
            expected = rec["seconds"] + (rec["conversion"] if name == "peak" else 0)
            if (
                row["updates"] != (stage.END if arm == "a0" else g.END)
                or row["training_seconds"] != expected
            ):
                raise ValueError("Endpoint mismatch")
            hashes = view_hashes(folder, name, row)
            if list(hashes) != split_for(scene)["development"] or (
                reference is not None and hashes != reference
            ):
                raise ValueError("Different validation images")
            reference = hashes
        data[arm] = rec["rows"]
    if keys[0] != keys[1]:
        raise ValueError("Different initialization, split, camera order, hardware or cutoff")
    a, b = data["a0"], data["uniform"]
    results = {}
    for name, row in (("uniform", b["clip"]), ("peak", b["peak"])):
        results[name] = peak.h.screen(row, a["native"], a["clip"], a["native"]["training_seconds"])
        results[name]["passed"] = results[name].pop("native_screen_pass")
    return {"scene": scene, "band": keys[0]["band"], "metrics": data, "results": results}


def campaign(root, scenes, run):
    if run:
        gpu_ids = visible_gpu_ids()
        if len(gpu_ids) < 2:
            raise RuntimeError(
                f"Two CUDA GPUs are required for this run; found {len(gpu_ids)}. "
                "Check `nvidia-smi` and CUDA_VISIBLE_DEVICES."
            )
        stop = threading.Event()
        jobs = [(scene, arm) for scene in scenes for arm in ARMS]
        jobs_lock = threading.Lock()
        cpu_total = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        cpu_split = [max(1, (cpu_total + 1) // 2), max(1, cpu_total // 2)]
        # Each lane owns one GPU. A failed lane stops the other subprocess cleanly.
        def lane(gpu_id, cpu_threads):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MAX_JOBS"):
                env[key] = str(cpu_threads)
            try:
                while not stop.is_set():
                    with jobs_lock:
                        if not jobs:
                            return
                        scene, arm = jobs.pop(0)
                    folder = root / scene / arm
                    if (folder / "completed.json").exists():
                        print(f"Found {scene} {arm}", flush=True)
                        continue
                    if folder.exists() and not (folder / "trained.json").exists():
                        folder.rename(folder.with_name(f"{arm}_partial_{uuid4().hex[:8]}"))
                    print(f"Starting {scene} {arm} on GPU {gpu_id} with {cpu_threads} CPU threads", flush=True)
                    run_logged(
                        [sys.executable, "-u", str(Path(__file__).resolve()), str(root),
                         "--run", "--worker", scene, arm],
                        env,
                        root / f"{scene}_{arm}.log",
                        stopping=stop,
                    )
            except BaseException:
                stop.set()
                raise

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(lane, gpu_ids[i], cpu_split[i]) for i in range(2)]
                for future in futures:
                    future.result()
        except BaseException:
            stop.set()
            raise

    summary = {}
    table = []
    for scene in scenes:
        for arm in ARMS:
            if not (root / scene / arm / "completed.json").exists():
                raise ValueError(f"Missing completed worker {root / scene / arm}")
        rec = score(root, scene)
        summary[scene] = rec
        for arm, rows in rec["metrics"].items():
            for name, row in rows.items():
                result = (
                    rec["results"].get({"clip": "uniform", "peak": "peak"}.get(name))
                    if arm == "uniform"
                    else None
                )
                table.append(
                    {
                        "scene": scene,
                        "arm": arm,
                        "mode": name,
                        "band": rec["band"],
                        **row,
                        "speedup": result["speedup"] if result else None,
                        "passed": result["passed"] if result else None,
                    }
                )
        print(scene, {k: v["passed"] for k, v in rec["results"].items()}, flush=True)
        write_csv(root / "quality.csv", table)
        write_json(root / "summary.json", summary)
    for variant in ("uniform", "peak"):
        print(
            variant,
            sum(rec["results"][variant]["passed"] for rec in summary.values()),
            "of",
            len(summary),
            "passed",
        )


def visible_gpu_ids():
    """Return the original CUDA visibility tokens for the first two usable GPUs."""
    import torch

    count = torch.cuda.device_count()
    configured = os.environ.get("CUDA_VISIBLE_DEVICES")
    if configured is None:
        return [str(i) for i in range(count)]
    tokens = [token.strip() for token in configured.split(",") if token.strip()]
    return tokens[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("run", "score", "check"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.parent != REPO / "results" or not root.name.startswith("a07_generalization"):
        raise ValueError("Use results/a07_generalization*")
    if args.worker:
        scene, arm = args.worker
        if not args.run or scene not in OTHER or arm not in ARMS:
            raise ValueError("Invalid worker")
        s.d.environment()
        sys.path[:0] = [str(REPO), str(REPO / "examples")]
        worker(root, scene, arm, root / scene / arm, False)
        return
    config = plan()
    if args.check:
        for scene in OTHER:
            split = split_for(scene)
            configure(len(split["train"]))
            p = g.Policy("uniform")
            for i in range(g.FORK, g.END):
                p.choose(i, i % g.N)
            print(
                scene,
                g.N,
                len(split["development"]),
                sum(x["phase"] >= 0 for x in p.rows),
                "sampled suffix steps",
                flush=True,
            )
        s.d.environment()
        sys.path[:0] = [str(REPO), str(REPO / "examples")]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_json(folder / "protocol.json", config)
            worker(folder, "bicycle", "uniform", folder / "dry", True)
        return
    with lock(root / ".lock"):
        protocol = root / "protocol.json"
        if not protocol.exists() and args.run:
            write_json(protocol, config)
        if read_json(protocol) != config:
            raise ValueError("Protocol changed. Use a fresh output directory.")
        campaign(root, OTHER, args.run)


if __name__ == "__main__":
    main()
