"""Stage 4L. Only --run continues the two reviewed full-view Calypso forks."""

import argparse
import hashlib
import importlib.util
import math
import os
import struct
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import quality_4l_engine as engine
import run_quality_4k as k
from quality_4l_engine import ENDS, FORK, GROW_STOP, a, e
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4k import j

OUT = REPO / "results/a07_4l"
SCRIPT = Path(__file__).resolve()
A0 = {
    "bicycle": "8f7c46f858c5d2b43c24bf779c8a5f80841382af9594b8708b266a1f5447ef77",
    "garden": "4ab8a5f9944888c11bf2260654f52fe676cd97dc0fe06a80b82b89822ea0284b",
}
OLD = {
    "registration.json": "90d9d74f75e2a5db671887d3ad13c55cab7e7ac7e5544ad2726d4897967c2104",
    "scenes.csv": "6b83f27b0c2ed1034e44b4010cd6511dca8ef26ed98200949fe107640d484a35",
    "views.csv": "f8a4641815098db6ea1db02f31ae257abed34de823ce469794917c8de09e15eb",
    "bicycle/prefix/completed.json": "a96c2a87e03a7fc0ef9b16793fea0ea458158479f6b7f728a9a4cfeaa9bdb01b",
    "garden/prefix/completed.json": "14058830d2ebca0a6e51d851f0e6a0863f004c7a344453eb1a06119318e3c9d5",
}


def registration(plan):
    return {
        "protocol": j.PROTOCOL,
        "baseline": A0,
        "controls": OLD,
        "checkpoints": list(ENDS),
        "devices": {s: plan["jobs"][s]["device"] for s in A0},
        "runtime": plan["runtime"],
        "sources": {
            p.name: sha256(p)
            for p in [SCRIPT, Path(engine.__file__), k.SCRIPT, j.SCRIPT, Path(j.png.__file__)]
        },
    }


def verify(training):
    if sha256(j.ROOT / "protocol.json") != j.PROTOCOL:
        raise ValueError("Expected original Calypso quality protocol")
    plan = read_json(j.ROOT / "protocol.json")
    if j.quality.data.sources() != plan["sources"]:
        raise ValueError("Original quality sources changed")
    for path, h in OLD.items():
        if sha256(k.OUT / path) != h:
            raise ValueError(f"Stage 4K evidence changed at {path}")
    old = read_json(k.OUT / "registration.json")
    reg = registration(plan)
    if any(
        reg["sources"][p.name] != old["sources"][p.name]
        for p in (k.SCRIPT, j.SCRIPT, Path(j.png.__file__))
    ):
        raise ValueError("Replay or validation code changed")
    for scene, h in A0.items():
        job = plan["jobs"][scene]
        prefix = k.OUT / scene / "prefix"
        rec = read_json(prefix / "completed.json")
        baseline = j.ROOT / scene / "a0/completed.json"
        manifest = j.ROOT / "inputs/datasets" / f"{scene}.json"
        if (
            sha256(baseline) != h
            or sha256(manifest) != job["manifest"]
            or read_json(baseline)["identity"] != rec["identity"]
            or rec["identity"]["device"] != job["device"]
            or rec["updates"] != FORK
        ):
            raise ValueError(f"Wrong control or prefix for {scene}")
        if training:
            if (
                sha256(prefix / "fork.pt") != rec["checkpoint"]
                or read_json(prefix / "phases.json") != [-1] * FORK
            ):
                raise ValueError(f"Expected the 4K full-view fork for {scene}")
            data = Path(job["data"])
            inputs = read_json(manifest)
            if (
                Path(job["config"]).resolve() != e.CONFIG.resolve()
                or any(sha256(data / "sparse/0" / f) != h for f, h in inputs["prepared"].items())
                or any(sha256(data / "images" / v["name"]) != v["sha256"] for v in inputs["views"])
            ):
                raise ValueError(f"Training inputs changed for {scene}")
        print("Verified", scene, job["device"], "prefix seconds", rec["seconds"], flush=True)
    path = OUT / "registration.json"
    if path.exists():
        if read_json(path) != reg:
            raise ValueError("Stage 4L registration changed. Preserve the previous output.")
    elif training:
        write_json(path, reg)
    else:
        raise ValueError("No registered 4L run")
    return plan


def validate(rec, parent, previous, n):
    start = previous["updates"]
    if (
        rec["registration"] != sha256(OUT / "registration.json")
        or rec["identity"] != parent["identity"]
        or rec["arm"] != "steady"
        or rec["start"] != start
        or rec["updates"] != n
        or rec["previous"] != previous["checkpoint"]
        or rec["parent"] != parent["checkpoint"]
        or rec["prefix_seconds"] != parent["seconds"]
        or not previous["seconds"] < rec["seconds"] < math.inf
        or rec["full_updates"] != n - FORK
        or rec["shN_steps"] != n - FORK
        or rec["ema_partial"] != (n - FORK) % engine.INTERVAL
        or bool(rec["resume"]) != (n != ENDS[-1])
    ):
        raise ValueError("Wrong schedule, time or parent")
    hist = rec["growth"]
    if (
        [x["step"] for x in hist] != list(range(600, GROW_STOP, 100))
        or hist[-1]["after"] != rec["gaussians"]
        or (start > FORK and hist != previous["growth"])
    ):
        raise ValueError("Unexpected growth or changed population")
    if [p["step"] for p in rec["profile"]] != [i for i in range(GROW_STOP, n, 97) if i >= start]:
        raise ValueError("Missing CUDA timing evidence")
    left, clock = start, previous["seconds"]
    for b in rec["blocks"]:
        if (
            b["start"] != left
            or b["end"] != min(n, (left // 1000 + 1) * 1000)
            or not b["seconds"] > 0
            or not math.isclose(clock + b["seconds"], b["cumulative"], abs_tol=1e-6)
            or (b["end"] >= GROW_STOP and b["gaussians"] != rec["gaussians"])
        ):
            raise ValueError("Incorrect block time or population")
        left, clock = b["end"], b["cumulative"]
    if left != n or clock > rec["seconds"] + 1e-6:
        raise ValueError("Incomplete block ledger")


def status(scene):
    root = OUT / scene
    source = k.OUT / scene / "prefix"
    previous = parent = read_json(source / "completed.json")
    complete = []
    for n in ENDS:
        folder = root / str(n)
        seal = folder / "trained.sha256"
        if not seal.exists():
            if (folder / "complete.sha256").exists() or any(
                (root / str(i) / "trained.sha256").exists() for i in ENDS if i > n
            ):
                raise ValueError("Missing earlier training receipt")
            break
        if seal.read_text() != sha256(folder / "trained.json"):
            raise ValueError(f"Changed receipt {folder}")
        rec = read_json(folder / "trained.json")
        validate(rec, parent, previous, n)
        if sha256(folder / "final.pt") != rec["checkpoint"]:
            raise ValueError(f"Changed checkpoint {folder}")
        path = folder / "complete.sha256"
        if path.exists():
            completed = read_json(folder / "completed.json")
            if (
                path.read_text() != k.seal(folder)
                or not completed.pop("rows", None)
                or completed != rec
            ):
                raise ValueError(f"Changed scores {folder}")
            complete.append(n)
        previous, source = rec, folder
    if previous["updates"] != FORK:
        order = read_json(root / "camera_order.json")
        order_hash = hashlib.sha256(struct.pack("<30000q", *order)).hexdigest()
        if order_hash != parent["identity"]["order"] or read_json(
            root / "development_split.json"
        ) != a.split_for(scene):
            raise ValueError("Camera sequence or split changed")
        if previous["resume"] and sha256(source / "resume.pt") != previous["resume"]:
            raise ValueError("Resume state changed")
    return parent, previous, source, complete


def evaluate(r, folder, metrics):
    import torch

    rec = read_json(folder / "trained.json")
    rec["rows"] = e.evaluate(r, folder, rec)
    model = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    if model["step"] != rec["updates"] - 1 or model["near_plane"] != rec["identity"]["band"]:
        raise ValueError("Unexpected endpoint")
    for name, p in r.splats.items():
        p.data = model["splats"][name].to(r.device)
    del model
    replay = {}
    for mode in j.MODES:
        with TemporaryDirectory(dir=OUT) as tmp:
            replay[mode] = j.replay(r, folder, rec, mode, Path(tmp), metrics)
    write_json(folder / "replay.json", replay)
    write_json(folder / "completed.json", rec)
    (folder / "complete.sha256").write_text(k.seal(folder))


def worker(scene):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    root = OUT / scene
    root.mkdir(parents=True, exist_ok=True)
    parent, previous, source, done = status(scene)
    if done == list(ENDS):
        print("Verified completed", scene, flush=True)
        return
    plan = read_json(j.ROOT / "protocol.json")
    if registration(plan) != read_json(OUT / "registration.json"):
        raise ValueError("Worker source mismatch")
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong physical GPU")
    training = previous["updates"] < ENDS[-1]
    # gsplat can remove a live JIT lock on import. Serialize the first real
    # renderer call for every worker, including evaluation-only resumes.
    with (OUT / ".build.lock").open("a+b") as build:
        fcntl.flock(build, fcntl.LOCK_EX)
        r = a.runner(root, job, scene, "uniform")
        identity = {
            "scene": scene,
            "device": device,
            "torch": str(torch.__version__),
            "band": a.g.probe.fitting_band(r),
            "initial": a.s.fingerprint(r.splats),
            "order": r.camera_sha,
            "protocol": j.PROTOCOL,
        }
        if identity != parent["identity"] or r.arm != "fast":
            raise ValueError("Initialization, runtime or band changed")
        a.s.g.compute(r, r.trainset[r.order[0]], 0)
        r.splats.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    try:
        if training:
            r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
            engine.train(r, root, parent, sha256(OUT / "registration.json"), previous, source)
        # All fitting is finished before evaluating any development camera.
        metrics = j.scorer()
        for n in ENDS:
            if n not in done:
                evaluate(r, root / str(n), metrics)
    finally:
        r.writer.close()


def compare(scene, rec, scores, control, baseline):
    clip = rec["rows"]["clip"]
    sec = rec["seconds"]
    budget = baseline["seconds"] / 2
    screen = a.peak.h.screen(
        clip, baseline["rows"]["native"], baseline["rows"]["clip"], baseline["seconds"]
    )
    return dict(
        scene=scene,
        updates=rec["updates"],
        seconds=sec,
        prefix_seconds=rec["prefix_seconds"],
        suffix_seconds=sec - rec["prefix_seconds"],
        budget=budget,
        seconds_left=budget - sec,
        speedup=screen["speedup"],
        required_speedup=sec / budget,
        speed_pass=sec <= budget,
        quality_pass=screen["vs_a0"]["joint_win"] and screen["vs_clipped_a0"]["joint_win"],
        passed=screen["native_screen_pass"],
        **{
            "vs_" + mode + "_a0_" + m: clip[m] - baseline["rows"][mode][m]
            for mode in j.MODES
            for m in j.TOL
        },
        **{
            "vs_4k_" + p + m: scores[p + m] - float(control[p + m])
            for p in ("trainer_", "png_")
            for m in j.TOL
        },
    )


def summary(rows):
    if [(r["scene"], r["updates"]) for r in rows] != [(s, n) for s in A0 for n in ENDS]:
        raise ValueError("Incomplete or duplicated comparisons")

    def both(key):
        return [n for n in ENDS if all(r[key] for r in rows if r["updates"] == n)]

    return {
        "quality_pass_both": both("quality_pass"),
        "speed_pass_both": both("speed_pass"),
        "strict_pass_both": both("passed"),
        "development_only": True,
        "historical_prefix_charged": True,
    }


def report():
    old_scores = a.stage.csv_rows(k.OUT / "scenes.csv")
    old_views = a.stage.csv_rows(k.OUT / "views.csv")
    scenes, views, rows, blocks, profile, telemetry = [], [], [], [], [], []
    for scene in A0:
        if status(scene)[-1] != list(ENDS):
            raise ValueError(f"Missing checkpoints for {scene}")
        ref = [
            r
            for r in old_views
            if r["scene"] == scene and r["arm"] == "full_prefix" and r["plane"] == "clip"
        ]
        (control,) = [
            r
            for r in old_scores
            if r["scene"] == scene and r["arm"] == "full_prefix" and r["plane"] == "clip"
        ]
        baseline = read_json(j.ROOT / scene / "a0/completed.json")
        for n in ENDS:
            folder = OUT / scene / str(n)
            rec = read_json(folder / "completed.json")
            for dest, key in [(blocks, "blocks"), (profile, "profile"), (telemetry, "telemetry")]:
                dest.extend(dict(scene=scene, checkpoint_updates=n, **v) for v in rec[key])
            replay = read_json(folder / "replay.json")
            for mode in (*j.MODES, "raw_clip"):
                k.check_scores(folder, rec, mode, ref)
                if rec["rows"][mode]["gaussians"] != rec["gaussians"]:
                    raise ValueError("Wrong endpoint population")
                if mode == "raw_clip":
                    continue
                raw = a.stage.csv_rows(j.views(folder, mode, n))
                scores = k.paired(replay[mode], ref, raw)
                key = {"scene": scene, "updates": n, "plane": mode}
                views.extend({**key, **v} for v in replay[mode])
                scenes.append(
                    dict(
                        **key,
                        seconds=rec["seconds"],
                        device=rec["identity"]["device"],
                        peak_bytes=rec["peak_bytes"],
                        gaussians=rec["gaussians"],
                        checkpoint=rec["checkpoint"],
                        views=len(raw),
                        **scores,
                    )
                )
                if mode == "clip":
                    rows.append(compare(scene, rec, scores, control, baseline))
    result = summary(rows)
    tables = {
        "scenes": scenes,
        "views": views,
        "comparisons": rows,
        "blocks": blocks,
        "profile": profile,
        "telemetry": telemetry,
    }
    for name, values in tables.items():
        write_csv(OUT / (name + ".csv"), values)
    write_json(OUT / "summary.json", result)
    tmp = OUT / "review_4l.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("registration.json", "summary.json", *(name + ".csv" for name in tables)):
            z.write(OUT / name, name)
        z.write(j.ROOT / "protocol.json", "protocol.json")
        for name in OLD:
            z.write(k.OUT / name, "controls/4k/" + name)
        for scene in A0:
            name = scene + "/a0/completed.json"
            z.write(j.ROOT / name, "controls/" + name)
            for file in ("camera_order.json", "development_split.json"):
                z.write(OUT / scene / file, scene + "/" + file)
            for n in ENDS:
                folder = OUT / scene / str(n)
                for f in [
                    *k.evidence_files(folder),
                    folder / "trained.sha256",
                    folder / "complete.sha256",
                ]:
                    z.write(f, f.relative_to(OUT))
    tmp.replace(OUT / "review_4l.zip")
    for row in rows:
        print(
            row["scene"],
            row["updates"],
            "quality",
            row["quality_pass"],
            "speed",
            row["speed_pass"],
            f"{row['speedup']:.3f}x",
            flush=True,
        )
    print(result, OUT / "review_4l.zip", flush=True)
    return result


def launch(pair):
    (scene,), env = pair
    print(
        "Starting",
        scene,
        env["CUDA_VISIBLE_DEVICES"],
        env["OMP_NUM_THREADS"],
        "threads",
        flush=True,
    )
    run_logged(
        [sys.executable, "-u", str(SCRIPT), "--run", "--worker", scene], env, OUT / (scene + ".log")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", choices=A0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    a.stage.A06_ARCHIVE = j.ROOT / "inputs"
    if args.worker:
        if not args.run:
            parser.error("A worker requires --run")
        with lock(OUT / (args.worker + ".lock")):
            worker(args.worker)
        return
    with lock(OUT / ".lock"):
        plan = verify(args.run)
        if args.run:
            cpus = j.quality.cpus()
            args.use_current_python = True
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4l", [None], cpus)
            env["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache/a07_4l_extensions")
            env["NUM_CHANNELS"] = "3,4"
            os.environ.update({key: v for key, v in env.items() if os.environ.get(key) != v})
            import pycolmap
            import torch

            runtime = {
                "torch": str(torch.__version__),
                "pycolmap": pycolmap.__version__,
                "cpus": cpus,
                "fused_ssim": importlib.util.find_spec("fused_ssim") is not None,
            }
            if runtime != plan["runtime"]:
                raise ValueError(
                    f"Expected original Calypso runtime {plan['runtime']}, got {runtime}"
                )
            devices = {
                str(torch.cuda.get_device_properties(i).uuid)
                for i in range(torch.cuda.device_count())
            }
            pairs = list(j.assign({s: plan["jobs"][s] for s in A0}, devices, env, cpus))
            j.prepare_scorer()
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(launch, pairs))
        report()


if __name__ == "__main__":
    main()
