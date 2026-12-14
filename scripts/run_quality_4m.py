"""A07 Stage 4M. Paired reset experiment and separate frozen-state GPU benchmarks."""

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

import quality_4m_bench as bench
import quality_4m_engine as m
import run_quality_4l as l
from quality_4m_engine import ARMS, ENDS, FORK, START, a
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4l import A0, j, k

OUT = REPO / "results/a07_4m"
SCRIPT = Path(__file__).resolve()
REG4L = "c2f6db00abfba74a611555904bfeea267a54a620a03f8f141d8173204ce078df"


def registration(plan):
    return {
        "stage": "4M",
        "previous": REG4L,
        "states": {s: {str(n): h for n, h in states.items()} for s, states in bench.STATES.items()},
        "treatments": {s: list(ARMS if s == "bicycle" else reversed(ARMS)) for s in A0},
        "devices": {s: plan["jobs"][s]["device"] for s in A0},
        "endpoints": list(ENDS),
        "lags": list(m.HORIZONS),
        "pairs": bench.PAIRS,
        "limits": bench.LIMITS,
        "sources": {
            p.name: sha256(p)
            for p in (
                SCRIPT,
                Path(m.__file__),
                Path(bench.__file__),
                SCRIPT.with_name("quality_4m_triton.py"),
            )
        },
    }


def verify(run):
    if sha256(l.OUT / "registration.json") != REG4L:
        raise ValueError("Expected original 4L registration")
    plan = l.verify(run)
    path = OUT / "registration.json"
    reg = registration(plan)
    if run:
        for s, states in bench.STATES.items():
            for n, h in states.items():
                src = l.OUT / s / str(n) / "resume.pt"
                if not src.is_file() or sha256(src) != h:
                    raise ValueError(f"Keep the original Stage 4L state at {src}")
    if path.exists():
        if read_json(path) != reg:
            raise ValueError("Registration changed. Preserve the prior 4M results.")
    elif run:
        write_json(path, reg)
    else:
        raise ValueError("No registered Stage 4M run")
    return plan


def check_shared(root, parent):
    folder = root / "shared"
    shared = m.receipt(folder)
    order = read_json(root / "camera_order.json")
    scene = root.name
    split = read_json(root / "development_split.json")
    if (
        hashlib.sha256(struct.pack("<30000q", *order)).hexdigest() != parent["identity"]["order"]
        or split != a.split_for(scene)
        or shared["registration"] != sha256(OUT / "registration.json")
        or shared["parent"] != parent["checkpoint"]
        or shared["identity"] != parent["identity"]
        or shared["updates"] != START
        or not parent["seconds"] < shared["seconds"] < math.inf
        or shared["checkpoint"] != sha256(folder / "fork.pt")
        or [x["step"] for x in shared["growth"]] != list(range(600, START, 100))
        or len(shared["probes"]) != 32
        or any(x["camera"] not in split["train"] for x in shared["probes"])
    ):
        raise ValueError("Wrong shared fork, schedule or fitting split")
    return shared


def status(root, arm, parent, shared):
    prev = shared
    done = []
    for n in ENDS:
        folder = root / arm / str(n)
        if not (folder / "trained.sha256").exists():
            if (folder / "complete.sha256").exists() or any(
                (root / arm / str(i) / "trained.sha256").exists() for i in ENDS if i > n
            ):
                raise ValueError("Missing earlier training record")
            break
        rec = m.receipt(folder)
        hist = rec["growth"]
        survival = rec["survival"]
        first = prev["updates"] == START
        if (
            rec["arm"] != arm
            or rec["updates"] != n
            or rec["start"] != prev["updates"]
            or rec["registration"] != shared["registration"]
            or rec["identity"] != parent["identity"]
            or rec["previous"] != prev["checkpoint"]
            or rec["parent"] != shared["checkpoint"]
            or rec["prefix_seconds"] != parent["seconds"]
            or not prev["seconds"] < rec["seconds"] < math.inf
            or rec["resets"] != ([3000, 6000, FORK] if arm == "reset" else [3000, 6000])
            or rec["full_updates"] != n - FORK
            or rec["shN_steps"] != n - FORK
            or rec["ema_partial"] != (n - FORK) % m.l.INTERVAL
            or [x["step"] for x in hist] != list(range(600, m.GROW_STOP, 100))
            or hist[: len(prev["growth"])] != prev["growth"]
            or hist[-1]["after"] != rec["gaussians"]
            or any(
                x["before"] + x["added"] - x["pruned"] - x["recycled"] != x["after"] for x in hist
            )
            or not 0 <= survival["surviving"] <= survival["created"]
            or survival["retained"] + survival["surviving"] != rec["gaussians"]
            or bool(rec["resume"]) != (n != ENDS[-1])
            or rec["checkpoint"] != sha256(folder / "final.pt")
        ):
            raise ValueError(f"Training evidence changed at {folder}")
        if first:
            m.recovery(shared["probes"], rec["probes"])
        elif rec["probes"] or survival != prev["survival"]:
            raise ValueError("Unexpected late edits")
        left, clock = prev["updates"], prev["seconds"]
        for b in rec["blocks"]:
            if (
                b["start"] != left
                or b["end"] != min(n, (left // 1000 + 1) * 1000)
                or not b["seconds"] > 0
                or not math.isclose(clock + b["seconds"], b["cumulative"])
                or b["gaussians"]
                != next(x["after"] for x in reversed(hist) if x["step"] < b["end"])
            ):
                raise ValueError("Invalid block clock or population")
            left, clock = b["end"], b["cumulative"]
        if left != n or clock > rec["seconds"] + 1e-6:
            raise ValueError("Incomplete blocks")
        seal = folder / "complete.sha256"
        if seal.exists():
            completed = read_json(folder / "completed.json")
            if (
                seal.read_text() != k.seal(folder)
                or not completed.pop("rows", None)
                or completed != rec
            ):
                raise ValueError("Changed evaluation")
            done.append(n)
        prev = rec
    if prev.get("resume") and prev["resume"] != sha256(
        root / arm / str(prev["updates"]) / "resume.pt"
    ):
        raise ValueError("Wrong resume state")
    return prev, done


def read_bench(root, n, parent):
    rec = m.receipt(root / "bench" / str(n))
    if (
        rec["registration"] != sha256(OUT / "registration.json")
        or rec["identity"] != parent["identity"]
        or rec["state"] != bench.STATES[root.name][n]
        or rec["updates"] != n
    ):
        raise ValueError("Wrong benchmark provenance")
    return rec, bench.summarize(rec["rows"], read_json(root / "camera_order.json"), n)


def worker(scene):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    root = OUT / scene
    root.mkdir(parents=True, exist_ok=True)
    source = k.OUT / scene / "prefix"
    parent = read_json(source / "completed.json")
    reg = sha256(OUT / "registration.json")
    plan = read_json(j.ROOT / "protocol.json")
    job = plan["jobs"][scene]
    if registration(plan) != read_json(OUT / "registration.json") or l.registration(
        plan
    ) != read_json(l.OUT / "registration.json"):
        raise ValueError("Worker sources changed")
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong GPU")
    arms = read_json(OUT / "registration.json")["treatments"][scene]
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
            raise ValueError("Wrong initialization, order or runtime")
        a.s.g.compute(r, r.trainset[r.order[0]], 0)
        r.splats.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    try:
        r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
        for n, h in bench.STATES[scene].items():
            folder = root / "bench" / str(n)
            if not (folder / "trained.sha256").exists():
                print("4M-B frozen benchmark", scene, n, flush=True)
                result = bench.benchmark(
                    r, l.OUT / scene / str(n) / "resume.pt", n, identity["band"]
                )
                m.seal(
                    folder, dict(identity=identity, registration=reg, state=h, updates=n, **result)
                )
            print("4M-B", scene, n, read_bench(root, n, parent)[1], flush=True)
        if not (root / "shared/trained.sha256").exists():
            if any((root / arm / str(ENDS[0]) / "trained.sha256").exists() for arm in arms):
                raise ValueError("Missing common fork")
            m.branch_point(r, root, source, parent, reg)
        shared = check_shared(root, parent)
        for arm in arms:
            prev, _ = status(root, arm, parent, shared)
            if prev["updates"] < ENDS[-1]:
                print("4M-A", scene, arm, "from", prev["updates"], flush=True)
                m.train(r, root, arm, parent, shared, prev)
        # No development feedback until both trajectories are complete.
        metrics = j.scorer()
        for arm in arms:
            prev, done = status(root, arm, parent, shared)
            if prev["updates"] != ENDS[-1]:
                raise ValueError("Incomplete training")
            for n in ENDS:
                if n not in done:
                    print("Evaluating", scene, arm, n, flush=True)
                    l.evaluate(r, root / arm / str(n), metrics)
    finally:
        r.writer.close()


def summary(rows, results):
    if [(x["scene"], x["arm"], x["updates"]) for x in rows] != [
        (s, t, n) for s in A0 for t in ARMS for n in ENDS
    ]:
        raise ValueError("Incomplete or duplicated comparisons")

    def both(metric):
        return [
            {"arm": t, "updates": n}
            for t in ARMS
            for n in ENDS
            if all(x[metric] for x in rows if x["arm"] == t and x["updates"] == n)
        ]

    by = {(r["scene"], r["updates"]): r for r in rows if r["arm"] == "reset"}

    def improves(n):
        row = by["bicycle", n]
        return row["vs_off_trainer_ssim"] > 0 and row["vs_off_trainer_lpips_vgg"] < 0

    return {
        "development_only": True,
        "historical_prefix_charged": True,
        "quality_pass_both": both("quality_pass"),
        "speed_pass_both": both("speed_pass"),
        "strict_pass_both": both("passed"),
        "bicycle_early_structural_gain": improves(ENDS[0]),
        "garden_30k_quality_preserved": by["garden", 30000]["quality_pass"],
        "reset_followup": improves(ENDS[0]) and by["garden", 30000]["quality_pass"],
        "benchmark_candidates": [
            v
            for v in sorted({x["variant"] for x in results})
            if {(x["scene"], x["updates"]) for x in results if x["variant"] == v and x["promising"]}
            == {(s, n) for s in A0 for n in bench.STATES[s]}
        ],
    }


def report():
    old_views = a.stage.csv_rows(k.OUT / "views.csv")
    old_scores = a.stage.csv_rows(k.OUT / "scenes.csv")
    tables = {
        key: []
        for key in (
            "scenes",
            "views",
            "comparisons",
            "recovery",
            "survival",
            "blocks",
            "telemetry",
            "benchmark",
            "samples",
        )
    }
    files = []
    for scene in A0:
        root = OUT / scene
        parent = read_json(k.OUT / scene / "prefix/completed.json")
        shared = check_shared(root, parent)
        files.extend(
            [
                root / "camera_order.json",
                root / "development_split.json",
                root / "shared/trained.json",
                root / "shared/trained.sha256",
            ]
        )
        for n in bench.STATES[scene]:
            rec, totals = read_bench(root, n, parent)
            for table, rows in [("benchmark", totals), ("samples", rec["rows"])]:
                tables[table].extend(dict(scene=scene, updates=n, **x) for x in rows)
            files.extend(root / "bench" / str(n) / f for f in ("trained.json", "trained.sha256"))
        baseline = read_json(j.ROOT / scene / "a0/completed.json")

        def reference(rows, scene=scene):
            return [
                r
                for r in rows
                if r["scene"] == scene and r["arm"] == "full_prefix" and r["plane"] == "clip"
            ]

        ref = reference(old_views)
        (control,) = reference(old_scores)
        off = {}
        for arm in ARMS:
            if status(root, arm, parent, shared)[1] != list(ENDS):
                raise ValueError("Missing evaluations")
            for n in ENDS:
                folder = root / arm / str(n)
                files.extend(
                    [
                        *k.evidence_files(folder),
                        folder / "trained.sha256",
                        folder / "complete.sha256",
                    ]
                )
                key = {"scene": scene, "arm": arm, "updates": n}
                rec = read_json(folder / "completed.json")
                if n == ENDS[0]:
                    tables["recovery"].extend(
                        dict(**key, **x) for x in m.recovery(shared["probes"], rec["probes"])
                    )
                    h = [x for x in rec["growth"] if x["step"] > FORK]
                    tables["survival"].append(
                        dict(
                            **key,
                            **rec["survival"],
                            pruned_at_9100=h[0]["pruned"],
                            pruned=sum(x["pruned"] for x in h),
                            recycled=sum(x["recycled"] for x in h),
                        )
                    )
                for label in ("blocks", "telemetry"):
                    tables[label].extend(dict(**key, **x) for x in rec[label])
                replay = read_json(folder / "replay.json")
                for mode in (*j.MODES, "raw_clip"):
                    k.check_scores(folder, rec, mode, ref)
                    if rec["rows"][mode]["gaussians"] != rec["gaussians"]:
                        raise ValueError("Wrong population")
                    if mode == "raw_clip":
                        continue
                    raw = a.stage.csv_rows(j.views(folder, mode, n))
                    scores = k.paired(replay[mode], ref, raw)
                    tables["views"].extend(dict(**key, plane=mode, **x) for x in replay[mode])
                    tables["scenes"].append(
                        dict(
                            **key,
                            plane=mode,
                            seconds=rec["seconds"],
                            device=rec["identity"]["device"],
                            checkpoint=rec["checkpoint"],
                            peak_bytes=rec["peak_bytes"],
                            gaussians=rec["gaussians"],
                            views=len(raw),
                            **scores,
                        )
                    )
                    if mode == "clip":
                        contrast = l.compare(scene, rec, scores, control, baseline)
                        if arm == "off":
                            off[n] = (scores, rec)
                        other, prior = off[n]
                        contrast.update(arm=arm, vs_off_seconds=rec["seconds"] - prior["seconds"])
                        for metric in j.TOL:
                            contrast["vs_off_trainer_" + metric] = (
                                rec["rows"]["clip"][metric] - prior["rows"]["clip"][metric]
                            )
                            contrast["vs_off_png_" + metric] = (
                                scores["png_" + metric] - other["png_" + metric]
                            )
                        tables["comparisons"].append(contrast)
    result = summary(tables["comparisons"], tables["benchmark"])
    for name, rows in tables.items():
        write_csv(OUT / (name + ".csv"), rows)
    write_json(OUT / "summary.json", result)
    tmp = OUT / "review_4m.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("registration.json", "summary.json", *(t + ".csv" for t in tables)):
            z.write(OUT / name, name)
        for path in files:
            z.write(path, path.relative_to(OUT))
        z.write(j.ROOT / "protocol.json", "protocol.json")
        z.write(l.OUT / "registration.json", "controls/4l/registration.json")
        for name in l.OLD:
            z.write(k.OUT / name, "controls/4k/" + name)
        for s in A0:
            z.write(j.ROOT / s / "a0/completed.json", f"controls/{s}/a0/completed.json")
    tmp.replace(OUT / "review_4m.zip")
    print(result, OUT / "review_4m.zip", flush=True)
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
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4m", [None], cpus)
            env["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache/a07_4m_extensions")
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
