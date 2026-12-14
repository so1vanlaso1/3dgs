"""Stage 4N. Fresh time through 12K, then three paired fixed-topology tails."""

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
from time import perf_counter

import quality_4n_engine as engine
import run_quality_4m as prior
from quality_4n_engine import ARMS, END, START, a, bench, m
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4m import A0, j, k, l

OUT = REPO / "results/a07_4n"
SCRIPT = Path(__file__).resolve()
OLD = {
    "registration.json": "e96d2d2584057b0537a3171e2ebfdbb5bd12b983a5414149e863ed07d4e4fcde",
    "benchmark.csv": "faa201b9c3caed4b0fca326abcb4d9c95ffb168ed9b1ba27f50fa6e815c9cc52",
}
LIMITS = {"psnr": 0.05, "ssim": 0.0005, "lpips_vgg": 0.0005}


def registration(plan):
    return {
        "stage": "4N",
        "protocol": j.PROTOCOL,
        "previous": OLD,
        "sources": {p.name: sha256(p) for p in (SCRIPT, Path(engine.__file__))},
        "devices": {s: plan["jobs"][s]["device"] for s in A0},
        "order": {s: list(ARMS if s == "bicycle" else reversed(ARMS)) for s in A0},
        "start": START,
        "end": END,
        "guardrails": LIMITS,
        "min_ratio": 1.1,
        "min_wins": 6,
    }


def verify(run):
    if any(sha256(prior.OUT / name) != h for name, h in OLD.items()):
        raise ValueError("Keep original Stage 4M registration and benchmark")
    plan = prior.verify(False)
    if run:
        for s in A0:
            job = plan["jobs"][s]
            data = Path(job["data"])
            inputs = read_json(j.ROOT / "inputs/datasets" / f"{s}.json")
            if (
                Path(job["config"]).resolve() != engine.e.CONFIG.resolve()
                or any(sha256(data / "sparse/0" / f) != h for f, h in inputs["prepared"].items())
                or any(sha256(data / "images" / v["name"]) != v["sha256"] for v in inputs["views"])
            ):
                raise ValueError(f"Changed inputs for {s}")
    path = OUT / "registration.json"
    if not path.exists() and run:
        write_json(path, registration(plan))
    if read_json(path) != registration(plan):
        raise ValueError("4N registration changed. Preserve previous results.")
    return plan


def check_blocks(rec, start, clock):
    for b in rec["blocks"]:
        if (
            b["start"] != start
            or b["end"] != min(rec["updates"], start + 1000)
            or not 0 < b["seconds"] < math.inf
            or not math.isclose(clock + b["seconds"], b["cumulative"])
            or (b["end"] >= START and b["gaussians"] != rec["gaussians"])
        ):
            raise ValueError("Bad training block")
        start, clock = b["end"], b["cumulative"]
    if start != rec["updates"] or not clock - 1e-6 <= rec["seconds"] < math.inf:
        raise ValueError("Incomplete training clock")


def check_shared(root):
    folder = root / "shared"
    rec = m.receipt(folder)
    ident = read_json(j.ROOT / root.name / "a0/completed.json")["identity"]
    order = read_json(root / "camera_order.json")
    history = rec["growth"]
    if (
        rec["identity"] != ident
        or rec["updates"] != START
        or rec["resets"] != [3000, 6000]
        or rec["registration"] != sha256(OUT / "registration.json")
        or hashlib.sha256(struct.pack("<30000q", *order)).hexdigest() != ident["order"]
        or read_json(root / "development_split.json") != a.split_for(root.name)
        or rec["checkpoint"] != sha256(folder / "fork.pt")
        or rec["ema"] != sha256(folder / "ema.pt")
        or [x["step"] for x in history] != list(range(600, START, 100))
        or history[-1]["after"] != rec["gaussians"]
        or rec["setup"] < 0
        or set(rec["clocks"]) != set(bench.GROUPS)
        or any(
            x["before"] + x["added"] - x["pruned"] - x["recycled"] != x["after"] for x in history
        )
    ):
        raise ValueError(f"Invalid shared prefix {folder}")
    check_blocks(rec, 0, rec["setup"])
    return rec


def status(root, arm, shared):
    folder = root / arm
    seal = folder / "complete.sha256"
    if not (folder / "trained.sha256").exists():
        if seal.exists():
            raise ValueError("Missing training receipt")
        return None, False
    rec = m.receipt(folder)
    order = read_json(root / "camera_order.json")
    checks = rec["preflight"]
    if (
        rec["arm"] != arm
        or rec["updates"] != END
        or rec["start"] != START
        or any(rec[key] != shared[key] for key in ("identity", "registration", "gaussians"))
        or rec["parent"] != shared["checkpoint"]
        or rec["ema_parent"] != shared["ema"]
        or rec["prefix_seconds"] != shared["seconds"]
        or rec["checkpoint"] != sha256(folder / "final.pt")
        or rec["clocks"] != {k: t + END - START for k, t in shared["clocks"].items()}
        or rec["position_sum"] != sum(engine.position(arm, i) for i in range(START, END))
        or [(x["step"], x["camera"]) for x in checks]
        != [(i, order[i]) for i in range(START, START + bench.PAIRS)]
        or any(
            not 0 <= x[k] <= bench.LIMITS[k]
            for x in checks
            for k in ("moment_rel", "parameter_abs")
        )
    ):
        raise ValueError(f"Wrong tail, preflight or schedule at {folder}")
    check_blocks(rec, START, shared["seconds"])
    if seal.exists():
        completed = read_json(folder / "completed.json")
        if (
            seal.read_text() != k.seal(folder)
            or not completed.pop("rows", None)
            or completed != rec
        ):
            raise ValueError("Changed evaluation")
    return rec, seal.exists()


def worker(scene):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    root = OUT / scene
    root.mkdir(parents=True, exist_ok=True)
    plan = read_json(j.ROOT / "protocol.json")
    reg = read_json(OUT / "registration.json")
    if reg != registration(plan) or prior.registration(plan) != read_json(
        prior.OUT / "registration.json"
    ):
        raise ValueError("Changed worker sources")
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong GPU")
    if (root / "shared/trained.sha256").exists():
        check_shared(root)
    elif any((root / arm / "trained.sha256").exists() for arm in ARMS):
        raise ValueError("Missing 12K prefix")
    with (OUT / ".build.lock").open("a+b") as build:
        fcntl.flock(build, fcntl.LOCK_EX)
        r = a.runner(root, job, scene, "uniform")
        tic = perf_counter()
        band = a.g.probe.fitting_band(r)
        setup = perf_counter() - tic
        identity = {
            "scene": scene,
            "device": device,
            "torch": str(torch.__version__),
            "band": band,
            "initial": a.s.fingerprint(r.splats),
            "order": r.camera_sha,
            "protocol": j.PROTOCOL,
        }
        if (
            identity != read_json(j.ROOT / scene / "a0/completed.json")["identity"]
            or r.arm != "fast"
        ):
            raise ValueError("Initialization or camera sequence changed")
        a.s.g.compute(r, r.trainset[r.order[0]], 0)
        r.splats.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    try:
        if not (root / "shared/trained.sha256").exists():
            r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
            engine.prefix(r, root, identity, sha256(OUT / "registration.json"), setup)
        else:
            shared = check_shared(root)
            if any(status(root, arm, shared)[0] is None for arm in ARMS):
                r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
        shared = check_shared(root)
        errors = None
        for arm in reg["order"][scene]:
            if status(root, arm, shared)[0] is None:
                if errors is None:
                    errors = engine.preflight(r, root, shared)
                print(scene, arm, flush=True)
                engine.train(r, root, arm, shared, errors)
        metrics = j.scorer()
        for arm in ARMS:
            if not status(root, arm, shared)[1]:
                l.evaluate(r, root / arm, metrics)
    finally:
        r.writer.close()


def summary(rows):
    if [(x["scene"], x["arm"]) for x in rows] != [(s, t) for s in A0 for t in ARMS]:
        raise ValueError("Incomplete comparisons")

    def both(key):
        return [t for t in ARMS if all(x[key] for x in rows if x["arm"] == t)]

    def every(arm, key):
        return all(x[key] for x in rows if x["arm"] == arm)

    return {
        "development_only": True,
        "historical_a0": True,
        "quality_pass_both": both("quality_pass"),
        "speed_pass_both": both("speed_pass"),
        "strict_pass_both": both("passed"),
        "optimizer_followup": every("triton", "optimizer_ok"),
        "position_followup": every("position", "position_ok"),
    }


def compare(scene, records, reference, baseline):
    rows = []
    for arm in ARMS:
        rec, scores = records[arm]
        other = "triton" if arm == "position" else "fused"
        control, c_scores = records[other]
        row = l.compare(scene, rec, scores, reference, baseline)
        ratio = (control["seconds"] - control["prefix_seconds"]) / row["suffix_seconds"]
        wins = sum(
            b["seconds"] < c["seconds"]
            for b, c in zip(rec["blocks"], control["blocks"], strict=True)
        )
        diff = {
            key: scores[key] - c_scores[key]
            for p in ("trainer_", "png_")
            for k in LIMITS
            for key in [p + k]
        }
        safe = all(
            diff["trainer_" + k] * (-1 if k == "lpips_vgg" else 1) >= -v for k, v in LIMITS.items()
        )
        improves = (
            diff["trainer_ssim"] > 0
            and diff["trainer_lpips_vgg"] < 0
            and diff["trainer_psnr"] >= -LIMITS["psnr"]
        )
        rows.append(
            dict(
                **row,
                arm=arm,
                control=other,
                tail_speedup=ratio,
                block_wins=wins,
                optimizer_ok=arm == "triton" and safe and wins >= 6 and ratio >= 1.1,
                position_ok=arm == "position" and improves,
                **{"delta_" + k: v for k, v in diff.items()},
            )
        )
    return rows


def report():
    tables = {k: [] for k in ("comparisons", "scenes", "views", "blocks", "telemetry", "preflight")}
    files = []
    for s in A0:
        root = OUT / s
        shared = check_shared(root)
        baseline = read_json(j.ROOT / s / "a0/completed.json")

        def ref(name, scene=s):
            return [
                x
                for x in a.stage.csv_rows(k.OUT / (name + ".csv"))
                if x["scene"] == scene and x["arm"] == "full_prefix" and x["plane"] == "clip"
            ]

        views = ref("views")
        (reference,) = ref("scenes")
        files.extend(
            root / p
            for p in (
                "camera_order.json",
                "development_split.json",
                "shared/trained.json",
                "shared/trained.sha256",
            )
        )
        records = {}
        for arm in ("shared", *ARMS):
            folder = root / arm
            rec = shared
            if arm != "shared":
                if not status(root, arm, shared)[1]:
                    raise ValueError(f"Missing completed scores at {folder}")
                rec = read_json(folder / "completed.json")
                files.extend(
                    [
                        *k.evidence_files(folder),
                        folder / "trained.sha256",
                        folder / "complete.sha256",
                    ]
                )
                replay = read_json(folder / "replay.json")
                for mode in (*j.MODES, "raw_clip"):
                    k.check_scores(folder, rec, mode, views)
                    if rec["rows"][mode]["gaussians"] != rec["gaussians"]:
                        raise ValueError("Wrong population")
                    if mode == "raw_clip":
                        continue
                    key = {"scene": s, "arm": arm, "updates": END, "plane": mode}
                    raw = a.stage.csv_rows(j.views(folder, mode, END))
                    scores = k.paired(replay[mode], views, raw)
                    tables["views"].extend(dict(**key, **x) for x in replay[mode])
                    tables["scenes"].append(
                        dict(
                            **key,
                            seconds=rec["seconds"],
                            gaussians=rec["gaussians"],
                            device=rec["identity"]["device"],
                            checkpoint=rec["checkpoint"],
                            peak_bytes=rec["peak_bytes"],
                            views=len(raw),
                            **scores,
                        )
                    )
                    if mode == "clip":
                        records[arm] = (rec, scores)
            for name in ("blocks", "telemetry", "preflight"):
                tables[name].extend(dict(scene=s, arm=arm, **x) for x in rec.get(name, []))
        tables["comparisons"].extend(compare(s, records, reference, baseline))
    result = summary(tables["comparisons"])
    for name, rows in tables.items():
        write_csv(OUT / (name + ".csv"), rows)
    write_json(OUT / "summary.json", result)
    tmp = OUT / "review_4n.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("registration.json", "summary.json", *(n + ".csv" for n in tables)):
            z.write(OUT / name, name)
        for path in files:
            z.write(path, path.relative_to(OUT))
        z.write(j.ROOT / "protocol.json", "protocol.json")
        for name in OLD:
            z.write(prior.OUT / name, "controls/4m/" + name)
        z.write(l.OUT / "registration.json", "controls/4l/registration.json")
        for name in l.OLD:
            z.write(k.OUT / name, "controls/4k/" + name)
        for s in A0:
            z.write(j.ROOT / s / "a0/completed.json", f"controls/{s}/a0/completed.json")
    tmp.replace(OUT / "review_4n.zip")
    print(result, OUT / "review_4n.zip", flush=True)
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
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4n", [None], cpus)
            env["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache/a07_4n_extensions")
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
