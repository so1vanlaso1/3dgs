"""Stage 4P. A paired development screen from verified Stage 4O shared states."""

import argparse
import importlib.util
import math
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import quality_4p_engine as engine
import run_quality_4o as prior
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4o import A0, a, j, k, l, m

OUT = REPO / "results/a07_4p"
SCRIPT = Path(__file__).resolve()
OLD = {
    "registration.json": "1b4a41702c62cbeab116f04b87a64efe780a5b9ee4fcdb8930ef9d5fe41ae2bd",
    "comparisons.csv": "1868a8bc0af357508430b33bb400027c51f1c02b56ab7d8ff8b6bbebfcc7852c",
    "scenes.csv": "36bf2bb36d823de244dece3fc8e98f19b5bb6e602ffffa9ce9c6f26b000134a2",
    "views.csv": "78a5e4e160161402edb16046e3393ef41f5286929088a9f04d319434220baf47",
    "bicycle/shared/trained.json": "fee7fb1499b22ec2e35665bbd971cd306b926a7849086f7f7e9a840c83648dc3",
    "garden/shared/trained.json": "7c237745343a264451a2b5074d44423d7768728bde663304009e6d92724bf01c",
}


def designs():
    reference = a.stage.csv_rows(prior.OUT / "comparisons.csv")
    result = {}
    for scene in A0:
        (row,) = [x for x in reference if x["scene"] == scene and x["arm"] == "plain"]
        result[scene] = engine.design(
            *(float(row[k]) for k in ("budget", "seconds", "prefix_seconds"))
        )
    return result


def registration(plan):
    arms = designs()
    return {
        "stage": "4P",
        "protocol": j.PROTOCOL,
        "previous": OLD,
        "baseline": A0,
        "sources": {p.name: sha256(p) for p in (SCRIPT, Path(engine.__file__))},
        "devices": {s: plan["jobs"][s]["device"] for s in A0},
        "order": {s: list(arms[s] if s == "bicycle" else reversed(arms[s])) for s in A0},
        "arms": arms,
        "weights": j.WEIGHTS[engine.WEIGHT_FILE],
        "strict": "Same arm must win all three trainer metrics vs both 30K A0 planes at >=2x on each scene",
    }


def verify(run):
    for name, h in OLD.items():
        path = prior.OUT / name
        if not path.is_file() or sha256(path) != h:
            raise ValueError(f"Keep original 4O evidence at {path}")
    plan = prior.verify(run)
    reg = registration(plan)
    path = OUT / "registration.json"
    if run:
        for s in A0:
            prior.check_shared(prior.OUT / s)
        if not path.exists():
            write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("4P registration changed. Preserve previous results.")
    return plan


def status(folder, shared, cfg):
    seal = folder / "complete.sha256"
    if not (folder / "trained.sha256").exists():
        if seal.exists():
            raise ValueError("Missing training receipt")
        return None, False
    rec = m.receipt(folder)
    calls = (cfg["end"] - engine.FEATURE_START) // 2 if cfg["features"] != "off" else 0
    conflict = rec["conflict_fraction"]
    if (
        rec["registration"] != sha256(OUT / "registration.json")
        or rec["arm"] != folder.name
        or rec["config"] != cfg
        or rec["start"] != engine.START
        or rec["updates"] != cfg["end"]
        or rec["checkpoint"] != sha256(folder / "final.pt")
        or rec["identity"] != shared["identity"]
        or rec["gaussians"] != shared["gaussians"]
        or rec["parent"] != shared["checkpoint"]
        or rec["ema_parent"] != shared["ema"]
        or rec["prefix_seconds"] != shared["seconds"]
        or rec["feature_calls"] != calls
        or (calls and not 0 <= conflict <= 1)
        or (not calls and conflict is not None)
        or rec["clocks"] != engine.expected(cfg)
        or not 0 <= rec["prep"] < math.inf
        or not 0 <= rec["finish"] < math.inf
        or not math.isclose(rec["seconds"], rec["blocks"][-1]["cumulative"] + rec["finish"])
    ):
        raise ValueError(f"Invalid training receipt at {folder}")
    prior.prior.check_blocks(rec, engine.START, shared["seconds"] + rec["prep"])
    if seal.exists():
        complete = read_json(folder / "completed.json")
        if seal.read_text() != k.seal(folder) or not complete.pop("rows", None) or complete != rec:
            raise ValueError(f"Changed scores at {folder}")
    return rec, seal.exists()


def worker(scene):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = read_json(j.ROOT / "protocol.json")
    reg = read_json(OUT / "registration.json")
    if reg != registration(plan) or prior.registration(plan) != read_json(
        prior.OUT / "registration.json"
    ):
        raise ValueError("Worker sources changed")
    parent = prior.OUT / scene
    shared = prior.check_shared(parent)
    root = OUT / scene
    root.mkdir(parents=True, exist_ok=True)
    order = reg["order"][scene]
    arms = reg["arms"][scene]
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if job["device"] != device:
        raise ValueError("Wrong GPU")
    pending = [arm for arm in order if not status(root / arm, shared, arms[arm])[1]]
    if not pending:
        return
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
        if identity != shared["identity"] or r.arm != "fast":
            raise ValueError("Changed initialization, device or fitting sequence")
        a.s.g.compute(r, r.trainset[r.order[0]], 0)
        r.splats.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    try:
        cache = None
        h = sha256(OUT / "registration.json")
        for arm in pending:
            if status(root / arm, shared, arms[arm])[0] is None:
                if cache is None:
                    r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                    cache, _ = engine.o.cache_views(r)
                print("Training", scene, arm, arms[arm], flush=True)
                engine.train(r, parent, root / arm, shared, arm, arms[arm], h, cache)
        del cache
        metrics = j.scorer()
        for arm in pending:
            rec, done = status(root / arm, shared, arms[arm])
            if not rec:
                raise ValueError(f"Missing {arm}")
            if not done:
                print("Evaluating", scene, arm, flush=True)
                l.evaluate(r, root / arm, metrics)
    finally:
        r.writer.close()


def summary(rows, arms):
    if [(r["scene"], r["arm"]) for r in rows] != [(s, t) for s in A0 for t in arms]:
        raise ValueError("Incomplete, reordered or duplicate comparisons")

    def both(key):
        return [t for t in arms if all(r[key] for r in rows if r["arm"] == t)]

    return {
        "development_only": True,
        "historical_a0": True,
        "historical_prefix_charged": True,
        "speed_pass_both": both("speed_pass"),
        "quality_pass_both": both("quality_pass"),
        "strict_pass_both": both("passed"),
    }


def report():
    arms = designs()
    tables = {
        key: [] for key in ("comparisons", "scenes", "views", "blocks", "telemetry", "effects")
    }
    files = []
    for s in A0:
        root = OUT / s
        parent = prior.OUT / s
        shared = prior.check_shared(parent)
        baseline = read_json(j.ROOT / s / "a0/completed.json")
        for name in ("camera_order.json", "development_split.json"):
            if read_json(root / name) != read_json(parent / name):
                raise ValueError(f"Changed camera metadata {s}")
            files.append(root / name)

        def ref(name, scene=s):
            return [
                r
                for r in a.stage.csv_rows(prior.OUT / (name + ".csv"))
                if r["scene"] == scene and r["arm"] == "plain" and r["plane"] == "clip"
            ]

        views = ref("views")
        (reference,) = ref("scenes")
        records = {}
        for arm, cfg in arms[s].items():
            folder = root / arm
            if not status(folder, shared, cfg)[1]:
                raise ValueError(f"Missing scores for {folder}")
            rec = read_json(folder / "completed.json")
            files.extend(
                [*k.evidence_files(folder), folder / "trained.sha256", folder / "complete.sha256"]
            )
            replay = read_json(folder / "replay.json")
            for mode in (*j.MODES, "raw_clip"):
                k.check_scores(folder, rec, mode, views)
                if rec["rows"][mode]["gaussians"] != shared["gaussians"]:
                    raise ValueError("Wrong population")
                raw = a.stage.csv_rows(j.views(folder, mode, rec["updates"]))
                if not math.isclose(
                    mean(float(x["lpips_alex"]) for x in raw),
                    rec["rows"][mode]["lpips_alex"],
                    abs_tol=1e-7,
                ):
                    raise ValueError("AlexNet diagnostic changed")
                if mode == "raw_clip":
                    continue
                key = {"scene": s, "arm": arm, "updates": rec["updates"], "plane": mode}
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
                    records[arm] = rec, scores, replay[mode]
            for name in ("blocks", "telemetry"):
                tables[name].extend(dict(scene=s, arm=arm, **x) for x in rec[name])
        for arm, (rec, scores, per_view) in records.items():
            control = arms[s][arm]["control"]
            ref_rec, _, ref_views = records[control]
            row = l.compare(s, rec, scores, reference, baseline)
            clip = rec["rows"]["clip"]
            rows = {key.replace("vs_4k_", "vs_4o_plain_"): v for key, v in row.items()}
            tables["comparisons"].append(
                dict(
                    **rows,
                    arm=arm,
                    control=control,
                    feature_calls=rec["feature_calls"],
                    conflict_fraction=rec["conflict_fraction"],
                    vs_control_seconds=rec["seconds"] - ref_rec["seconds"],
                    alex_vs_clip_a0=clip["lpips_alex"] - baseline["rows"]["clip"]["lpips_alex"],
                    alex_vs_control=clip["lpips_alex"] - ref_rec["rows"]["clip"]["lpips_alex"],
                    **{
                        "vs_control_" + key: clip[key] - ref_rec["rows"]["clip"][key]
                        for key in j.TOL
                    },
                    **{
                        "ema_minus_raw_" + key: clip[key] - rec["rows"]["raw_clip"][key]
                        for key in j.TOL
                    },
                )
            )
            for x, y in zip(per_view, ref_views, strict=True):
                tables["effects"].append(
                    dict(
                        scene=s,
                        arm=arm,
                        control=control,
                        view=x["view"],
                        **{
                            p + key: x[p + key] - y[p + key]
                            for p in ("trainer_", "png_")
                            for key in j.TOL
                        },
                    )
                )
    result = summary(tables["comparisons"], arms["bicycle"])
    for name, rows in tables.items():
        write_csv(OUT / (name + ".csv"), rows)
    write_json(OUT / "summary.json", result)
    tmp = OUT / "review_4p.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("registration.json", "summary.json", *(n + ".csv" for n in tables)):
            z.write(OUT / name, name)
        for p in files:
            z.write(p, p.relative_to(OUT))
        z.write(j.ROOT / "protocol.json", "protocol.json")
        for name in OLD:
            z.write(prior.OUT / name, "controls/4o/" + name)
        for s in A0:
            z.write(j.ROOT / s / "a0/completed.json", f"controls/{s}/a0/completed.json")
            z.write(
                prior.OUT / s / "shared/trained.sha256", f"controls/4o/{s}/shared/trained.sha256"
            )
    tmp.replace(OUT / "review_4p.zip")
    for row in tables["comparisons"]:
        print(
            row["scene"],
            row["arm"],
            f"{row['speedup']:.3f}x",
            "clip deltas",
            [round(row["vs_clip_a0_" + key], 6) for key in j.TOL],
            "pass",
            row["passed"],
            flush=True,
        )
    print(result, OUT / "review_4p.zip", flush=True)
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
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4p", [None], cpus)
            env["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache/a07_4p_extensions")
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
