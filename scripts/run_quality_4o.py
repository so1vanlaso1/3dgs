"""Stage 4O. Early Triton, paired structural supervision and a matched-update A0 diagnostic."""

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

import quality_4o_engine as engine
import run_quality_4n as prior
from quality_4o_engine import ARMS, END, START, a, bench, m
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

OUT = REPO / "results/a07_4o"
SCRIPT = Path(__file__).resolve()
OLD = {
    "registration.json": "a95b87255b8b322ddd55c9ae342645a9cb69a7c3dc1ebdadaa46274c6cfca8d5",
    "comparisons.csv": "19e0a3a1a2577c4a679b239519d6ea82a9bbfe6cff34848f95684faa5addb445",
    "views.csv": "24fc99e7f47e4053c9593dde0fc43dbd17dcf281a650030b2c884f371a6da598",
    "scenes.csv": "aa4aec00b08038be7d1b61bdf3875294c2adc90bb9f7e633f759825002eb5ed3",
}


def registration(plan):
    return {
        "stage": "4O",
        "protocol": j.PROTOCOL,
        "previous": OLD,
        "baseline": A0,
        "sources": {p.name: sha256(p) for p in (SCRIPT, Path(engine.__file__))},
        "devices": {s: plan["jobs"][s]["device"] for s in A0},
        "order": {s: list(ARMS if s == "bicycle" else reversed(ARMS)) for s in A0},
        "start": START,
        "end": END,
        "ssim": engine.WEIGHTS,
        "checks": list(engine.CHECKS),
        "strict": "historical A0 native and clip, all three metrics and at least 2x per scene",
    }


def verify(run):
    if any(sha256(prior.OUT / name) != h for name, h in OLD.items()):
        raise ValueError("Keep original Stage 4N registration and tables")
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
        raise ValueError("4O registration changed. Preserve previous results.")
    return plan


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
        or not 0 <= rec["transfer"] <= rec["setup"] < math.inf
        or [(x["step"], x["camera"]) for x in rec["checks"]]
        != [(i, order[i]) for i in engine.CHECKS]
        or any(
            not 0 <= x[key] <= bench.LIMITS[key]
            for x in rec["checks"]
            for key in ("parameter_abs", "moment_rel")
        )
        or set(rec["clocks"].values()) != {START}
        or set(rec["clocks"]) != set(bench.GROUPS)
        or any(
            x["before"] + x["added"] - x["pruned"] - x["recycled"] != x["after"] for x in history
        )
    ):
        raise ValueError(f"Invalid shared prefix {folder}")
    prior.check_blocks(rec, 0, rec["setup"])
    return rec


def status(root, arm, shared=None):
    folder = root / arm
    seal = folder / "complete.sha256"
    if not (folder / "trained.sha256").exists():
        if seal.exists():
            raise ValueError("Missing training receipt")
        return None, False
    rec = m.receipt(folder)
    if (
        rec["registration"] != sha256(OUT / "registration.json")
        or rec["updates"] != END
        or rec["checkpoint"] != sha256(folder / "final.pt")
        or rec["identity"] != read_json(j.ROOT / root.name / "a0/completed.json")["identity"]
    ):
        raise ValueError(f"Wrong training record at {folder}")
    if arm == "matched":
        if (
            rec["arm"] != "a0"
            or [x["step"] for x in rec["growth"]] != list(range(600, END, 100))
            or rec["growth"][-1]["after"] != rec["gaussians"]
            or read_json(folder / "development_split.json") != a.split_for(root.name)
            or read_json(folder / "camera_order.json") != read_json(root / "camera_order.json")
            or not math.isclose(sum(b["seconds"] for b in rec["blocks"]), rec["seconds"])
        ):
            raise ValueError("Wrong matched diagnostic")
    else:
        d = rec["detail"]
        if (
            arm not in ARMS
            or rec["arm"] != arm
            or rec["weight"] != engine.WEIGHTS[arm]
            or rec["parent"] != shared["checkpoint"]
            or rec["ema_parent"] != shared["ema"]
            or rec["prefix_seconds"] != shared["seconds"]
            or rec["gaussians"] != shared["gaussians"]
            or rec["clocks"] != dict.fromkeys(bench.GROUPS, END)
            or rec["start"] != START
            or not 0 <= rec["target_seconds"] < math.inf
            or (bool(d) != (arm == "contrast"))
            or (
                d
                and (
                    d["cameras"] != len(a.split_for(root.name)["train"])
                    or not 0 <= d["mean_abs"] <= d["max_abs"] <= 6 / 255 + 1e-7
                    or not 0 <= d["above_one"] <= 1
                )
            )
        ):
            raise ValueError(f"Wrong branch at {folder}")
        prior.check_blocks(rec, START, shared["seconds"] + rec["target_seconds"])
    if seal.exists():
        completed = read_json(folder / "completed.json")
        if (
            seal.read_text() != k.seal(folder)
            or not completed.pop("rows", None)
            or completed != rec
        ):
            raise ValueError(f"Changed scores at {folder}")
    return rec, seal.exists()


def worker(scene, matched):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    root = OUT / scene
    folder = root / "matched" if matched else root
    folder.mkdir(parents=True, exist_ok=True)
    plan = read_json(j.ROOT / "protocol.json")
    reg = read_json(OUT / "registration.json")
    if reg != registration(plan) or prior.registration(plan) != read_json(
        prior.OUT / "registration.json"
    ):
        raise ValueError("Worker sources changed")
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong device")
    if (root / "shared/trained.sha256").exists():
        check_shared(root)
    elif matched or any((root / arm / "trained.sha256").exists() for arm in ARMS):
        raise ValueError("Missing shared state")
    with (OUT / ".build.lock").open("a+b") as build:
        fcntl.flock(build, fcntl.LOCK_EX)
        r = a.runner(folder, job, scene, "a0" if matched else "uniform")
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
        if identity != read_json(j.ROOT / scene / "a0/completed.json")["identity"] or r.arm != (
            "fixed" if matched else "fast"
        ):
            raise ValueError("Initialization or camera sequence changed")
        a.s.g.compute(r, r.trainset[r.order[0]], 0)
        r.splats.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    try:
        h = sha256(OUT / "registration.json")
        if matched:
            if status(root, "matched")[0] is None:
                r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                engine.matched(r, folder, identity, h)
            rec, done = status(root, "matched")
            if not done:
                rec["rows"] = engine.e.evaluate(r, folder, rec)
                write_json(folder / "completed.json", rec)
                (folder / "complete.sha256").write_text(k.seal(folder))
            return
        cache = None
        if not (root / "shared/trained.sha256").exists():
            r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
            cache, transfer = engine.cache_views(r)
            engine.prefix(r, root, identity, h, setup, cache, transfer)
        shared = check_shared(root)
        for arm in reg["order"][scene]:
            if status(root, arm, shared)[0] is None:
                if cache is None:
                    r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                    cache, _ = engine.cache_views(r)
                print(scene, arm, flush=True)
                engine.train(r, root, arm, shared, cache)
        del cache
        metrics = j.scorer()
        for arm in ARMS:
            if not status(root, arm, shared)[1]:
                l.evaluate(r, root / arm, metrics)
    finally:
        r.writer.close()


def compare(scene, records, reference, baseline, diagnostic):
    rows = []
    for arm in ARMS:
        rec, scores = records[arm]
        metrics = rec["rows"]["clip"]
        raw = rec["rows"]["raw_clip"]
        matched = diagnostic["rows"]["clip"]
        other = {"plain": "plain", "structure": "plain", "contrast": "structure"}[arm]
        control = records[other][0]["rows"]["clip"]
        row = l.compare(scene, rec, scores, reference, baseline)
        row = {k.replace("vs_4k_", "vs_4n_position_"): v for k, v in row.items()}
        rows.append(
            dict(
                **row,
                arm=arm,
                control=other,
                target_seconds=rec["target_seconds"],
                matched_seconds=diagnostic["seconds"],
                **{"vs_control_" + k: metrics[k] - control[k] for k in j.TOL},
                **{"raw_vs_matched_" + k: raw[k] - matched[k] for k in j.TOL},
                **{"ema_vs_matched_" + k: metrics[k] - matched[k] for k in j.TOL},
            )
        )
    return rows


def summary(rows):
    if [(x["scene"], x["arm"]) for x in rows] != [(s, arm) for s in A0 for arm in ARMS]:
        raise ValueError("Incomplete comparisons")

    def both(key):
        return [arm for arm in ARMS if all(x[key] for x in rows if x["arm"] == arm)]

    return {
        "development_only": True,
        "historical_a0": True,
        "matched_is_diagnostic": True,
        "quality_pass_both": both("quality_pass"),
        "speed_pass_both": both("speed_pass"),
        "strict_pass_both": both("passed"),
    }


def matched_views(scene, arm, folder, matched):
    """Pair raw and averaged candidates to raw A0 at equal update counts."""

    def load(base, mode):
        return a.stage.csv_rows(j.views(base, mode, END))

    for ref, raw, ema in zip(
        load(matched, "clip"), load(folder, "raw_clip"), load(folder, "clip"), strict=True
    ):
        if any(len({x[k] for x in (ref, raw, ema)}) != 1 for k in ("name", "decoded_rgb_sha256")):
            raise ValueError("Different matched views")
        yield dict(
            scene=scene,
            arm=arm,
            view=ref["name"],
            target=ref["decoded_rgb_sha256"],
            **{
                label + "_" + key: float(row[key]) - float(ref[key])
                for label, row in (("raw", raw), ("ema", ema))
                for key in j.TOL
            },
        )


def report():
    tables = {
        k: []
        for k in (
            "comparisons",
            "scenes",
            "views",
            "blocks",
            "telemetry",
            "checks",
            "matched_views",
        )
    }
    files = []
    for s in A0:
        root = OUT / s
        shared = check_shared(root)
        baseline = read_json(j.ROOT / s / "a0/completed.json")

        def ref(name, scene=s):
            return [
                x
                for x in a.stage.csv_rows(prior.OUT / (name + ".csv"))
                if x["scene"] == scene and x["arm"] == "position" and x["plane"] == "clip"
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
        if not status(root, "matched")[1]:
            raise ValueError("Incomplete matched A0")
        matched = root / "matched"
        diagnostic = read_json(matched / "completed.json")
        for mode in j.MODES:
            k.check_scores(matched, diagnostic, mode, views)
            if diagnostic["rows"][mode]["gaussians"] != diagnostic["gaussians"]:
                raise ValueError("Wrong matched population")
        files.extend(
            [*k.evidence_files(matched), matched / "trained.sha256", matched / "complete.sha256"]
        )
        for name in ("blocks", "telemetry"):
            tables[name].extend(dict(scene=s, arm="matched", **x) for x in diagnostic[name])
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
                tables["matched_views"].extend(matched_views(s, arm, folder, matched))
            for name in ("blocks", "telemetry", "checks"):
                tables[name].extend(dict(scene=s, arm=arm, **x) for x in rec.get(name, []))
        tables["comparisons"].extend(compare(s, records, reference, baseline, diagnostic))
    result = summary(tables["comparisons"])
    for name, rows in tables.items():
        write_csv(OUT / (name + ".csv"), rows)
    write_json(OUT / "summary.json", result)
    tmp = OUT / "review_4o.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("registration.json", "summary.json", *(n + ".csv" for n in tables)):
            z.write(OUT / name, name)
        for path in files:
            z.write(path, path.relative_to(OUT))
        z.write(j.ROOT / "protocol.json", "protocol.json")
        for name in OLD:
            z.write(prior.OUT / name, "controls/4n/" + name)
        z.write(prior.prior.OUT / "registration.json", "controls/4m/registration.json")
        for s in A0:
            z.write(j.ROOT / s / "a0/completed.json", f"controls/{s}/a0/completed.json")
    tmp.replace(OUT / "review_4o.zip")
    for row in tables["comparisons"]:
        misses = [
            metric
            for metric in j.TOL
            if any(
                row[f"vs_{mode}_a0_{metric}"] * (-1 if metric == "lpips_vgg" else 1) <= 0
                for mode in j.MODES
            )
        ]
        print(
            row["scene"],
            row["arm"],
            f"{row['speedup']:.3f}x",
            f"{row['seconds_left']:+.2f}s remaining",
            "quality misses",
            misses,
            flush=True,
        )
    print(result, OUT / "review_4o.zip", flush=True)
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
    for extra, suffix in (([], ""), (["--matched"], "_matched")):
        run_logged(
            [sys.executable, "-u", str(SCRIPT), "--run", "--worker", scene, *extra],
            env,
            OUT / (scene + suffix + ".log"),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", choices=A0, help=argparse.SUPPRESS)
    parser.add_argument("--matched", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.matched and not args.worker:
        parser.error("The diagnostic runs inside a worker")
    a.stage.A06_ARCHIVE = j.ROOT / "inputs"
    if args.worker:
        if not args.run:
            parser.error("A worker requires --run")
        with lock(OUT / (args.worker + ".lock")):
            worker(args.worker, args.matched)
        return
    with lock(OUT / ".lock"):
        plan = verify(args.run)
        if args.run:
            cpus = j.quality.cpus()
            args.use_current_python = True
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4o", [None], cpus)
            env["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache/a07_4o_extensions")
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
