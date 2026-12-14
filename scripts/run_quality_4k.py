"""Stage 4K. Two physical GPUs, one development scene each. Only --run trains."""

import argparse
import hashlib
import importlib.util
import itertools
import math
import os
import struct
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import quality_4k_engine as k
import run_quality_4j as j
from quality_4k_engine import ARMS, FORK, a, e
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)

SCRIPT = Path(__file__).resolve()
OUT = REPO / "results/a07_4k"
SCENES = {"bicycle": 3188, "garden": 3189}
OLD = {
    "scenes.csv": "47087ba27261324bdc058eae1e7ca3e18141767faf9094e8b49c0b1767a6fa8d",
    "views.csv": "af34a3532d12d6f1c80947910626ca75576a99405807bb6ad8ad6326615d2e67",
    "registration.json": "6ee8bbfd83fe6b5bb60f47ee95543822edf3263a635d3d6980ca6485340c19d9",
}
PARENTS = {
    "bicycle": "ee72ed72b14f481720394f7632e917d378b836aa086aba5ca8196f4414828b20",
    "garden": "29a6f39f6347bcb3e0038fb209a986681867d60f98f806481bf89e3ae074940d",
}


def verify():
    if sha256(j.ROOT / "protocol.json") != j.PROTOCOL:
        raise ValueError("Expected the original Calypso quality campaign")
    plan = read_json(j.ROOT / "protocol.json")
    if (
        j.quality.data.sources() != plan["sources"]
        or j.evidence(j.ROOT, plan["jobs"]) != j.EVIDENCE
    ):
        raise ValueError("Original quality sources or evidence changed")
    if any(sha256(j.OUT / name) != h for name, h in OLD.items()):
        raise ValueError("Expected the reviewed Stage 4J scores")
    old = read_json(j.OUT / "registration.json")
    if sha256(j.SCRIPT) != old["script"] or sha256(Path(j.png.__file__)) != old["scorer"]:
        raise ValueError("Replay code changed")
    for scene in SCENES:
        job = plan["jobs"][scene]
        folder = j.ROOT / scene / "prefix"
        src = Path(job["data"])
        path = j.ROOT / "inputs/datasets" / f"{scene}.json"
        if (
            sha256(path) != job["manifest"]
            or sha256(folder / "completed.json") != PARENTS[scene]
            or sha256(folder / "fork.pt") != read_json(folder / "completed.json")["checkpoint"]
        ):
            raise ValueError(f"Wrong dataset or prefix for {scene}")
        manifest = read_json(path)
        for f, h in manifest["prepared"].items():
            if sha256(src / "sparse/0" / f) != h:
                raise ValueError(f"COLMAP input changed for {scene}")
        for v in manifest["views"]:
            if sha256(src / "images" / v["name"]) != v["sha256"]:
                raise ValueError(f"Image changed for {scene}")
        print("Verified", scene, job["device"], flush=True)
    return plan


def parent_path(scene, arm):
    return (OUT if arm == "full_prefix" else j.ROOT) / scene / "prefix"


def worker(scene, arm):
    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    a.stage.A06_ARCHIVE = j.ROOT / "inputs"
    job = read_json(j.ROOT / "protocol.json")["jobs"][scene]
    folder = OUT / scene / arm
    folder.mkdir(parents=True, exist_ok=True)
    r = a.runner(folder, job, scene, "uniform")
    try:
        tic = perf_counter()
        band = a.g.probe.fitting_band(r)
        setup = perf_counter() - tic
        identity = {
            "scene": scene,
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "torch": str(torch.__version__),
            "band": band,
            "initial": a.s.fingerprint(r.splats),
            "order": r.camera_sha,
            "protocol": j.PROTOCOL,
        }
        if (
            identity != read_json(j.ROOT / scene / "prefix/completed.json")["identity"]
            or r.arm != "fast"
            or sum(p >= 0 for p in r.phases) != SCENES[scene]
        ):
            raise ValueError("GPU, initialization, order, band or reference schedule changed")
        if arm == "prefix":
            r.phases = [-1] * FORK
            write_json(folder / "phases.json", r.phases)
        path = folder / "trained.json"
        if not path.exists():
            r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
            a.s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            if arm in ("prefix", "full_prefix"):
                rec = e.train(
                    r, folder, "prefix" if arm == "prefix" else "dense_growth", identity, setup
                )
                rec["arm"] = arm
            else:
                rec = k.continuation(r, folder, arm, identity, parent_path(scene, arm))
            rec["registration"] = sha256(OUT / "registration.json")
            write_json(path, rec)
        rec = read_json(path)
        validate(scene, arm, rec)
        if arm == "prefix":
            state = a.stage.load_fork(folder / "fork.pt")
            if state["resets"] != [3000, 6000] or state["step"] != FORK:
                raise ValueError("Unexpected prefix")
        else:
            rec["rows"] = e.evaluate(r, folder, rec)
            # Restore EMA after raw_clip and independently replay both planes.
            model = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
            if model["step"] != rec["updates"] - 1 or model["near_plane"] != band:
                raise ValueError("Wrong replay state")
            for key, p in r.splats.items():
                p.data = model["splats"][key].to(r.device)
            del model
            metrics = j.scorer()
            results = {}
            for plane in j.MODES:
                with TemporaryDirectory(dir=OUT) as tmp:
                    results[plane] = j.replay(r, folder, rec, plane, Path(tmp), metrics)
            write_json(folder / "replay.json", results)
        write_json(folder / "completed.json", rec)
    finally:
        r.writer.close()


def validate(scene, arm, rec):
    folder = OUT / scene / arm
    identity = read_json(j.ROOT / scene / "prefix/completed.json")["identity"]
    order = read_json(folder / "camera_order.json")
    is_prefix = arm == "prefix"
    end, stop, period, _ = (FORK, FORK, 1, False) if is_prefix else ARMS[arm]
    if (
        rec["registration"] != sha256(OUT / "registration.json")
        or rec["identity"] != identity
        or rec["arm"] != arm
        or rec["updates"] != end
        or not 0 < rec["seconds"] < math.inf
        or rec["checkpoint"] != sha256(folder / ("fork.pt" if is_prefix else "final.pt"))
        or hashlib.sha256(struct.pack("<30000q", *order)).hexdigest() != identity["order"]
        or read_json(folder / "development_split.json") != a.split_for(scene)
        or [x["step"] for x in read_json(folder / "growth.json")] != list(range(600, stop, 100))
    ):
        raise ValueError(f"Invalid training record at {folder}")
    if is_prefix:
        if read_json(folder / "phases.json") != [-1] * FORK or rec["parent"] is not None:
            raise ValueError("Prefix must use only full views")
        return
    parent = read_json(parent_path(scene, arm) / "completed.json")
    if (
        rec["parent"] != parent["checkpoint"]
        or rec["prefix_seconds"] != parent["seconds"]
        or rec["seconds"] <= parent["seconds"]
        or rec["counts"] != {"full": end - FORK}
    ):
        raise ValueError("Incorrect parent, time accounting or sampling")
    if arm == "full_prefix":
        policy = e.Schedule("dense_growth", len(a.split_for(scene)["train"]))
        for step in range(FORK, end):
            policy.choose(step, order[step])
        if read_json(folder / "decisions.json") != policy.uniform.rows:
            raise ValueError("Wrong Dense Growth continuation")
    else:
        edits = list(range(FORK, stop, 100))
        # Windows start after each edit and cannot cross an edit boundary.
        edges = [FORK, *(i + 1 for i in edits), end]
        expected = sum(math.ceil((y - x) / period) for x, y in itertools.pairwise(edges))
        if rec["ema_restarts"] != edits or rec["shN_steps"] != expected:
            raise ValueError("Wrong EMA restarts or SH update count")


def gate(scores, base, dense, scorer):
    prefix = scorer + "_"
    psnr, ssim, lpips = (prefix + key for key in j.TOL)
    floors = {m: min(base[m], dense[m]) for m in (psnr, ssim)}
    ceiling = (base[lpips] + dense[lpips]) / 2
    return {
        prefix + "psnr_floor": floors[psnr],
        prefix + "ssim_floor": floors[ssim],
        prefix + "lpips_limit": ceiling,
        prefix + "half_gap": scores[lpips] <= ceiling
        and all(scores[m] >= floor for m, floor in floors.items()),
    }


def compare(scene, arm, rec, scores, base, dense, control):
    ref = read_json(j.ROOT / scene / "a0/completed.json")
    screen = a.peak.h.screen(
        rec["rows"]["clip"], ref["rows"]["native"], ref["rows"]["clip"], ref["seconds"]
    )
    return dict(
        scene=scene,
        arm=arm,
        seconds=rec["seconds"],
        speedup=screen["speedup"],
        budget=ref["seconds"] / 2,
        seconds_left=ref["seconds"] / 2 - rec["seconds"],
        quality_pass=screen["vs_a0"]["joint_win"] and screen["vs_clipped_a0"]["joint_win"],
        speed_pass=screen["speedup"] >= 2,
        passed=screen["native_screen_pass"],
        **gate(scores, base, dense, "png"),
        **gate(scores, base, dense, "trainer"),
        control="short" if arm == "detail" else "dense_growth",
        **{
            "vs_control_" + key: scores[key] - control[key]
            for key in scores
            if key.startswith(("png_", "trainer_"))
        },
        **{
            "vs_" + plane + "_a0_" + m: screen[label][m]
            for plane, label in (("native", "vs_a0"), ("clip", "vs_clipped_a0"))
            for m in j.TOL
        },
        **{"png_vs_clip_a0_" + m: scores["png_" + m] - base["png_" + m] for m in j.TOL},
    )


def check_scores(folder, rec, mode, reference):
    metric = rec["rows"][mode]
    end = rec["updates"]
    expected = {v["view"]: v["target"] for v in reference}
    views = a.view_hashes(folder, mode, metric)
    if (
        metric["updates"] != end
        or metric["training_seconds"] != rec["seconds"]
        or metric["sh_degree"] != 3
        or views != expected
        or list(views) != list(expected)
        or metric != read_json(folder / mode / "stats" / f"metrics_{end:05}.json")
    ):
        raise ValueError("Development split, evaluation clock or metrics changed")


def paired(rows, reference, old):
    for v, t, b in zip(rows, reference, old, strict=True):
        if (
            v["view"] != t["view"]
            or v["target"] != t["target"]
            or any(v[key + "_pixels"] != int(t[key + "_pixels"]) for key in j.BINS)
            or any(
                v["original_" + key] != float(b[key])
                or not math.isfinite(v["png_" + key])
                or not abs(v["trainer_" + key] - float(b[key])) <= tol
                for key, tol in j.TOL.items()
            )
        ):
            raise ValueError("Target or score drift")
    return j.summarize(rows)


def seal(folder):
    h = hashlib.sha256()
    for file in evidence_files(folder):
        h.update(file.relative_to(folder).as_posix().encode())
        h.update(file.read_bytes())
    return h.hexdigest()


def evidence_files(folder):
    return sorted(
        [*folder.glob("*.json"), *folder.glob("*/stats/*.json"), *folder.glob("*/stats/*.csv")]
    )


def check_done(scene, arm):
    folder = OUT / scene / arm
    path = folder / "complete.sha256"
    if not path.exists():
        return False
    rec = read_json(folder / "completed.json")
    if path.read_text() != seal(folder) or read_json(folder / "trained.json") != {
        key: v for key, v in rec.items() if key != "rows"
    }:
        raise ValueError(f"Changed evidence at {folder}")
    validate(scene, arm, rec)
    return True


def report():
    a.stage.A06_ARCHIVE = j.ROOT / "inputs"
    old_views = a.stage.csv_rows(j.OUT / "views.csv")
    old_scores = a.stage.csv_rows(j.OUT / "scenes.csv")
    comparisons, scenes, per_view = [], [], []
    for scene in SCENES:
        if not check_done(scene, "prefix"):
            raise ValueError("Missing fresh prefix")
        controls = {
            v["arm"]: {
                key: float(x) for key, x in v.items() if key.startswith(("trainer_", "png_"))
            }
            for v in old_scores
            if v["scene"] == scene and v["plane"] == "clip"
        }
        refs = {
            mode: [
                v
                for v in old_views
                if v["scene"] == scene and v["arm"] == "a0" and v["plane"] == mode
            ]
            for mode in j.MODES
        }
        for arm in ARMS:
            if not check_done(scene, arm):
                raise ValueError(f"Missing {scene}/{arm}")
            folder = OUT / scene / arm
            rec = read_json(folder / "completed.json")
            results = read_json(folder / "replay.json")
            check_scores(folder, rec, "raw_clip", refs["clip"])
            for mode in j.MODES:
                check_scores(folder, rec, mode, refs[mode])
                rows = results[mode]
                scores = paired(
                    rows, refs[mode], a.stage.csv_rows(j.views(folder, mode, rec["updates"]))
                )
                key = {"scene": scene, "arm": arm, "plane": mode}
                per_view.extend({**key, **v} for v in rows)
                scenes.append(
                    dict(
                        **key,
                        seconds=rec["seconds"],
                        device=rec["identity"]["device"],
                        checkpoint=rec["checkpoint"],
                        peak_bytes=rec["peak_bytes"],
                        gaussians=rec["rows"][mode]["gaussians"],
                        views=len(rows),
                        **scores,
                    )
                )
                if mode == "clip":
                    controls[arm] = scores
                    comparisons.append(
                        compare(
                            scene,
                            arm,
                            rec,
                            scores,
                            controls["a0"],
                            controls["dense_growth"],
                            controls["short" if arm == "detail" else "dense_growth"],
                        )
                    )
    if len(comparisons) != len(SCENES) * len(ARMS):
        raise ValueError("Incomplete comparison")
    for name, rows in (("views", per_view), ("scenes", scenes), ("comparisons", comparisons)):
        write_csv(OUT / (name + ".csv"), rows)
    prefix = [r for r in comparisons if r["arm"] == "full_prefix"]
    summary = {
        "full_prefix_png_diagnostic": all(r["png_half_gap"] for r in prefix),
        "full_prefix_trainer_diagnostic": all(r["trainer_half_gap"] for r in prefix),
        "prefix_disagreements": [
            r["scene"] for r in prefix if r["png_half_gap"] != r["trainer_half_gap"]
        ],
        "strict_pass_both": [
            arm for arm in ARMS if all(r["passed"] for r in comparisons if r["arm"] == arm)
        ],
        "counts": {
            arm: {
                key: sum(row[key] for row in comparisons if row["arm"] == arm)
                for key in ("quality_pass", "speed_pass", "passed")
            }
            for arm in ARMS
        },
        "development_only": True,
    }
    write_json(OUT / "summary.json", summary)
    tmp = OUT / "review_4k.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in (
            "registration.json",
            "summary.json",
            "views.csv",
            "scenes.csv",
            "comparisons.csv",
        ):
            z.write(OUT / name, name)
        z.write(j.ROOT / "protocol.json", "protocol.json")
        for name in OLD:
            z.write(j.OUT / name, "controls/" + name)
        for scene in SCENES:
            for arm in ("a0", "prefix", "dense_growth"):
                z.write(
                    j.ROOT / scene / arm / "completed.json",
                    f"controls/{scene}/{arm}/completed.json",
                )
            for arm in ("prefix", *ARMS):
                folder = OUT / scene / arm
                for file in [*evidence_files(folder), folder / "complete.sha256"]:
                    z.write(file, file.relative_to(OUT))
    tmp.replace(OUT / "review_4k.zip")
    print(summary, OUT / "review_4k.zip", flush=True)
    return summary


def launch(pair):
    scenes, env = pair
    (scene,) = scenes
    # Reverse the matched short pair on the second card.
    short = ("short", "detail") if scene == "bicycle" else ("detail", "short")
    for arm in ("prefix", "full_prefix", "growth15", *short):
        folder = OUT / scene / arm
        if check_done(scene, arm):
            print("Verified completed", scene, arm, flush=True)
            continue
        if folder.exists() and not (folder / "trained.json").exists():
            folder.rename(folder.with_name(f"{arm}_partial_{uuid4().hex[:10]}"))
        print(
            "Starting",
            scene,
            arm,
            env["CUDA_VISIBLE_DEVICES"],
            env["OMP_NUM_THREADS"],
            "threads",
            flush=True,
        )
        run_logged(
            [sys.executable, "-u", str(SCRIPT), "--run", "--worker", scene, arm],
            env,
            OUT / f"{scene}_{arm}.log",
        )
        (folder / "complete.sha256").write_text(seal(folder))
        check_done(scene, arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        scene, arm = args.worker
        if not args.run or scene not in SCENES or arm not in ("prefix", *ARMS):
            raise ValueError("Invalid worker")
        worker(scene, arm)
        return
    with lock(OUT / ".lock"):
        plan = verify()
        a.stage.A06_ARCHIVE = j.ROOT / "inputs"
        jobs = {s: plan["jobs"][s] for s in SCENES}
        registration = {
            "protocol": j.PROTOCOL,
            "evidence": j.EVIDENCE,
            "controls": OLD,
            "parents": PARENTS,
            "sources": {
                p.name: sha256(p)
                for p in [SCRIPT, Path(k.__file__), j.SCRIPT, Path(j.png.__file__)]
            },
            "arms": {arm: list(spec) for arm, spec in ARMS.items()},
            "sampled_replaced": SCENES,
            "devices": {s: job["device"] for s, job in jobs.items()},
            "runtime": plan["runtime"],
        }
        path = OUT / "registration.json"
        if path.exists() and read_json(path) != registration:
            raise ValueError(
                "4K registration changed. Preserve the previous output before starting over."
            )
        if args.score:
            if not path.exists():
                raise ValueError("Missing 4K registration")
            report()
            return
        args.use_current_python = True
        cpus = j.quality.cpus()
        _, env = j.configure_python(
            args, OUT, sha256(j.quality.SCRIPT), "a07-quality", [None], cpus
        )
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
                f"Need original Calypso environment {plan['runtime']}. Found {runtime}"
            )
        devices = {
            str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())
        }
        pairs = list(j.assign(jobs, devices, env, cpus))
        j.prepare_scorer()
        write_json(path, registration)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(launch, pairs))
        report()


if __name__ == "__main__":
    main()
