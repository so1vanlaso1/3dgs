"""Stage 4J. Replay the reviewed Calypso checkpoints on development views only."""

import argparse
import hashlib
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from types import ModuleType

import a07_quality as quality
import score_a06_png as png
from a07_quality_engine import a, end_step
from run_a05_mip360 import (
    REPO,
    configure_python,
    lane_environments,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)

SCRIPT = Path(__file__).resolve()
ROOT = REPO / "results/a07_quality"
OUT = REPO / "results/a07_4j"
SCORER = REPO / ".cache/a06_graphdeco_scorer"
PROTOCOL = "4175738f079f9d814d1843d84627a1ca14ce88d13f83ccd4291465e6039eb718"
EVIDENCE = "c60c3c631d4891550150a0a6507a4489ec489aeb02cb8637ff76b1293a5c08a6"
ARMS = ("a0", "uniform", "dense_growth", "long")
MODES = ("native", "clip")
TOL = {"psnr": 0.001, "ssim": 0.00001, "lpips_vgg": 0.00001}
BINS = ("smooth", "middle", "detail")
WEIGHTS = {
    "vgg.pth": "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
    "vgg16-397923af.pth": "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
}


def views(folder, mode, n):
    return folder / mode / "stats" / f"views_{n:05}.csv"


def evidence(root, jobs):
    # Ordered digest from the reviewed ZIP binds the expected model hashes and per-view scores.
    digest = hashlib.sha256()
    for scene in jobs:
        for arm in ARMS:
            folder = root / scene / arm
            digest.update((folder / "completed.json").read_bytes())
            for mode in MODES:
                digest.update(views(folder, mode, end_step(arm)).read_bytes())
    return digest.hexdigest()


def verify():
    if sha256(ROOT / "protocol.json") != PROTOCOL:
        raise ValueError("Expected the original eight-scene Calypso quality protocol")
    plan = read_json(ROOT / "protocol.json")
    jobs = plan["jobs"]
    if quality.data.sources() != plan["sources"] or evidence(ROOT, jobs) != EVIDENCE:
        raise ValueError("Quality sources, receipts or archived view scores changed")
    for scene, job in jobs.items():
        path = ROOT / "inputs/datasets" / f"{scene}.json"
        if sha256(path) != job["manifest"]:
            raise ValueError(f"Manifest changed for {scene}")
        data = Path(job["data"])
        for filename, h in read_json(path)["prepared"].items():
            if sha256(data / "sparse/0" / filename) != h:
                raise ValueError(f"COLMAP model changed for {scene}")
        for arm in ARMS:
            folder = ROOT / scene / arm
            if sha256(folder / "final.pt") != read_json(folder / "completed.json")["checkpoint"]:
                raise ValueError(f"Checkpoint changed in {folder}")
        print("Verified", scene, job["device"], flush=True)
    return plan


def prepare_scorer():
    if not SCORER.exists():
        SCORER.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=SCORER.parent) as tmp:
            repo = Path(tmp) / "scorer"
            subprocess.run(["git", "init", "-q", repo], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    repo,
                    "fetch",
                    "--depth=1",
                    "https://github.com/graphdeco-inria/gaussian-splatting.git",
                    png.GRAPHDECO_REVISION,
                ],
                check=True,
            )
            subprocess.run(["git", "-C", repo, "checkout", "--detach", "FETCH_HEAD"], check=True)
            repo.rename(SCORER)
    # Pin the Stage 1 calibration and torchvision weights before Graphdeco loads them.
    import torch

    folder = Path(torch.hub.get_dir()) / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    for name, h in WEIGHTS.items():
        path = folder / name
        if not path.exists():
            url = (
                "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth"
                if name == "vgg.pth"
                else "https://download.pytorch.org/models/" + name
            )
            torch.hub.download_url_to_file(url, str(path), hash_prefix=h)
        if sha256(path) != h:
            raise ValueError(f"Unexpected weights at {path}")


def scorer():
    # Graphdeco uses a namespace package shadowed by examples/utils.py.
    previous = sys.modules.get("utils")
    package = ModuleType("utils")
    package.__path__ = [str(SCORER / "utils")]
    sys.modules["utils"] = package
    paths = sys.path[:]
    try:
        return png.load_scorer(SCORER)
    finally:
        sys.path[:] = paths
        sys.modules.pop("utils")
        if previous is not None:
            sys.modules["utils"] = previous


def regions(pair):
    """Reference-only forward RGB differences, 8-bit RMS thresholds, MAE on [0,1]."""
    import numpy as np

    ref, pred = np.split(pair.astype(np.float32), 2, axis=1)
    g2 = np.zeros(ref.shape[:2], dtype=np.float32)
    g2[:-1] += np.mean(np.diff(ref, axis=0) ** 2, axis=2)
    g2[:, :-1] += np.mean(np.diff(ref, axis=1) ** 2, axis=2)
    err = np.abs(ref - pred).mean(axis=2) / 255.0
    result = {}
    for key, mask in zip(BINS, (g2 < 16, (g2 >= 16) & (g2 < 256), g2 >= 256), strict=True):
        result[key + "_pixels"] = int(mask.sum())
        result[key + "_sum"] = float(err[mask].sum(dtype=np.float64))
    return result


def check_view(old, new):
    for key in ("name", "width", "height", "decoded_rgb_sha256"):
        if old[key] != new[key]:
            raise ValueError(f"Development target changed at {old['name']} ({key})")
    for key, tol in TOL.items():
        if not abs(float(old[key]) - float(new[key])) <= tol:
            raise ValueError(f"Replay drift {old['name']} {key} {old[key]} -> {new[key]}")


def replay(r, folder, rec, mode, work, metrics):
    import numpy as np
    from PIL import Image

    n = rec["updates"]
    r.output = work
    (work / "stats").mkdir()
    (work / "renders").mkdir()
    r.cfg.near_plane = 0.01 if mode == "native" else rec["identity"]["band"]
    r.cfg.max_steps = n
    r.eval(n - 1, train_seconds=rec["seconds"], save_images=True)
    old = a.stage.csv_rows(views(folder, mode, n))
    new = a.stage.csv_rows(work / "stats" / f"views_{n:05}.csv")
    job = {"steps": n}
    write_json(work / "completed.json", {"spec": job, "metrics": [r.evaluations[-1]]})
    rows = []
    for i, (before, now, graph) in enumerate(
        zip(old, new, png.score_run(work, job, metrics), strict=True)
    ):
        check_view(before, now)
        path = work / "renders" / f"{i:04d}.png"
        with Image.open(path) as image:
            detail = regions(np.asarray(image.convert("RGB")))
        row = dict(
            view=graph["view"], target=graph["target_sha256"], pair_sha256=sha256(path), **detail
        )
        for k in TOL:
            row["original_" + k] = float(before[k])
            row["trainer_" + k] = float(now[k])
            row["png_" + k] = graph[k]
        rows.append(row)
    return rows


def worker(scene, arm):
    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = read_json(ROOT / "protocol.json")
    job = plan["jobs"][scene]
    if str(torch.cuda.get_device_properties(0).uuid) != job["device"]:
        raise ValueError("Wrong physical GPU")
    a.stage.A06_ARCHIVE = ROOT / "inputs"
    folder = ROOT / scene / arm
    rec = read_json(folder / "completed.json")
    with TemporaryDirectory(dir=OUT) as tmp:
        r = a.runner(Path(tmp), job, scene, "a0" if arm == "a0" else "uniform")
        try:
            if (
                r.camera_sha != rec["identity"]["order"]
                or a.g.probe.fitting_band(r) != rec["identity"]["band"]
            ):
                raise ValueError("Camera order or near plane changed")
            r.cfg.strategy.absgrad = False
            model = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
            if (
                model["step"] != rec["updates"] - 1
                or len(model["splats"]["means"]) != rec["rows"]["clip"]["gaussians"]
            ):
                raise ValueError("Wrong endpoint")
            for k, p in r.splats.items():
                p.data = model["splats"][k].to(r.device)
                if not torch.isfinite(p).all():
                    raise FloatingPointError(k)
            del model
            metrics = scorer()
            results = {}
            for mode in MODES:
                with TemporaryDirectory(dir=tmp) as work:
                    results[mode] = replay(r, folder, rec, mode, Path(work), metrics)
            write_json(OUT / f"{scene}_{arm}.json", results)
        finally:
            r.writer.close()


def summarize(rows):
    result = {
        k: mean(v[k] for v in rows)
        for k in rows[0]
        if k.startswith(("png_", "trainer_", "original_"))
    }
    for b in BINS:
        count = sum(v[b + "_pixels"] for v in rows)
        if not count:
            raise ValueError(f"Empty {b} bin")
        result[b + "_mae"] = sum(v[b + "_sum"] for v in rows) / count
    return result


def report(jobs):
    per_view, scenes, comparisons = [], [], []
    a.stage.A06_ARCHIVE = ROOT / "inputs"
    for scene, job in jobs.items():
        reference = {}
        names = a.split_for(scene)["development"]
        for arm in ARMS:
            folder = ROOT / scene / arm
            rec = read_json(folder / "completed.json")
            results = read_json(OUT / f"{scene}_{arm}.json")
            for mode in MODES:
                rows = results[mode]
                old = a.stage.csv_rows(views(folder, mode, rec["updates"]))
                if [v["view"] for v in rows] != names:
                    raise ValueError("Unexpected development order")
                for v, baseline in zip(rows, old, strict=True):
                    if v["target"] != baseline["decoded_rgb_sha256"] or any(
                        v["original_" + k] != float(baseline[k])
                        or not abs(v["trainer_" + k] - float(baseline[k])) <= tol
                        for k, tol in TOL.items()
                    ):
                        raise ValueError("Invalid replay")
                key = {"scene": scene, "arm": arm, "plane": mode}
                per_view.extend({**key, **v} for v in rows)
                scores = summarize(rows)
                scenes.append(
                    dict(
                        **key,
                        device=job["device"],
                        checkpoint=rec["checkpoint"],
                        views=len(rows),
                        training_seconds=rec["seconds"],
                        **scores,
                    )
                )
                if arm == "a0":
                    reference[mode] = (scores, rows)
                    continue
                base, targets = reference[mode]
                if any(
                    v["target"] != t["target"]
                    or any(v[b + "_pixels"] != t[b + "_pixels"] for b in BINS)
                    for v, t in zip(rows, targets, strict=True)
                ):
                    raise ValueError("Unpaired targets")
                comparisons.append(
                    dict(
                        **key,
                        **{"delta_" + k: x - base[k] for k, x in scores.items()},
                        png_vgg_losses=sum(
                            v["png_lpips_vgg"] > t["png_lpips_vgg"]
                            for v, t in zip(rows, targets, strict=True)
                        ),
                        views=len(rows),
                    )
                )
    if len(per_view) != 1472 or len(scenes) != 64 or len(comparisons) != 48:
        raise ValueError("Incomplete Stage 4J")
    aggregate = []
    for mode in MODES:
        for arm in ARMS[1:]:
            subset = [r for r in comparisons if r["plane"] == mode and r["arm"] == arm]
            aggregate.append(
                dict(
                    arm=arm,
                    plane=mode,
                    scenes=len(subset),
                    **{k: mean(r[k] for r in subset) for k in subset[0] if k.startswith("delta_")},
                )
            )
    for name, rows in (
        ("views", per_view),
        ("scenes", scenes),
        ("comparisons", comparisons),
        ("aggregate", aggregate),
    ):
        write_csv(OUT / (name + ".csv"), rows)
    focus = {
        r["scene"]: r["delta_png_lpips_vgg"]
        for r in comparisons
        if r["arm"] == "dense_growth"
        and r["plane"] == "clip"
        and r["scene"] in ("bicycle", "garden")
    }
    summary = {
        "views": len(per_view),
        "endpoints": len(scenes),
        "dense_growth_clip_png_vgg_minus_a0": focus,
        "next_step": "4K prefix diagnostic supported"
        if len(focus) == 2 and min(focus.values()) > 0
        else "Review scorer and scene differences before 4K",
    }
    write_json(OUT / "summary.json", summary)
    tmp = OUT / "review_4j.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in (
            "registration.json",
            "views.csv",
            "scenes.csv",
            "comparisons.csv",
            "aggregate.csv",
            "summary.json",
        ):
            z.write(OUT / file, file)
        z.write(ROOT / "protocol.json", "protocol.json")
    tmp.replace(OUT / "review_4j.zip")
    print(summary, OUT / "review_4j.zip", flush=True)


def assign(jobs, visible, env, cpus):
    devices = list(dict.fromkeys(job["device"] for job in jobs.values()))
    if len(devices) != 2 or not set(devices) <= visible:
        raise ValueError(f"Expose both original GPUs {devices}. Found {visible}")
    lanes = lane_environments(env, ["GPU-" + d for d in devices], cpus)
    for device, lane in zip(devices, lanes, strict=True):
        for key in ("NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MAX_JOBS"):
            lane[key] = lane["OMP_NUM_THREADS"]
        yield [s for s, j in jobs.items() if j["device"] == device], lane


def launch(pair):
    scenes, env = pair
    for scene in scenes:
        for arm in ARMS:
            name = f"{scene}_{arm}"
            path = OUT / (name + ".json")
            receipt = OUT / (name + ".sha256")
            if path.exists() and receipt.exists() and receipt.read_text() == sha256(path):
                print("Reusing", name, flush=True)
                continue
            print(
                "Evaluating",
                name,
                env["CUDA_VISIBLE_DEVICES"],
                env["OMP_NUM_THREADS"],
                "threads",
                flush=True,
            )
            run_logged(
                [sys.executable, "-u", str(SCRIPT), "--worker", scene, arm],
                env,
                OUT / (name + ".log"),
            )
            receipt.write_text(sha256(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        scene, arm = args.worker
        if arm not in ARMS or scene not in quality.data.ORDER[:-1]:
            raise ValueError("Invalid worker")
        worker(scene, arm)
        return
    with lock(OUT / ".lock"):
        plan = verify()
        jobs = plan["jobs"]
        args.use_current_python = True
        cpus = quality.cpus()
        _, env = configure_python(args, OUT, sha256(quality.SCRIPT), "a07-quality", [None], cpus)
        os.environ.update({k: v for k, v in env.items() if os.environ.get(k) != v})
        import pycolmap
        import torch

        if (
            str(torch.__version__) != plan["runtime"]["torch"]
            or pycolmap.__version__ != plan["runtime"]["pycolmap"]
        ):
            raise ValueError("Use the original Calypso PyTorch and pycolmap environment")
        visible = {
            str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())
        }
        pairs = list(assign(jobs, visible, env, cpus))
        prepare_scorer()
        registration = {
            "protocol": PROTOCOL,
            "evidence": EVIDENCE,
            "script": sha256(SCRIPT),
            "scorer": sha256(Path(png.__file__)),
            "revision": png.GRAPHDECO_REVISION,
            "weights": WEIGHTS,
            "tolerances": TOL,
            "devices": {s: j["device"] for s, j in jobs.items()},
        }
        path = OUT / "registration.json"
        if path.exists() and read_json(path) != registration:
            raise ValueError(f"Registration changed. Archive {OUT} before starting a new replay.")
        write_json(path, registration)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(launch, pairs))
        report(jobs)


if __name__ == "__main__":
    main()
