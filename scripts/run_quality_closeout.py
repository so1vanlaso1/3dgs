"""One descriptive C3 benchmark after the negative 4AC and 4AD decisions."""

import argparse
import importlib.util
import os
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import run_quality_4ad as ad
from run_quality_4ad import (
    REFERENCE,
    REPO,
    ac,
    j,
    lock,
    official,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
    y,
)

OUT = REPO / "results/a07_closeout"
SCRIPT = Path(__file__).resolve()
PINS = {
    "registration.json": "914db41177ef8b3cbdad0fe134e02dbf8614192aef16b7627b83b270c1c7e3e7",
    "freeze.json": "32255894ff809ab0f29d96716edb3f8a79957c54531a8ec98c3bf8bbb323d46a",
    "summary.json": "974ff58aa7f40fa13545cbc97e6598f0ae1a0c56e6001d3423c5de8a15d3d112",
    "comparisons.csv": "2b60581ce63541c9a750066871544fcb95dca4d2531e26e9d1f5117fa125b25b",
}
PURPOSE = "Descriptive official measurement only. Both development gates failed."


def prepare(run):
    for name, h in PINS.items():
        if sha256(ad.OUT / name) != h:
            raise ValueError(f"Unexpected 4AD evidence {name}")
    plan, old = ad.verify(False)
    for root in (ac.OUT, ad.OUT):
        if read_json(root / "freeze.json")["winner"] is not None:
            raise ValueError("Expected negative development decisions")
    if run:
        for s in y.SCENES:
            data = y.inputs(s) / s
            info = read_json(y.inputs(s) / "datasets" / f"{s}.json")
            for n, h in info["prepared"].items():
                if sha256(data / "sparse/0" / n) != h:
                    raise ValueError(f"Changed reconstruction for {s}")
            for row in info["views"]:
                if sha256(data / "images" / row["name"]) != row["sha256"]:
                    raise ValueError(f"Changed image in {s}")
    reg = dict(
        purpose=PURPOSE,
        recipe=REFERENCE,
        development_pass=False,
        source=sha256(SCRIPT),
        pins=PINS,
        seed=42,
        updates=21000,
        scorer=j.png.GRAPHDECO_REVISION,
        runtime=plan["runtime"],
        examples="first, middle, last in camera order",
        variants={},
        **{k: old[k] for k in ("common", "configs", "profiles", "devices")},
    )
    ac.save_once(OUT / "registration.json", reg, run)
    saved = OUT / "comparisons.csv"
    if run and not saved.exists():
        shutil.copyfile(ad.OUT / saved.name, saved)
    if sha256(saved) != PINS[saved.name]:
        raise ValueError("Changed development evidence")
    # The shared official worker calls the requested arm 'winner'. This is a
    # separate, single-arm measurement and never changes a development freeze.
    frozen = {
        "purpose": PURPOSE,
        "development_pass": False,
        "winner": REFERENCE,
        "arms": [REFERENCE],
        "registration": sha256(OUT / "registration.json"),
        "comparisons": sha256(saved),
    }
    ac.save_once(OUT / "freeze.json", frozen, run)
    return plan, reg, frozen


def examples(root, refs, work=None):
    folder = root / "examples"
    if work is not None:
        folder.mkdir(exist_ok=True)
    paths = []
    for i in (0, len(refs) // 2, len(refs) - 1):
        path = folder / f"{i:04d}.png"
        if work is not None:
            shutil.copyfile(work / "renders" / path.name, path)
        if sha256(path) != refs[i]["pair_sha256"]:
            raise ValueError(f"Changed example {path}")
        paths.append(path)
    return paths


def worker(scene):
    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan, reg, _ = prepare(False)
    job = plan["jobs"][scene]
    dev = torch.cuda.get_device_properties(0)
    if str(dev.uuid) != job["device"] or job["device"] != reg["devices"][scene]:
        raise ValueError("Wrong GPU")
    root = OUT / "official" / scene
    root.mkdir(exist_ok=True, parents=True)
    ac.save_once(
        root / "hardware.json",
        {
            "gpu": dev.name,
            "uuid": str(dev.uuid),
            "bytes": dev.total_memory,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "threads": torch.get_num_threads(),
        },
        True,
    )
    replay = j.replay

    def capture(r, folder, rec, mode, work, metrics):
        refs = replay(r, folder, rec, mode, work, metrics)
        examples(root, refs, work)
        return refs

    # Preserve three scored pairs before the temporary render directory closes.
    # One scene per subprocess, with no changes to the training or scoring code.
    with patch.object(j, "replay", capture):
        official.worker(OUT, scene, job, reg)
    examples(root, read_json(root / "score/replay.json"))


def report(reg, frozen):
    files = [OUT / n for n in ("registration.json", "freeze.json", "comparisons.csv")]
    summary = official.report(OUT, frozen, reg, files)
    views = []
    timings = []
    for s in y.SCENES:
        root = OUT / "official" / s
        refs = read_json(root / "score/replay.json")
        if read_json(root / "hardware.json")["uuid"] != reg["devices"][s]:
            raise ValueError("Changed device record")
        files.extend([root / "hardware.json", *examples(root, refs)])
        views.extend(dict(scene=s, index=i, **r) for i, r in enumerate(refs))
        for name in ("shared", "common", "tail/shared", "short"):
            rec = read_json(root / name / "trained.json")
            counts = [
                v["compute_processes"]
                for v in rec["telemetry"]
                if v.get("compute_processes") is not None
            ]
            timings.append(
                {
                    "scene": s,
                    "phase": name,
                    "end": rec["updates"],
                    "seconds": rec["seconds"],
                    "peak_bytes": rec["peak_bytes"],
                    "gaussians": rec["gaussians"],
                    "samples": len(counts),
                    "max_processes": max(counts, default=None),
                }
            )
    if len(views) != 246:
        raise ValueError(f"Expected 246 official targets, got {len(views)}")
    write_csv(OUT / "views.csv", views)
    write_csv(OUT / "phases.csv", timings)
    write_json(
        OUT / "summary.json",
        {
            "purpose": PURPOSE,
            "development_pass": False,
            "recipe": REFERENCE,
            "new_updates": 189000,
            "official": summary,
        },
    )
    files.extend([OUT / n for n in ("views.csv", "phases.csv", "summary.json")])
    tmp = OUT / "review_closeout.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            if p.suffix not in (".csv", ".json", ".sha256", ".png"):
                raise ValueError(p)
            z.write(p, p.relative_to(OUT).as_posix())
    tmp.replace(OUT / "review_closeout.zip")
    print(PURPOSE, summary["mean"], OUT / "review_closeout.zip", flush=True)


def launch(args, plan):
    cpus = j.quality.cpus()
    args.use_current_python = True
    _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-closeout", [None], cpus)
    env["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache/a07_4t_extensions")
    env["NUM_CHANNELS"] = "3,4"
    os.environ.update(env)
    import pycolmap
    import torch

    runtime = {
        "torch": str(torch.__version__),
        "pycolmap": pycolmap.__version__,
        "cpus": cpus,
        "fused_ssim": importlib.util.find_spec("fused_ssim") is not None,
    }
    if runtime != plan["runtime"]:
        raise ValueError(f"Expected {plan['runtime']}, got {runtime}")
    visible = {
        str(torch.cuda.get_device_properties(i).uuid)
        for i in range(torch.cuda.device_count())
    }
    lanes = list(j.assign(plan["jobs"], visible, env, cpus))
    if sorted(s for scenes, _ in lanes for s in scenes) != sorted(y.SCENES):
        raise ValueError("Wrong assignment")
    j.prepare_scorer()

    def lane(pair):
        scenes, environment = pair
        for s in scenes:
            if (OUT / "official" / s / "score/complete.sha256").exists():
                continue
            print("Measuring", s, flush=True)
            run_logged(
                [sys.executable, "-u", str(SCRIPT), "--run", "--worker", s],
                environment,
                OUT / f"{s}.log",
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lane, lanes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", choices=y.SCENES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if not args.run:
            parser.error("Worker requires --run")
        with lock(OUT / (args.worker + ".lock")):
            worker(args.worker)
        return
    with lock(OUT / ".lock"):
        plan, reg, frozen = prepare(args.run)
        if args.run:
            launch(args, plan)
        report(reg, frozen)


if __name__ == "__main__":
    main()
