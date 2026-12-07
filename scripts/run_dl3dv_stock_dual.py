"""Run two independent stock gsplat scene shards and combine their scores."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

from run_dl3dv_a05 import METRICS, SPLIT_URL, write_progress


def merge(output, scenes, shards, assignments, splits, steps, *, milestone=False):
    completed = {}
    for folder, assigned in zip(shards, assignments, strict=True):
        report = folder / ("step_30000/summary.json" if milestone else "summary.json")
        if not report.exists():
            continue
        summary = json.loads(report.read_text())
        if summary["scenes_requested"] != len(assigned):
            raise ValueError(f"Scene count does not match the shard: {report}")
        for row in summary["scenes"]:
            scene = row["scene"]
            if (scene not in assigned or scene in completed or row["steps"] != steps
                    or row["heldout_views"] != len(splits[scene]["heldout"])
                    or any(not math.isfinite(row[key]) for key in METRICS)):
                raise ValueError(f"Unexpected or duplicate scene {scene} in {report}")
            completed[scene] = row
    output.mkdir(parents=True, exist_ok=True)
    write_progress(output, scenes, completed)
    return len(completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--stock-python", required=True, type=Path)
    parser.add_argument("--gpus", nargs=2, default=("0", "1"), metavar=("FIRST", "SECOND"))
    parser.add_argument("--smoke", action="store_true", help="Train two updates on one scene per GPU")
    for option in ("prepared-root", "cache", "source-root"):
        parser.add_argument(f"--{option}", type=Path)
    args = parser.parse_args()
    if args.gpus[0] == args.gpus[1]:
        parser.error("Select two different GPU indices or UUIDs")
    with urlopen(SPLIT_URL, timeout=60) as source:
        splits = json.load(source)
    if len(splits) != 140:
        raise ValueError("Expected the 140 official benchmark scenes")
    scenes = list(splits)[:2] if args.smoke else list(splits)
    steps = 2 if args.smoke else 52000
    assignments = [scenes[::2], scenes[1::2]]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = output / "dual_run.json"
    settings = {"scenes": scenes, "steps": steps}
    if config.exists() and json.loads(config.read_text()) != settings:
        parser.error("Existing dual output uses a different run mode")
    config.write_text(json.dumps(settings, indent=2) + "\n")
    shards = [output / "shard_0", output / "shard_1"]
    launcher = Path(__file__).with_name("run_dl3dv_stock.py").resolve()
    common = ["--upstream", str(args.upstream.resolve()),
              "--stock-python", str(args.stock_python.absolute()), "--steps", str(steps)]
    for name in ("prepared_root", "cache", "source_root"):
        value = getattr(args, name)
        if value is not None:
            common.extend(("--" + name.replace("_", "-"), str(value.resolve())))
    workers = {}
    failed = False
    try:
        for gpu, shard, assigned in zip(args.gpus, shards, assignments, strict=True):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            options = [arg for scene in assigned for arg in ("--scene", scene)]
            log = output / f"{shard.name}.log"
            with log.open("ab") as stream:
                workers[shard.name] = subprocess.Popen(
                    [sys.executable, "-u", str(launcher), str(shard), *common, *options],
                    env=env, stdout=stream, stderr=subprocess.STDOUT,
                )
            print(f"GPU {gpu} | {len(assigned)} scenes | log: {log}", flush=True)
        while workers:
            for shard, process in list(workers.items()):
                status = process.poll()
                if status is not None:
                    failed |= status != 0
                    print(f"{shard} exited with code {status}", flush=True)
                    del workers[shard]
            if workers:
                time.sleep(2)
    finally:
        for process in workers.values():
            if process.poll() is None:
                process.terminate()
        for process in workers.values():
            process.wait()
    count = merge(output, scenes, shards, assignments, splits, steps)
    if not args.smoke:
        merge(output / "step_30000", scenes, shards, assignments, splits, 30000, milestone=True)
    print(f"Combined {count}/{len(scenes)} scenes | {output / 'summary.json'}", flush=True)
    if failed or count != len(scenes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
