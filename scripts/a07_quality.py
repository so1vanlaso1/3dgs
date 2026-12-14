"""Dataset-only A07 quality campaign. Only --run enables optimizer updates."""

import argparse
import importlib.util
import os
import random
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import a07_quality_data as data
import a07_quality_engine as engine
from a07_quality_score import report, score_scene
from run_a05_mip360 import (
    REPO,
    configure_python,
    lane_environments,
    lock,
    read_json,
    run_logged,
    sha256,
    write_json,
)

SCRIPT = Path(__file__).resolve()


def cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def bootstrap(args, root):
    # Use the existing Calypso environment when complete. A fresh machine uses a managed venv.
    packages = (
        "torch",
        "torchvision",
        "torchmetrics",
        "pycolmap",
        "nerfview",
        "splines",
        "imageio",
        "numpy",
        "scipy",
        "sklearn",
        "tyro",
        "viser",
        "ninja",
        "tensorboard",
        "cv2",
        "yaml",
        "rich",
        "tensorly",
        "jaxtyping",
        "PIL",
    )
    args.use_current_python = not args.managed and all(
        importlib.util.find_spec(x) for x in packages
    )
    print(
        "Using", sys.executable if args.use_current_python else "managed CUDA 12.8 venv", flush=True
    )
    if args.use_current_python and not importlib.util.find_spec("fused_ssim"):
        print("Using the repository's PyTorch SSIM fallback on both lanes.", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    python, env = configure_python(args, root, sha256(SCRIPT), "a07-quality", [None], cpus())
    cmd = [str(python), "-u", str(SCRIPT), *sys.argv[1:], "--ready"]
    return subprocess.call(cmd, env=env)


def scene_arms(scene):
    # Rotate suffix order between scenes. Each process restores the same saved prefix.
    arms = list(engine.CONTRAST)
    random.Random(42 + data.ORDER.index(scene)).shuffle(arms)
    return ["a0", "prefix", *arms]


def run_campaign(root, jobs, lanes, check):
    stop = threading.Event()
    mutex = threading.Lock()
    scored = {}

    def launch(scene, arm, env, dry=False):
        folder = root / scene / arm
        if not dry:
            if (folder / "completed.json").exists():
                print("Reusing", scene, arm, flush=True)
                return
            if folder.exists() and not (folder / "trained.json").exists():
                folder.rename(folder.with_name(f"{arm}_partial_{uuid4().hex[:10]}"))
        label = "check" if dry else arm
        print(
            f"Starting {scene}/{label} on GPU {env['CUDA_VISIBLE_DEVICES']} with {env['OMP_NUM_THREADS']} CPU threads",
            flush=True,
        )
        cmd = [
            sys.executable,
            "-u",
            str(SCRIPT),
            "--output",
            str(root),
            "--check" if dry else "--run",
            "--worker",
            scene,
            arm,
        ]
        run_logged(cmd, env, root / f"{scene}_{label}.log", stopping=stop)

    def lane(device, env):
        try:
            for scene, job in jobs.items():
                if job["device"] != device:
                    continue
                for arm in scene_arms(scene):
                    if stop.is_set():
                        return
                    launch(scene, arm, env)
                with mutex:
                    scored[scene] = score_scene(root, scene, job)
                    report(root, scored, jobs)
        except BaseException:
            stop.set()
            raise

    # Warm extension builds and LPIPS downloads serially before the lanes overlap.
    for device, env in lanes:
        first = next((scene for scene, job in jobs.items() if job["device"] == device), None)
        if first:
            launch(first, "uniform", env, True)
    if check:
        print("Frozen GPU checks passed. No optimizer steps.")
        return
    pool = ThreadPoolExecutor(max_workers=len(lanes))
    try:
        futures = [pool.submit(lane, device, env) for device, env in lanes]
        for future in futures:
            future.result()
    finally:
        stop.set()
        pool.shutdown(wait=True)
    if set(scored) != set(jobs):
        raise RuntimeError("Campaign incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "data")
    parser.add_argument("--output", type=Path, default=REPO / "results/a07_quality")
    parser.add_argument("--scenes", choices=data.ORDER, nargs="+")
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("run", "plan", "check", "score"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument(
        "--managed", action="store_true", help="Force managed CUDA 12.8 environment"
    )
    parser.add_argument("--ready", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker:
        scene, arm = args.worker
        if not (args.run or args.check) or arm not in engine.ARMS or scene not in data.ORDER:
            raise ValueError("Invalid worker")
        engine.worker(root, scene, arm, args.check)
        return 0
    if (args.run or args.check) and not args.ready:
        return bootstrap(args, root)
    with lock(root / ".lock"):
        path = root / "protocol.json"
        if args.score:
            jobs = read_json(path)["jobs"]
            report(root, {s: score_scene(root, s, j) for s, j in jobs.items()}, jobs)
            return 0
        if args.plan:
            plan = data.register(root, args.data.resolve(), args.scenes, ["lane0", "lane1"])
            print({k: v["device"] for k, v in plan["jobs"].items()})
            return 0
        import pycolmap
        import torch

        tokens = engine.a.visible_gpu_ids()[:2]
        devices = [str(torch.cuda.get_device_properties(i).uuid) for i in range(len(tokens))]
        if len(set(devices)) != len(tokens) or not tokens or (args.run and len(tokens) != 2):
            raise RuntimeError("--run needs two distinct visible CUDA GPUs")
        envs = lane_environments(os.environ, tokens, cpus())
        arch = sorted(
            {".".join(map(str, torch.cuda.get_device_capability(i))) for i in range(len(tokens))}
        )
        for env in envs:
            env["TORCH_CUDA_ARCH_LIST"] = ";".join(arch)
            for key in ("NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MAX_JOBS"):
                env[key] = env["OMP_NUM_THREADS"]
        plan = data.register(root, args.data.resolve(), args.scenes, devices)
        plan["runtime"] = {
            "torch": str(torch.__version__),
            "pycolmap": pycolmap.__version__,
            "cpus": cpus(),
            "fused_ssim": importlib.util.find_spec("fused_ssim") is not None,
        }
        write_json(root / "preflight.json", plan)
        if args.run and path.exists():
            if read_json(path) != plan:
                raise ValueError("Registration changed. Restore inputs or choose a new --output.")
        elif args.run:
            write_json(path, plan)
        print("GPU assignments", {k: v["device"] for k, v in plan["jobs"].items()}, flush=True)
        run_campaign(root, plan["jobs"], list(zip(devices, envs, strict=True)), args.check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
