"""Prepare and run the local CounterfactualGS Stage 3 study."""

import argparse
import os
from pathlib import Path
import time
import traceback

import torch
import run_stage2_a6000 as stage2

from stage3_inputs import REGISTRATION, prepare_forks, read_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("phase", choices=("prepare", "register", "run", "analyze"))
    args = cli.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    status = root / f"{args.phase}_status.json"
    if status.is_file() and read_json(status)["status"] == "completed":
        raise SystemExit(f"Phase {args.phase} already completed in {root}")
    started = time.perf_counter()
    try:
        stage2.write_json(status, {"status": "running", "pid": os.getpid()})
        if args.phase == "analyze":
            from analyze_stage3 import analyze

            result = analyze(root)
        else:
            os.environ["GSPLAT_ORDERED_RASTER_BACKWARD"] = "1"
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            hardware = stage2.configure_runtime(pilot=False)
            if not torch.are_deterministic_algorithms_enabled():
                raise RuntimeError("Ordered deterministic backward is required")
            stage2.write_json(root / f"{args.phase}_environment.json", hardware)
            if args.phase == "prepare":
                stage2.write_json(root / "protocol.json", REGISTRATION)
                prepare_forks(root)
            else:
                device = hardware["device_uuid"]
                with stage2.sample_gpu(root, device):
                    if args.phase == "register":
                        from stage3_experiment import register

                        register(root)
                    else:
                        from stage3_experiment import run_study

                        run_study(root)
                (root / "gpu_samples.csv").replace(root / f"{args.phase}_gpu_samples.csv")
            result = {}
        stage2.write_json(status, {"status": "completed", "seconds": time.perf_counter() - started, **result})
    except Exception:
        stage2.write_json(status, {"status": "failed", "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()

