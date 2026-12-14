"""Run the matched A06 development ablations or a frozen nine-scene benchmark."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess

from run_a05_mip360 import (
    INDOOR, QUALITY, REPO, SCENES, SOURCES, check_lanes, configure_python,
    execute, lane_environments, lock, prepare_scene, read_json, sha256, write_csv, write_json,
)


PILOT_SCENES = ("room", "bicycle", "garden")
PILOT_ARMS = ("a05_abs", "a06_a", "a06_b", "a06_c", "a06_d")
ADAPTIVE_ARMS = ("a06", "a06_persistent")
A06_ARMS = (*PILOT_ARMS, *ADAPTIVE_ARMS)
ACCELERATION_ARMS = (
    "a06_fused", "a06_less_scoring", "a06_sparse", "a06_visible", "a06_converged",
)


def make_job(scene, arm, seed, smoke, profile, benchmark, max_gaussians=None):
    steps = 140 if smoke else 30_000
    cap = 160_000 if smoke else 400_000
    recycle = arm not in ("a05_abs", "a06_b")
    multiview = arm not in ("a05_abs", "a06_a")
    options = {}
    if multiview:
        options.update(multiview_weight=1.0, multiview_min_views=3,
                       multiview_min_windows=2, multiview_min_error=0.05,
                       multiview_min_fraction=0.35, contribution_pruning=recycle)
    if arm == "a06_fused":
        options["fused_recycling"] = True
    if arm == "a06_converged":
        options["converged_refresh_every"] = 5
    if profile:
        options["profile_start_iter"] = 25 if smoke else 2500
    if smoke:
        eval_steps = [41, 111, steps]
        refine_start, refine_stop, refine_every = 0, 111, 10
    else:
        eval_steps = [1000, 3000, 7000, 15000, 20001, steps]
        refine_start, refine_stop, refine_every = 500, 15000, 100
    if arm == "a06_d":
        cap = 240_000 if smoke else 600_000
        schedule = [[50, cap], [80, 200_000], [110, 160_000]] if smoke else [
            [10_000, cap], [15_000, 500_000], [20_000, 400_000],
        ]
        options.update(compression_schedule=schedule, compression_peak_iter=30 if smoke else 3000)
        refine_stop = schedule[-1][0] + 1
    if arm in ADAPTIVE_ARMS:
        quality_first = arm == "a06"
        cap = max_gaussians if max_gaussians is not None else (
            240_000 if smoke else 1_200_000 if quality_first else 900_000
        )
        warmup_count = min(cap, 120_000 if smoke else 450_000 if quality_first else 300_000)
        options["adaptive_warmup"] = [30 if smoke else 3000, warmup_count]
        if quality_first:
            options.update(adaptive_candidate_fraction=0.5, adaptive_growth_fraction=0.025)
        if not smoke:
            refine_stop = 20_001
    if (multiview or arm == "a06_a") and not benchmark:
        options["split_probe_pixels"] = 512
    return dict(
        id=f"{scene}_{arm}_s{seed}", arm=arm, scene=scene, factor=2 if scene in INDOOR else 4,
        seed=seed, cap=cap, steps=steps, eval_steps=eval_steps,
        refine_start=refine_start, refine_stop=refine_stop, refine_every=refine_every,
        reset_every=3000, score_every=(4 if smoke else 20) if arm == "a06_less_scoring"
        else (2 if smoke else 10),
        development_every=None if benchmark else 8,
        optimizer="sparse" if arm == "a06_sparse" else
        "visible" if arm in ("a06_visible", "a06_converged") else "adam",
        recycling=dict(
            recycle_fraction=0.0025, recycle_start_iter=30 if smoke else 2500,
            recycle_min_views=3, recycle_max_coverage=1e-5,
        ) if recycle else {},
        allocation=options,
    )


def publish(root, jobs, records, errors):
    rows = []
    for job in jobs:
        job_id = job["id"]
        keys = ("scene", "arm", "seed")
        row = {key: job[key] for key in keys}
        row["status"] = "complete" if job_id in records else "failed" if job_id in errors else "pending"
        row["error"] = errors.get(job_id, "")
        if job_id in records:
            result = records[job_id]
            row.update(result["metrics"][-1])
            for key in ("peak_gaussians", "binding_events", "recycled", "compressed",
                        "compression_protected_removed", "persistent_selected",
                        "split_residual_pairs", "wall_seconds"):
                row[key] = result[key]
            for key in ("adaptive_expansions", "final_gaussian_ceiling"):
                if key in result:
                    row[key] = result[key]
        rows.append(row)
    write_csv(root / "per_scene.csv", rows)
    expected = {(job["scene"], job["seed"]) for job in jobs}
    aggregates = []
    for arm in dict.fromkeys(job["arm"] for job in jobs):
        completed = [r for r in rows if r["arm"] == arm and r["status"] == "complete"]
        if {(r["scene"], r["seed"]) for r in completed} == expected:
            aggregates.append({"arm": arm, "runs": len(completed), **{
                key: mean(r[key] for r in completed) for key in (
                    *QUALITY, "gaussians", "peak_gaussians", "training_seconds", "peak_allocated_bytes",
                )
            }})
    write_csv(root / "aggregates.csv", aggregates)
    write_json(root / "summary.json", {
        "planned": len(jobs), "complete": len(records), "errors": errors, "aggregates": aggregates,
    })


def matched_identity(root, job, result):
    folder = root / "runs" / job["id"]
    with (folder / "stats" / f"views_{job['steps']:05}.csv").open(newline="", encoding="utf-8") as stream:
        views = [(row["name"], row["width"], row["height"], row["decoded_rgb_sha256"])
                 for row in csv.DictReader(stream)]
    if job["development_every"] is not None:
        split = read_json(folder / "development_split.json")
        if (any(set(split[left]) & set(split[right]) for left, right in (
            ("train", "development"), ("train", "test"), ("development", "test")
        )) or [row[0] for row in views] != split["development"]):
            raise ValueError(f"Incorrect development split in {folder}")
    else:
        split = None
    return (
        result["initial_sha256"], result["camera_sequence_sha256"],
        result["dataset_sha256"], split, views,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=REPO / "data")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--cpu-workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenes", nargs="+", choices=SCENES,
                        help="Select scenes, including a subset of the official benchmark")
    parser.add_argument("--arms", nargs="+", choices=(*A06_ARMS, *ACCELERATION_ARMS))
    parser.add_argument("--max-gaussians", type=int,
                        help="Hard upper limit for adaptive A06 (default: 1200000 for a06)")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--use-current-python", action="store_true")
    parser.add_argument("--benchmark-arm", choices=A06_ARMS,
                        help="Run this arm on the official split, with all nine scenes by default")
    args = parser.parse_args()
    if args.cpu_workers < 1 or "," in args.gpu:
        parser.error("Select one GPU and a positive CPU worker count")
    benchmark = args.benchmark_arm is not None
    if benchmark and (args.arms or args.profile or args.smoke):
        parser.error("--benchmark-arm selects one arm and disables smoke mode and profiling")
    scenes = args.scenes or (SCENES if benchmark else ("bicycle",) if args.smoke else PILOT_SCENES)
    arms = (args.benchmark_arm,) if benchmark else args.arms or PILOT_ARMS
    if args.max_gaussians is not None and (args.max_gaussians < 1 or not set(arms).intersection(ADAPTIVE_ARMS)):
        parser.error("--max-gaussians must be positive and requires an adaptive A06 arm")
    if len(set(scenes)) != len(scenes) or len(set(arms)) != len(arms):
        parser.error("Scene and arm selections must be unique")
    jobs = [make_job(scene, arm, args.seed, args.smoke, args.profile, benchmark, args.max_gaussians)
            for scene in scenes for arm in arms]
    if args.plan:
        print(json.dumps({"runs": len(jobs), "jobs": jobs}, indent=2))
        return 0

    mode = ("benchmark" if set(scenes) == set(SCENES) else "benchmark_subset") if benchmark else (
        "smoke" if args.smoke else "pilot"
    )
    root = (args.out or REPO / "results" / f"a06_mip360_{mode}").resolve()
    root.mkdir(parents=True, exist_ok=True)
    with lock(root / ".campaign.lock"):
        sources = {name: sha256(REPO / name) for name in (
            *SOURCES, "scripts/run_a06_mip360.py", "gsplat/optimizers/selective_adam.py",
        )}
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        protocol = dict(revision=revision, sources=sources, mode=mode, jobs=jobs,
                        gpu=args.gpu, cpu_workers=args.cpu_workers)
        protocol_path = root / "protocol.json"
        if protocol_path.is_file() and read_json(protocol_path) != protocol:
            raise ValueError("This output has a different protocol. Choose a fresh --out.")
        write_json(protocol_path, protocol)
        source_hash = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        selectors = [args.gpu]
        python, env = configure_python(args, root, source_hash, revision, selectors, args.cpu_workers)
        lanes = lane_environments(env, selectors, args.cpu_workers)
        gpu, = check_lanes(python, selectors, lanes, root)
        lane = {key: gpu[key] for key in ("gpu_selector", "cpu_threads")}
        prepared, records, errors, matched = {}, {}, {}, {}
        for job in jobs:
            scene = job["scene"]
            try:
                if scene not in prepared:
                    prepared[scene] = prepare_scene(
                        scene, job["factor"], args.dataset_root.resolve(), root, python, lanes[0], None,
                    )
                data, data_hash = prepared[scene]
                result = execute(job, data, root, python, lanes[0], data_hash, lane, None)
                identity = matched_identity(root, job, result)
                if matched.setdefault(scene, identity) != identity:
                    raise ValueError("Initialization, camera sequence, or validation inputs differ across arms")
                records[job["id"]] = result
            except (OSError, ValueError, RuntimeError) as exc:
                errors[job["id"]] = str(exc)
                print(f"{job['id']}: {exc}", flush=True)
            publish(root, jobs, records, errors)
        print(f"Completed {len(records)}/{len(jobs)}. Results: {root}", flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
