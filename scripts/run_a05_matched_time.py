"""Compare native and topology-frozen optimization at equal time and update budgets."""

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import statistics
import time

os.environ["GSPLAT_ORDERED_RASTER_BACKWARD"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import run_stage2_a6000 as stage2
from stage3_experiment import free_run, verified_restore
from stage3_inputs import context_for, new_run, read_json


EVENTS = ("bonsai44_first", "garden44_first")
ORDERS = (("native", "frozen"), ("frozen", "native"))
HORIZONS = (0, 100, 250, 500)


def verified_inputs(output, receipt, source):
    for name, digest in receipt["files"].items():
        if stage2.sha(source / name) != digest:
            raise ValueError(f"Changed registered input: {source / name}")
    context = context_for(output, receipt["scene"], receipt["seed"])
    if (stage2.sha(context["order_file"]) != receipt["order_sha256"]
            or context["identity"]["cameras_sha256"] != receipt["camera_sha256"]):
        raise ValueError("View manifest or camera order changed")
    settings = dict(receipt["protocol"], horizons=tuple(receipt["protocol"]["horizons"]))
    return context, stage2.Protocol(**settings)


def evaluate(run, cameras):
    rows, _ = stage2.evaluate(run, cameras)
    if [row["camera"] for row in rows] != cameras or any(
        row["region"] != "full" or not math.isfinite(row["mse"]) for row in rows
    ):
        raise ValueError("Invalid full-frame development score")
    mse = sum(row["mse"] * row["pixels"] for row in rows) / sum(row["pixels"] for row in rows)
    return {"mse": mse, "psnr_db": -10 * math.log10(max(mse, 1e-12)), "views": rows}


def timed_branch(run, checkpoint, cameras, arm, budget):
    verified_restore(run, checkpoint)
    fork_step = run.step
    initial_count = len(run.lineage.ids)
    timings, trace, scores = [], [], {}
    total = 0.0
    setup = True
    while True:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        if setup:
            if arm == "native":
                run.replay_fork()
        else:
            loss = run.update(frozen=arm == "frozen")
            if not math.isfinite(loss.item()):
                raise ValueError("Nonfinite optimization loss")
        torch.cuda.synchronize()
        total += time.perf_counter() - started
        timings.append(stage2.gpu_peaks())
        updates = run.step - fork_step
        trace.append({"updates": updates, "step": run.step, "training_seconds": total,
                      "count": len(run.lineage.ids)})
        done = total >= budget or run.step + 1 >= run.proto.updates
        if updates in HORIZONS or done:
            scores[str(updates)] = {**trace[-1], **evaluate(run, cameras)}
        if done:
            break
        setup = False
    if arm == "frozen" and any(row["count"] != initial_count for row in trace):
        raise ValueError("Frozen branch changed count")
    if any(row["count"] > run.proto.cap for row in trace):
        raise ValueError("An arm exceeded the protocol cap")
    stage2.write_json(run.path / "result.json", {
        "arm": arm, "budget_seconds": budget, "initial_count": initial_count,
        "peak_count": max(row["count"] for row in trace), "trace": trace, "scores": scores,
        "end": trace[-1], **{k: max(row[k] for row in timings) for k in timings[0]},
    })
    print(f"{run.path.parent.name} {run.path.name}: {updates} updates, "
          f"{scores[str(updates)]['psnr_db']:.4f} dB, {total:.3f} s", flush=True)


def analyze(output, protocol):
    lines = ["# A05-Abs matched-time densification diagnostic", "",
             "| Scene | Pass | Arm | Training s | Updates | End count | Dev PSNR | Gain from KEEP-100 |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    summary = {}
    for label, spec in protocol["events"].items():
        passes = []
        for repeat, order in enumerate(ORDERS, 1):
            runs = {arm: read_json(output / label / f"{repeat}_{arm}" / "result.json") for arm in order}
            frozen_100 = runs["frozen"]["scores"]["100"]["mse"]
            if not math.isclose(frozen_100, spec["keep_100_mse"], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{label}: the 100-step frozen replay changed")
            equal_updates = {}
            for horizon in HORIZONS[1:]:
                if all(str(horizon) in run["scores"] for run in runs.values()):
                    equal_updates[horizon] = (runs["native"]["scores"][str(horizon)]["psnr_db"]
                                              - runs["frozen"]["scores"][str(horizon)]["psnr_db"])
            endpoints = {}
            for arm in order:
                run = runs[arm]
                end = run["end"]
                psnr = run["scores"][str(end["updates"])]["psnr_db"]
                endpoints[arm] = psnr
                gain = psnr + 10 * math.log10(spec["keep_100_mse"])
                lines.append(f"| {spec['scene']} | {repeat} | {arm} | {end['training_seconds']:.3f} "
                             f"| {end['updates']} | {end['count']:,} | {psnr:.4f} | {gain:+.4f} |")
            passes.append({"native_minus_frozen_db": endpoints["native"] - endpoints["frozen"],
                           "equal_update_native_minus_frozen_db": equal_updates,
                           "endpoints": endpoints})
        summary[label] = {"passes": passes, "native_minus_frozen_db": statistics.mean(
            row["native_minus_frozen_db"] for row in passes)}
    lines += ["", "The native arm replayed the pending event and retained the configured densification schedule. "
              "The frozen arm suppressed the pending event and subsequent refinements. Both used the same "
              "checkpoint, camera order, optimizer and 250,000-Gaussian ceiling. Times include optimizer "
              "steps and native refinement and exclude score rendering, checkpoint restore and data loading.",
              "", "All scores pool full-frame RGB MSE over the registered development cameras. "
              "The 100-update frozen result reproduced the archived KEEP score in each pass. "
              "The official test split stayed sealed.", "", "## Native minus frozen", ""]
    for label, result in summary.items():
        lines.append(f"- **{protocol['events'][label]['scene']}** "
                     f"{result['native_minus_frozen_db']:+.4f} dB at equal time, averaging two orders.")
        for repeat, row in enumerate(result["passes"], 1):
            scores = ", ".join(f"{h} updates {v:+.4f} dB" for h, v in
                               row["equal_update_native_minus_frozen_db"].items())
            lines.append(f"  - Pass {repeat}, {scores}.")
    stage2.write_json(output / "summary.json", summary)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=stage2.REPO / "results/relocation_replication_20261129")
    args = parser.parse_args()
    output, source = args.output.resolve(), args.source.resolve()
    output.mkdir()
    protocol = {"source": str(source), "arm_orders": ORDERS, "equal_update_horizons": HORIZONS,
                "runner_sha256": stage2.sha(Path(__file__)), "events": {}}
    for label in EVENTS:
        event = source / label
        receipt = read_json(event / "input.json")
        branch_index = read_json(event / "registration" / "plan.json")
        rows = read_json(event / "branches" / "keep_1" / "distortion.json")
        if not isinstance(rows, list):
            raise ValueError("Expected per-camera archived KEEP scores")
        cameras = branch_index["views"]["dev_a"] + branch_index["views"]["dev_b"]
        keep = [row for row in rows if row["horizon"] == 100 and row["region"] == "full"
                and row["camera"] in cameras]
        if sorted(row["camera"] for row in keep) != sorted(cameras):
            raise ValueError("Incomplete archived 100-update KEEP")
        protocol["events"][label] = {
            "scene": receipt["scene"], "seed": receipt["seed"], "cameras": cameras,
            "source_receipt_sha256": stage2.sha(event / "input.json"),
            "budget_seconds": read_json(event / "native_walltime" / "cost.json")["c"]["budget_seconds"],
            "keep_100_mse": sum(row["mse"] * row["pixels"] for row in keep)
            / sum(row["pixels"] for row in keep),
        }
    stage2.write_json(output / "protocol.json", protocol)
    stage2.write_json(output / "environment.json", stage2.configure_runtime(pilot=False))
    for label, spec in protocol["events"].items():
        event = source / label
        receipt = read_json(event / "input.json")
        context, settings = verified_inputs(output, receipt, event)
        (output / label).mkdir()
        for repeat, order in enumerate(ORDERS, 1):
            for arm in order:
                run = new_run(output / label / f"{repeat}_{arm}", context, settings)
                timed_branch(run, event / "fork_pre_refine.pt", spec["cameras"], arm, spec["budget_seconds"])
                free_run(run)
                del run
    analyze(output, protocol)


if __name__ == "__main__":
    main()
