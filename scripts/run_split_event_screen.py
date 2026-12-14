"""Screen Long-Axis Split geometry at the same native A05-Abs growth event."""

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import time

os.environ["GSPLAT_ORDERED_RASTER_BACKWARD"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from gsplat.strategy.ops import remove
import run_stage2_a6000 as stage2
from run_a05_matched_time import evaluate, verified_inputs
from stage3_experiment import free_run, verified_restore
from stage3_inputs import new_run, prepare_forks, read_json


EVENTS = tuple((f"{scene}{seed}_first", scene, seed, 600)
               for seed in (44, 45) for scene in ("bonsai", "garden"))
ARMS = {
    "native": (0.45, 0.60),
    "half_distance": (0.225, 0.60),
    "higher_opacity": (0.45, 0.75),
    "both": (0.225, 0.75),
}
FOLDS = ("dev_a", "dev_b")
FULL = 100
SHORT = 10


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def replay_with_fixed_prunes(run, pruned_ids):
    """Keep native grow-then-prune order, applying the recorded native prune IDs."""
    def fixed_prune(params, optimizers, state, step, scene=None):
        drop = torch.isin(run.lineage.ids, pruned_ids)
        if int(drop.sum()) != len(pruned_ids):
            raise ValueError("Native prune IDs were absent after matched growth")
        if len(pruned_ids):
            remove(params, optimizers, state, drop, scene=scene)
        state["growth_history"][-1].update(pruned=len(pruned_ids), after=len(run.lineage.ids))
        return len(pruned_ids)

    run.strategy._prune_gs = fixed_prune
    try:
        run.replay_fork()
    finally:
        del run.strategy._prune_gs


def trajectory(path, context, settings, checkpoint, fold_views, parents, arm, updates, *, audit=False,
               fixed_prunes=None):
    run = new_run(path, context, settings)
    torch.cuda.reset_peak_memory_stats()
    begin = tick()
    verified_restore(run, checkpoint)
    restore_seconds = tick() - begin
    start_step = run.step
    initial_count = len(run.lineage.ids)
    run.strategy.split_distance, run.strategy.opacity_reduction = ARMS[arm]
    begin = tick()
    if fixed_prunes is None:
        run.replay_fork()
    else:
        replay_with_fixed_prunes(run, fixed_prunes)
    edit_seconds = tick() - begin
    grow = run.telemetry()
    if audit:
        growth_log = path / f"{start_step:05d}_split.npz"
        with np.load(growth_log) as registered:
            if not np.array_equal(np.sort(registered["parent"]), np.sort(np.tile(parents, 2))):
                raise ValueError(f"{path}: actual split parents differ from native selection")
    lineage_sha = stage2.tensor_sha({"ids": run.lineage.ids, "parents": run.lineage.parents})
    begin = tick()
    for _ in range(updates):
        loss = run.update(frozen=True).item()
        if not math.isfinite(loss):
            raise ValueError(f"{path}: nonfinite loss")
    update_seconds = tick() - begin
    ending = run.telemetry()
    if any(grow[field] != ending[field] for field in ("count", "parameter_bytes", "adam_bytes")):
        raise ValueError(f"{path}: the branch changed topology or storage after the edit")
    if ending["count"] > settings.cap or run.step != start_step + updates:
        raise ValueError(f"{path}: cap or training horizon was violated")
    begin = tick()
    folds = {fold: evaluate(run, cameras) for fold, cameras in fold_views.items()}
    score_seconds = tick() - begin
    data = {
        "arm": arm, "updates": updates, "fork_step": start_step, "pre_event_count": initial_count,
        "peak_count_bound": initial_count + len(parents), "end": ending, "lineage_sha256": lineage_sha,
        "phases": {"restore": restore_seconds, "edit": edit_seconds,
                   "update": update_seconds, "score": score_seconds},
        "scores": folds, **stage2.gpu_peaks(),
    }
    stage2.write_json(path / "result.json", data)
    free_run(run)
    return data


def select(branches, noise, guarded):
    picks = {}
    started = time.perf_counter()
    for source in FOLDS:
        scores = {arm: r["scores"][source]["mse"] for arm, r in branches.items()}
        best = min(ARMS, key=lambda a: (scores[a], a != "native", a))
        base = scores["native"]
        picks[source] = ("native" if guarded and base - scores[best] <= max(1e-6, .01 * base, noise[source])
                         else best)
    return picks, time.perf_counter() - started


def choices(full, choose_full, choose_short, noise, source, target):
    dev = {a: full[a]["scores"][target]["mse"] for a in ARMS}
    base = dev["native"]
    margin = max(1e-6, .01 * base, noise[target])
    gain, retained = base - dev[choose_full], base - dev[choose_short]
    return {
        "choose": source, "score": target, "full_choice": choose_full, "short_choice": choose_short,
        "full_gain": gain, "short_gain": retained, "threshold": margin, "signed_regret": gain - retained,
        "eligible": gain > margin, "full_harm": gain < -margin, "short_harm": retained < -margin,
        "native_mse": base, "mse_by_arm": dev,
    }


def study(root, source, fork_archive, fixed_native_prune):
    result = {}
    for num, (label, scene, seed, _) in enumerate(EVENTS):
        event = (source if seed == 44 else fork_archive) / label
        receipt = read_json(event / "input.json")
        if receipt["status"] != "ready":
            result[label] = {"state": "infeasible", "reason": "No qualifying binding event"}
            continue
        folder = root / label
        folder.mkdir(exist_ok=True)
        context, settings = verified_inputs(root, receipt, event)
        checkpoint = event / "fork_pre_refine.pt"
        fold_views = dict(zip(FOLDS, (context["dev"][::2], context["dev"][1::2])))
        with np.load(event / "fork_candidates.npz") as data:
            parents = data["ids"][data["native_selected"]]
        if len(parents) != receipt["event"]["slots"] or len(np.unique(parents)) != len(parents):
            raise ValueError(f"{label}: native parent list mismatch")
        stage2.write_json(folder / "registered_event.json", {
            "receipt_sha256": stage2.sha(event / "input.json"), "checkpoint": str(checkpoint),
            "files": receipt["files"], "view_folds": fold_views, "native_parent_ids": parents.tolist(),
            "protocol": asdict(settings),
        })
        # Alternate horizon order and reverse candidate order on the other scene in each seed.
        lengths = (FULL, SHORT) if num % 2 == 0 else (SHORT, FULL)
        arm_names = tuple(ARMS)
        if fixed_native_prune:
            alternatives = arm_names[1:]
            if num % 2:
                alternatives = alternatives[::-1]
            arms = ("native", *alternatives)
        else:
            arms = arm_names if num % 2 == 0 else arm_names[::-1]
        records, prune_setup = {}, {}
        for updates in lengths:
            records[updates] = {}
            pruned = None
            prune_setup[updates] = 0.0
            for arm in arms:
                path = folder / f"{updates}_{arm}"
                records[updates][arm] = trajectory(
                    path, context, settings, checkpoint, fold_views, parents,
                    arm, updates, audit=updates == FULL, fixed_prunes=pruned,
                )
                if fixed_native_prune and arm == "native":
                    begin = tick()
                    prune_path = path / f"{receipt['event']['step']:05d}_prune.npz"
                    if prune_path.exists():
                        with np.load(prune_path) as data:
                            pruned = torch.as_tensor(data["removed"], device="cuda")
                    else:
                        pruned = torch.empty((0,), dtype=torch.int64, device="cuda")
                    prune_setup[updates] = tick() - begin
        repeat = trajectory(folder / "native_100_repeat", context, settings, checkpoint, fold_views,
                            parents, "native", FULL)
        baseref = records[FULL]["native"]
        noise = {fold: abs(baseref["scores"][fold]["mse"] - repeat["scores"][fold]["mse"]) for fold in FOLDS}
        match_keys = ("count", "parameter_bytes", "adam_bytes", "sh_degree", "camera")
        for updates, branches in records.items():
            ref = branches["native"]
            for arm, run in branches.items():
                if (run["lineage_sha256"] != ref["lineage_sha256"]
                        or any(run["end"][key] != ref["end"][key] for key in match_keys)):
                    result[label] = {"state": "infeasible", "reason": f"Matched lineage/resources failed for {arm}"}
        if label in result:
            print(f"{label}: {result[label]}", flush=True)
            continue
        full_picks, full_rank = select(records[FULL], noise, guarded=False)
        short_picks, short_rank = select(records[SHORT], noise, guarded=True)
        comparisons = [choices(records[FULL], full_picks[a], short_picks[a], noise, a, b)
                       for a, b in (FOLDS, FOLDS[::-1])]
        rank_times = {FULL: full_rank, SHORT: short_rank}
        times = {str(h): rank_times[h] + prune_setup[h] + sum(
            sum(r["phases"].values()) for r in records[h].values())
                 for h in records}
        result[label] = {
            "state": "valid", "scene": scene, "seed": seed, "count": baseref["end"]["count"],
            "events": receipt["event"], "native_repeat_noise": noise, "comparisons": comparisons,
            "seconds": times, "speedup": times[str(FULL)] / times[str(SHORT)],
            "peak_allocated_bytes": {str(h): max(
                branch["peak_gpu_allocated_bytes"] for branch in records[h].values()) for h in records},
            "peak_reserved_bytes": {str(h): max(
                branch["peak_gpu_reserved_bytes"] for branch in records[h].values()) for h in records},
        }
        print(f"{label}: {sum(row['eligible'] for row in comparisons)}/2 material full-oracle gains, "
              f"{result[label]['speedup']:.2f}x for short continuation", flush=True)
        del context
        torch.cuda.empty_cache()
        stage2.write_json(root / "progress.json", result)
    report(root, result)


def report(root, result):
    valid = [record for record in result.values() if record["state"] == "valid"]
    complete_gate = len(valid) == len(EVENTS) and all(
        all(row["eligible"] for row in record["comparisons"]) for record in valid
    )
    rows = [row for record in valid for row in record["comparisons"]]
    eligible = [row for row in rows if row["eligible"]]
    retention = (sum(r["short_gain"] for r in eligible)
                 / sum(r["full_gain"] for r in eligible)) if eligible else None
    times = {str(h): sum(record["seconds"][str(h)] for record in valid) for h in (FULL, SHORT)}
    speedup = times[str(FULL)] / times[str(SHORT)] if valid else None
    new_harm = sum(r["short_harm"] and not r["full_harm"] for r in rows)
    summary = {
        "events": result, "full_fold_passes": len(eligible), "valid_folds": len(rows),
        "scientific_gate": complete_gate, "retention": retention, "speedup": speedup,
        "new_harms": new_harm, "seconds": times,
        "short_gate": (complete_gate and retention >= .8 and speedup >= 5 and new_harm == 0),
        "protocol_sha256": stage2.sha(root / "protocol.json"),
    }
    stage2.write_json(root / "summary.json", summary)
    pruning = ("The native arm's prune IDs are applied to every alternative."
               if read_json(root / "protocol.json")["fixed_native_prune"]
               else "Each configuration uses its own native-rule prune outcomes.")
    lines = [
        "# Event-scale Long-Axis Split continuation screen", "",
        "The four configurations apply the same native edit to the same parents. The variants change "
        "the child separation and scale rule, opacity multiplier, or both. The continuation freezes "
        "further refinements and uses the same optimizer and camera order for every configuration. "
        f"{pruning}", "",
        f"**Scientific gate {('passed' if complete_gate else 'missed')}**. "
        f"{len(eligible)}/{len(rows)} independent scoring directions cleared the material margin. "
        "The registered criterion requires both directions on all four forks.", "",
        "| Fork | Scoring fold | L0 choice | Short choice | L0 gain | Short gain | Margin |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for label, record in result.items():
        for row in record.get("comparisons", []):
            lines.append(f"| {label} | {row['score']} | {row['full_choice']} | {row['short_choice']} "
                         f"| {row['full_gain']:+.3g} | {row['short_gain']:+.3g} | {row['threshold']:.3g} |")
    lines += ["", f"Retention is {retention:.2%} over {len(eligible)} eligible directions."
              if retention is not None else "Retention is undefined because no direction qualifies.",
              f"Speedup is {speedup:.2f}× across matched candidate pools."
              if speedup is not None else "No candidate pool qualifies for timing.",
              f"The short evaluator introduced {new_harm} new material harms.",
              "Times include restore, editing, exact optimization and score rendering. Dataset preparation "
              "and audit-only work are outside both timers.", "",
              "All scored cameras are from the reserved development set. The official evaluation images "
              "stayed sealed. The two fold directions within one fork share the model state.", ""]
    bad = {label: row["reason"] for label, row in result.items() if row["state"] != "valid"}
    if bad:
        lines.extend(f"- {label} infeasible. {reason}." for label, reason in bad.items())
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=stage2.REPO / "results/relocation_replication_20261129")
    parser.add_argument("--fork-archive", type=Path, help="Reuse the verified seed-45 forks from this directory.")
    parser.add_argument("--fixed-native-prune", action="store_true",
                        help="Apply the native arm's prune set to each alternative.")
    args = parser.parse_args()
    root, source = args.output.resolve(), args.source.resolve()
    fork_archive = args.fork_archive.resolve() if args.fork_archive else root
    root.mkdir()
    protocol = {
        "events": EVENTS, "existing_fork_source": str(source), "configurations": ARMS,
        "seed45_fork_source": str(fork_archive), "fixed_native_prune": args.fixed_native_prune,
        "full_updates": FULL, "short_updates": SHORT,
        "controls": "Unmodified native event with identical parent IDs, post-edit lineage, count and storage.",
        "selection": "Rank full-frame pooled development RGB MSE on one fold. Score the choice after 100 "
                     "updates on the other fold. The short evaluator defaults to native if the source "
                     "gap is within its material margin.",
        "advancement": "Both folds at both seeds and scenes must clear the larger of 1% native MSE, "
                       "1e-6 MSE and measured native replay noise. The short evaluator must also retain "
                       "80% of eligible utility at 5x pool speedup and introduce no new material harm.",
        "timing": "Synchronized matched candidate pools at a single scored horizon including restore, "
                  "edit, optimization and selection rendering. Alternate horizon and alternative order. "
                  "If prune IDs are shared, execute the native branch first in each pool.",
        "sources": {str(file.relative_to(stage2.REPO)): stage2.sha(file) for file in (
            Path(__file__).resolve(), Path(__file__).with_name("run_a05_matched_time.py").resolve(),
            stage2.REPO / "scripts/stage3_inputs.py", stage2.REPO / "scripts/run_stage2_a6000.py",
            stage2.REPO / "gsplat/strategy/ops.py", stage2.REPO / "gsplat/strategy/budget.py",
        )},
    }
    stage2.write_json(root / "protocol.json", protocol)
    stage2.write_json(root / "environment.json", stage2.configure_runtime(pilot=False))
    if args.fork_archive is None:
        prepare_forks(root, tuple(entry for entry in EVENTS if entry[2] == 45))
    study(root, source, fork_archive, args.fixed_native_prune)


if __name__ == "__main__":
    main()
