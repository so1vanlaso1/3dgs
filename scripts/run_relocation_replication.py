"""Screen fixed-count 16-Gaussian relocation on two fresh CF-001 forks."""

import argparse
from itertools import combinations
import json
import math
import os
from pathlib import Path

import numpy as np

from analyze_stage3 import independently_read_event, pool, stage3_threshold, table_of
import run_stage2_a6000 as stage2
from stage3_experiment import make_plan, register, run_study
from stage3_inputs import (
    HORIZONS, PRIMARY, PRACTICAL_ABSOLUTE, USEFUL_FULL_IMAGE_FRACTION, prepare_forks, read_json,
)


EVENTS = (("bonsai44_first", "bonsai", 44, 600), ("garden44_first", "garden", 44, 600))
SCALE = 16
REPEATS = ("keep_1", "keep_2", "keep_3")
FOLDS = ("dev_a", "dev_b")
PROTOCOL = {
    "name": "CF-001 fixed-count relocation replication screen",
    "registered_local_date": "2026-11-29",
    "events": [list(event) for event in EVENTS],
    "event_search_end_exclusive": 2400,
    "minimum_available_growth_slots": 64,
    "region_size": SCALE,
    "region_order": ["native", "residual"],
    "target_rule": "Reuse Stage 3 CF-001B's first native and distinct residual groups among local donor matches.",
    "donor_rule": "Reuse Stage 3 unique local low-opacity donors within 0.25 normalized units. No scene-wide fallback.",
    "actions": ["KEEP", "RELOCATE", "PRUNE+SPLIT"],
    "matched_state": "Same pre-refinement fork, live count, parameter and Adam bytes, SH schedule, camera order, and update count.",
    "mask_rule": "Reuse the fixed Stage 3 recipient and donor footprint union per region. Score donor-only and unrelated masks as diagnostics.",
    "keep_repeats": 3,
    "horizons": list(HORIZONS),
    "primary_horizon": PRIMARY,
    "development_folds": "Original Stage 3 reserved views and alternating camera-ID folds. Exclude official test RGB from decode, optimization and scoring.",
    "gain_rule": "RELOCATE must beat each control by more than max(1e-6, 1% of KEEP regional MSE, maximum pairwise KEEP MSE difference).",
    "harm_rule": "RELOCATE full-frame MSE may increase by at most max(1e-6, 1% of KEEP full-frame MSE).",
    "decision_rule": "At 100 updates, at least one frozen region in each scene must pass both folds. Expand only if both scenes pass.",
    "wall_time_diagnostic": "Run the native continuation for the summed measured time of distinct branch trials including scoring, with the existing 180-second cap.",
}


def replication_plan(run, native, receipt, context, location):
    source = make_plan(run, native, receipt, context, location)
    targets = [row for row in source["comparisons"].values() if row["type"] == "b" and row["scale"] == SCALE]
    if len(targets) != len(PROTOCOL["region_order"]):
        raise ValueError(f"{receipt['label']}: expected two feasible matched size-16 regions")
    branches, comparisons, masks = {}, {}, {}
    keep_regions = []
    for proposal, row in zip(PROTOCOL["region_order"], targets):
        target, unrelated = row["target"], row["unrelated"]
        relocation = row["policies"]["relocate"]
        replacement = f"replace_{relocation.removeprefix('relocate_')}"
        donor = f"donor_{target}"
        edit = source["branches"][relocation]
        regions = [target, unrelated, donor]
        masks[target] = source["masks"][target]
        masks[donor] = {"recipients": [], "donors": edit["donors"]}
        branches[relocation] = {**edit, "regions": regions}
        branches[replacement] = {**edit, "operation": "replace", "regions": regions}
        keep_regions.extend(regions)
        comparisons[proposal] = {
            "type": "c", "scale": SCALE, "keep": REPEATS[0], "relocation": relocation,
            "candidates": [relocation, replacement], "control": replacement,
            "target": target, "donor": donor, "unrelated": unrelated,
        }
    for name in REPEATS:
        branches[name] = {**source["branches"][name], "regions": sorted(set(keep_regions))}
    return {
        **source, "views": {fold: source["views"][fold] for fold in FOLDS},
        "branches": branches, "comparisons": comparisons, "masks": masks,
    }


def verify_actions(directory, plan, receipt):
    """Read saved edit lineages and verify that both edits used the registered rows."""
    for name, spec in plan["branches"].items():
        branch = directory / "branches" / name
        action_log = branch / "actions.jsonl"
        actions = [json.loads(line) for line in action_log.read_text().splitlines()] if action_log.exists() else []
        expected = {"keep": [], "relocate": ["relocate"], "replace": ["prune", "split"]}[spec["operation"]]
        if ([row["action"] for row in actions] != expected or
                any(row["step"] != receipt["event"]["step"] for row in actions)):
            raise ValueError(f"Unexpected lineage actions in {branch}")
        for row in actions:
            with np.load(branch / row["ids_file"]) as saved:
                if row["action"] in ("relocate", "prune"):
                    if sorted(saved["removed"].tolist()) != sorted(spec["donors_ids"]):
                        raise ValueError(f"Donor lineage mismatch in {branch}")
                if row["action"] in ("relocate", "split"):
                    parents = spec["recipients_ids"] * (2 if row["action"] == "split" else 1)
                    if sorted(saved["parent"].tolist()) != sorted(parents):
                        raise ValueError(f"Recipient lineage mismatch in {branch}")


def measure_fold(cameras, horizon, spec, tables):
    keep, move, replace = (spec[key] for key in ("keep", "relocation", "control"))
    region = spec["target"]
    keep_mse, pixels = pool(tables[keep], cameras, horizon, region)
    if not pixels:
        return {"horizon": horizon, "pixels": 0, "pass": False}
    repeat_mse = [pool(tables[name], cameras, horizon, region)[0] for name in REPEATS]
    noise = max(abs(a - b) for a, b in combinations(repeat_mse, 2))
    move_mse = pool(tables[move], cameras, horizon, region)[0]
    replace_mse = pool(tables[replace], cameras, horizon, region)[0]
    threshold = max(noise, stage3_threshold(keep_mse))
    diagnostics = {}
    for name in ("full", spec["donor"], spec["unrelated"]):
        base, support = pool(tables[keep], cameras, horizon, name)
        diagnostics[name] = (
            {"pixels": support, "keep_mse": base, "relocation_mse": pool(tables[move], cameras, horizon, name)[0],
             "prune_split_mse": pool(tables[replace], cameras, horizon, name)[0]} if support else None
        )
    full = diagnostics["full"]
    full_harm_threshold = max(PRACTICAL_ABSOLUTE, USEFUL_FULL_IMAGE_FRACTION * full["keep_mse"])
    full_harm = full["relocation_mse"] - full["keep_mse"] > full_harm_threshold
    return {
        "horizon": horizon, "pixels": pixels, "keep_mse": keep_mse, "relocation_mse": move_mse,
        "prune_split_mse": replace_mse, "gain_vs_keep": keep_mse - move_mse,
        "gain_vs_prune_split": replace_mse - move_mse, "threshold": threshold, "keep_noise": noise,
        "full_frame_harm": full_harm, "full_frame_harm_threshold": full_harm_threshold,
        "diagnostics": diagnostics,
        "pass": keep_mse - move_mse > threshold and replace_mse - move_mse > threshold and not full_harm,
    }


def analyze(root):
    registration = read_json(root / "registration.json")
    if stage2.sha(root / "protocol.json") != registration["protocol_sha256"]:
        raise ValueError("Protocol changed after registration")
    summaries = {}
    for label, scene, seed, _ in EVENTS:
        event = root / label
        registered = registration["events"][label]
        for file, key in (("input.json", "input_sha256"), ("registration/plan.json", "plan_sha256"),
                          ("registration/masks.npz", "masks_sha256")):
            if stage2.sha(event / file) != registered[key]:
                raise ValueError(f"{label}: registered {file} changed")
        plan = read_json(event / "registration/plan.json")
        receipt = read_json(event / "input.json")
        split = read_json(root / f"inputs_{scene}/splits.json")
        a, b = (set(plan["views"][fold]) for fold in FOLDS)
        official = set(split["official_test"])
        optimization = set(split["optimization"])
        if (a & b or a | b != set(split["structural_validation"]) or
                (a | b) & (official | optimization) or official & optimization):
            raise ValueError(f"{label}: registered camera roles overlap or differ")
        metadata, tables = independently_read_event(event, plan, receipt, registered)
        verify_actions(event, plan, receipt)
        for key in ("count", "parameter_bytes", "adam_bytes", "sh_degrees"):
            if any(row[key] != metadata[REPEATS[0]][key] for row in metadata.values()):
                raise ValueError(f"{label}: matched {key} check failed")
        if any(set(row["camera_trace"]) - optimization for row in metadata.values()):
            raise ValueError(f"{label}: training visited a reserved camera")
        regions = {}
        for name, spec in plan["comparisons"].items():
            edit, control = (plan["branches"][spec[key]] for key in ("relocation", "control"))
            for key in ("recipients_ids", "donors_ids"):
                if len(set(edit[key])) != SCALE or edit[key] != control[key]:
                    raise ValueError(f"{label}/{name}: unmatched {key}")
            folds = {fold: [measure_fold(plan["views"][fold], h, spec, tables) for h in HORIZONS] for fold in FOLDS}
            regions[name] = {"target": spec["target"], "folds": folds,
                             "pass": all(next(row["pass"] for row in rows if row["horizon"] == PRIMARY)
                                         for rows in folds.values())}
        walltime = event / "native_walltime"
        native = read_json(walltime / "cost.json")["c"]
        native_table = table_of(read_json(walltime / "distortion_c.json"))
        native_mse, _ = pool(native_table, sorted(a | b), 0, "full")
        summaries[label] = {
            "scene": scene, "seed": seed, "event": receipt["event"], "regions": regions,
            "pass": any(row["pass"] for row in regions.values()), "branch_count": len(metadata),
            "matched_count": metadata[REPEATS[0]]["count"], "matched_parameter_bytes": metadata[REPEATS[0]]["parameter_bytes"],
            "matched_adam_bytes": metadata[REPEATS[0]]["adam_bytes"], "sealed_views": len(official),
            "peak_branch_allocated_bytes": max(row["peak_gpu_allocated_bytes"] for row in metadata.values()),
            "native_walltime": {**native, "development_full_mse": native_mse,
                                "development_full_psnr_db": -10 * math.log10(native_mse)},
        }
    passed = all(row["pass"] for row in summaries.values())
    result = {"pass": passed, "decision": "expand_replication" if passed else "close_relocation_line",
              "registered_protocol_sha256": registration["protocol_sha256"], "events": summaries}
    stage2.write_json(root / "summary.json", result)
    write_report(root, result)


def write_report(root, result):
    report = ["# Fixed-count relocation replication", "",
              ("**Decision. Expand fixed-count replication.**" if result["pass"] else
               "**Decision. Close the tested 16-Gaussian relocation line.**"), "",
              "Measured after 100 updates. Positive MSE gains favor relocation. Each row must beat both controls beyond the registered margin and avoid material full-frame harm.", "",
              "| Scene | Region | Fold | Gain vs KEEP | Gain vs PRUNE+SPLIT | Margin | Full-frame harm | Pass |",
              "| --- | --- | --- | ---: | ---: | ---: | --- | --- |"]
    for event in result["events"].values():
        for name, region in event["regions"].items():
            for fold, rows in region["folds"].items():
                row = next(row for row in rows if row["horizon"] == PRIMARY)
                values = f"{row['gain_vs_keep']:+.3g} | {row['gain_vs_prune_split']:+.3g} | {row['threshold']:.3g} | {row['full_frame_harm']}" if row["pixels"] else "— | — | — | —"
                report.append(f"| {event['scene']} | {name} | {fold} | {values} | {row['pass']} |")
    report.extend(["", "## Checkpoints and diagnostics", ""])
    for event in result["events"].values():
        fork, native = event["event"], event["native_walltime"]
        report.append(f"- **{event['scene'].title()}, seed {event['seed']}**. Step {fork['step']} had "
                      f"{fork['eligible']:,} eligible parents and {fork['slots']:,} slots. Verified {event['branch_count']} "
                      f"branches at {event['matched_count']:,} Gaussians each. Native wall-time diagnostic ran "
                      f"{native['updates']:,} updates in {native['training_seconds']:.2f} s, ending at {native['count']:,} "
                      f"Gaussians and {native['development_full_psnr_db']:.3f} dB development PSNR.")
    report.extend(["", "Official test views stayed sealed. Garden development views were reserved from this run, and their historical exposure was unaudited.",
                   "", "[Frozen protocol](protocol.json) · [Registration](registration.json) · [Full results](summary.json)", ""])
    (root / "report.md").write_text("\n".join(report), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("phase", choices=("register", "run", "analyze"))
    args = cli.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.phase == "analyze":
        analyze(root)
        return

    os.environ["GSPLAT_ORDERED_RASTER_BACKWARD"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    hardware = stage2.configure_runtime(pilot=False)
    stage2.write_json(root / f"{args.phase}_environment.json", hardware)
    if args.phase == "register":
        protocol_path = root / "protocol.json"
        if (root / "registration.json").exists() or (protocol_path.exists() and read_json(protocol_path) != PROTOCOL):
            raise ValueError("Output is already registered or has a different protocol")
        if not protocol_path.exists():
            stage2.write_json(protocol_path, PROTOCOL)
        prepare_forks(root, EVENTS)
        register(root, EVENTS, plan_builder=replication_plan,
                 extra_sources=(Path(__file__).resolve(), Path(__file__).with_name("analyze_stage3.py")))
    else:
        with stage2.sample_gpu(root, hardware["device_uuid"]):
            run_study(root, EVENTS)


if __name__ == "__main__":
    main()
