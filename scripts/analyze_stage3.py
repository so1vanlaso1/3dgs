"""Recompute the CF-001 measures from frozen masks and per-camera RGB error."""

from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import run_stage2_a6000 as stage2
from stage3_inputs import (
    DISTORTION_FLOOR, EVENTS, HORIZONS, PRIMARY, PRACTICAL_ABSOLUTE, PRACTICAL_FRACTION,
    USEFUL_FULL_IMAGE_FRACTION, read_json,
)

FAMILIES = {"a": "CF-001A Split ranking", "b": "CF-001B Choice of edit", "c": "CF-001C Fixed-count redistribution"}
FOLDS = (("dev_a", "dev_b"), ("dev_b", "dev_a"))


def pool(table, cameras, horizon, region):
    entries = [table[(horizon, region, index)] for index in cameras if (horizon, region, index) in table]
    pixels = sum(row["pixels"] for row in entries)
    return (math.fsum(row["pixels"] * row["mse"] for row in entries) / pixels, pixels) if pixels else (None, 0)


def table_of(rows):
    table = {(r.get("horizon", 0), r["region"], r["camera"]): r for r in rows}
    if len(table) != len(rows) or any(r["mse"] is None or not math.isfinite(r["mse"]) or r["pixels"] <= 0 for r in rows):
        raise ValueError("Invalid per-camera distortion table")
    return table


def stage3_threshold(keep):
    return max(PRACTICAL_ABSOLUTE, PRACTICAL_FRACTION * keep)


def best(branches, score):
    return min(branches, key=lambda name: (-score[name], name))


def rank_correlation(a, b):
    if len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(spearmanr(a, b).statistic)


def compare(event, name, spec, plan, tables, metadata):
    options, control, keep, region = (spec[key] for key in ("candidates", "control", "keep", "target"))
    alternatives = list(dict.fromkeys([keep, *options]))
    repeats = [f"{keep.rsplit('_', 1)[0]}_{i}" for i in (1, 2, 3)]
    coverage = {(row["camera"], row["region"]): row["pixels"] for row in plan["coverage"]}
    if spec["type"] in ("a", "c"):
        matches = [metadata[key] for key in (options if spec["type"] == "a" else alternatives)]
        for key in ("count", "parameter_bytes", "adam_bytes"):
            if len({row[key] for row in matches}) != 1:
                raise ValueError(f"{event} {name} does not have matched {key}")
    selected = {}
    noise_rows, utility_rows = [], []
    for horizon in HORIZONS:
        for view_set, cameras in plan["views"].items():
            target = {key: pool(tables[key], cameras, horizon, region) for key in alternatives + repeats}
            expected = sum(coverage[(camera, region)] for camera in cameras)
            if any(row[1] != expected for row in target.values()):
                raise ValueError(f"Registered target-mask mismatch for {event} {name} {view_set}")
            if not expected:
                continue
            anchor = target[keep][0]
            noise = max(abs(target[a][0] - target[b][0]) for a, b in combinations(repeats, 2))
            noise_rows.append({"horizon": horizon, "view_set": view_set, "pooled_mse_noise": noise})
            threshold = max(noise, stage3_threshold(anchor))
            selected[(horizon, view_set)] = {}
            for branch in alternatives:
                value = target[branch][0]
                utility = anchor - value
                selected[(horizon, view_set)][branch] = utility

                def diagnostic(key):
                    base, p = pool(tables[keep], cameras, horizon, key)
                    edited, q = pool(tables[branch], cameras, horizon, key)
                    if p != q or (key != "full" and p != sum(coverage[(camera, key)] for camera in cameras)):
                        raise ValueError(f"Diagnostic mask mismatch in {event} {branch} {key}")
                    return {"utility": base - edited, "keep_mse": base, "pixels": p} if p else None

                branch_spec = plan["branches"][branch]
                donor = spec.get("donor_regions", {}).get(branch)
                utility_rows.append({
                    "event": event, "comparison": name, "experiment": spec["type"], "scale": spec["scale"],
                    "branch": branch, "operation": branch_spec["operation"], "horizon": horizon, "view_set": view_set,
                    "policies": [k for k, v in spec.get("policies", {}).items() if v == branch],
                    "recipient_ids": branch_spec["recipients_ids"], "donor_ids": branch_spec["donors_ids"],
                    "common_prune_ids": branch_spec["common_prune_ids"],
                    "keep_mse": anchor, "action_mse": value, "pixels": expected,
                    "utility": utility, "relative_utility": utility / max(anchor, DISTORTION_FLOOR),
                    "noise": noise, "threshold": threshold,
                    "outcome": "material_gain" if utility > threshold else "harmful" if utility < -threshold else "near_tie",
                    "full_image": diagnostic("full"), "unrelated": diagnostic(spec["unrelated"]),
                    "donor_region": diagnostic(donor) if donor else None,
                    **{key: metadata[branch][key] for key in (
                        "count", "peak_count_including_pre_edit", "parameter_bytes", "adam_bytes",
                        "seconds", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "input_hashes", "state")},
                })
    indexed = {(row["horizon"], row["view_set"], row["branch"]): row for row in utility_rows}
    crossfit = []
    for horizon in HORIZONS:
        for tune, validate in FOLDS:
            if (horizon, tune) not in selected or (horizon, validate) not in selected:
                crossfit.append({"horizon": horizon, "choose_fold": tune, "score_fold": validate, "status": "empty_mask"})
                continue
            inside = selected[horizon, tune]
            outside = selected[horizon, validate]
            chosen = best(options, inside)
            immediate = best(options, selected[0, tune])
            validation_best = best(options, outside)
            observed = indexed[horizon, validate, chosen]
            full = observed["full_image"]
            full_harm = full["utility"] < -max(PRACTICAL_ABSOLUTE, USEFUL_FULL_IMAGE_FRACTION * full["keep_mse"])
            advantage = outside[chosen] - outside[control]
            train = selected.get((horizon, "train"))
            crossfit.append({
                "horizon": horizon, "choose_fold": tune, "score_fold": validate, "status": "measured",
                "selected": chosen, "control": control, "heldout_advantage": advantage,
                "heldout_utility": outside[chosen], "selected_keep_mse": observed["keep_mse"],
                "threshold": observed["threshold"], "noise": observed["noise"], "full_frame_utility": full["utility"],
                "full_frame_harm": full_harm,
                "pass": advantage > observed["threshold"] and outside[chosen] > observed["threshold"] and not full_harm,
                "in_sample_upper_bound": outside[validation_best], "in_sample_best": validation_best,
                "immediate_choice_changed": chosen != immediate,
                "immediate_regret_on_choose_fold": inside[chosen] - inside[immediate],
                "immediate_regret_on_other_fold": outside[chosen] - outside[immediate],
                "immediate_rank_spearman": rank_correlation(
                    [selected[0, tune][op] for op in options], [inside[op] for op in options]),
                "train_dev_rank_spearman": rank_correlation(
                    [train[op] for op in options], [outside[op] for op in options]) if train else None,
                "train_dev_harmful_flips": sum(train[op] > 0 > outside[op] for op in options) if train else None,
                "train_dev_selected_utility_gap": train[chosen] - outside[chosen] if train else None,
            })
    primary = [row for row in crossfit if row["horizon"] == PRIMARY]
    return utility_rows, {
        "name": name, "type": spec["type"], "scale": spec["scale"], "fold_outcomes": crossfit,
        "noise": noise_rows, "primary_pass": len(primary) == 2 and all(row.get("pass", False) for row in primary),
    }


def independently_read_event(directory, plan, receipt, registration):
    metadata, tables = {}, {}
    trace_start = receipt["event"]["step"] + 1
    order = read_json(directory.parent / f"inputs_{receipt['scene']}/order_{receipt['seed']}.json")
    masks = {tuple((r["camera"], r["region"])): r["pixels"] for r in plan["coverage"]}
    cameras = set(sum(plan["views"].values(), []))
    for name, spec in plan["branches"].items():
        path = directory / "branches" / name
        meta = read_json(path / "branch.json")
        trace = read_json(path / "trace.json")
        branch_cameras = [row["camera"] for row in trace[1:]]
        expected_hashes = dict(fork=receipt["files"]["fork_pre_refine.pt"], order=receipt["order_sha256"],
                               cameras=receipt["camera_sha256"],
                               **{k: v for k, v in registration.items() if k.endswith("sha256")})
        expected_regions = set(spec["regions"])
        if (meta["state"] != "valid" or meta["input_hashes"] != expected_hashes
                or meta["trace_sha256"] != stage2.sha(path / "trace.json")
                or meta["distortion_sha256"] != stage2.sha(path / "distortion.json")
                or branch_cameras != order[trace_start:trace_start + HORIZONS[-1]]
                or meta["camera_trace"] != branch_cameras
                or any(row["count"] != meta["count"] for row in trace)
                or any(not math.isfinite(row["loss"]) for row in trace[1:])):
            raise ValueError(f"Independent branch audit failed at {directory.name}/{name}")
        table = table_of(read_json(path / "distortion.json"))
        expected = {(h, r, c) for h in HORIZONS for c in cameras for r in expected_regions
                    if masks.get((c, r), 0)}
        expected |= {(h, "full", c) for h in HORIZONS for c in cameras}
        if set(table) != expected or any(
                key[1] != "full" and row["pixels"] != masks[key[2], key[1]] for key, row in table.items()):
            raise ValueError(f"Independent coverage audit failed at {directory.name}/{name}")
        metadata[name], tables[name] = meta, table
    return metadata, tables


def format_gain(value):
    return f"{value:+.3g}"


def write_reports(root, summary):
    header = ["# CounterfactualGS Stage 3", "",
              f"Local device: {summary['device']}. {summary['branches']} verified branches, "
              f"{summary['intervention_records']} intervention records, {len(summary['events'])} registered forks.",
              "", "**Exit decision:** " + summary["decision"], "",
              "Official benchmark views remained sealed. Development folds were excluded from branch optimizer "
              "updates. Garden's historical exposure was not audited. Fork and fold outcomes are paired within an "
              "event, and the run covers two scenes and two Bonsai seeds.", "",
              "| Fork | Step | Eligible | Slots | Valid branches |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label, result in summary["events"].items():
        event = result["event"]
        header.append(f"| {label} | {event['step']} | {event['eligible']:,} | {event['slots']:,} | {result['branches']} |")
    header.extend(["", "| Experiment | 100-update comparisons | Cleared both folds | Replicated by scale |",
                   "| --- | ---: | ---: | --- |"])
    for family, title in FAMILIES.items():
        rows = [row for event in summary["events"].values() for row in event["comparisons"] if row["type"] == family]
        robust = summary["replicated_scales"][family]
        header.append(f"| {title} | {len(rows)} | {sum(row['primary_pass'] for row in rows)} | "
                      f"{', '.join(map(str, robust)) or 'None'} |")
        note = [f"# {title}", "",
                "Positive numbers are lower RGB MSE. Oracle action is chosen on one development fold at the named "
                "horizon and evaluated on the other. The table reports the 100-update result. Threshold is the "
                "larger of pooled KEEP restore noise, 1e-6 MSE and 1% of the KEEP MSE.", "",
                "| Fork | Comparison | Held-out fold | Selected action | Advantage vs control | Utility vs KEEP | Threshold | Full-image utility | Pass |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
        for label, event in summary["events"].items():
            for row in event["comparisons"]:
                if row["type"] != family:
                    continue
                for fold in row["fold_outcomes"]:
                    if fold["horizon"] != PRIMARY:
                        continue
                    if fold["status"] != "measured":
                        note.append(f"| {label} | {row['name']} | {fold['score_fold']} | No covered pixels | | | | | |")
                        continue
                    values = [format_gain(fold[key]) for key in
                              ("heldout_advantage", "heldout_utility", "threshold", "full_frame_utility")]
                    note.append(f"| {label} | {row['name']} | {fold['score_fold']} | {fold['selected']} | "
                                + " | ".join(values) + f" | {'Yes' if fold['pass'] else 'No'} |")
        note.extend(["", "The per-event JSON also includes 0-, 10-, 25-, and 50-update outcomes, same-fold upper "
                     "bounds, ranking changes, train/development gaps, and infeasible proposals. The intervention "
                     "dataset records exact action IDs, donor and unrelated-region diagnostics, measured resources, "
                     "signed utility and near-tie labels."])
        (root / f"cf001{family}_findings.md").write_text("\n".join(note) + "\n", encoding="utf-8")
    header.extend(["", "## Cost and replay checks", "",
                   "| Fork | Experiment | Branch seconds | Native seconds | Native updates | Native end count | Native development PSNR (dB) |",
                   "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for label, event in summary["events"].items():
        for family, cost in event["cost"].items():
            header.append(f"| {label} | {family.upper()} | {cost['search_seconds']:.2f} | "
                          f"{cost['training_seconds']:.2f} | {cost['updates']:,} | {cost['count']:,} | "
                          f"{cost['dev_psnr_db']:.3f} |")
    header.extend(["", "Native time includes the scheduled training edits. Native distortion is scored at the "
                   "budget endpoint and the branch-training and scoring budget excludes checkpoint loading, file "
                   "exports, and proposal registration. The native comparison has a 180-second cap and may reach "
                   "the end of the baseline schedule first. Its PSNR pools squared error over development pixels.",
                   "", f"Maximum pooled KEEP difference: {summary['worst_pooled_keep_noise']:.8g} MSE. "
                   f"Peak branch allocated VRAM: {summary['peak_branch_allocated_bytes']/1024**3:.3f} GiB.",
                   "", "[CF-001A](cf001a_findings.md) · [CF-001B](cf001b_findings.md) · [CF-001C](cf001c_findings.md) "
                   "· [Structured summary](stage3_summary.json) · [Intervention dataset](interventions.jsonl) "
                   "· [Frozen protocol](protocol.json)"])
    (root / "stage3_report.md").write_text("\n".join(header) + "\n", encoding="utf-8")


def analyze(root: Path):
    registration = read_json(root / "registration.json")
    if read_json(root / "run_status.json")["status"] != "completed":
        raise ValueError("The local branch phase is incomplete")
    events, excluded = {}, {}
    count_rows, count_branches, peak, worst_noise = 0, 0, 0, 0.
    temporary = root / "interventions.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as output:
        for label, _, _, _ in EVENTS:
            reg = registration["events"][label]
            directory = root / label
            receipt = read_json(directory / "input.json")
            if reg["input_sha256"] != stage2.sha(directory / "input.json"):
                raise ValueError(f"Input receipt changed at {label}")
            if reg["status"] != "registered":
                excluded[label] = receipt
                continue
            if (reg["plan_sha256"] != stage2.sha(directory / "registration/plan.json")
                    or reg["masks_sha256"] != stage2.sha(directory / "registration/masks.npz")):
                raise ValueError(f"Masked proposal registration changed at {label}")
            plan = read_json(directory / "registration/plan.json")
            meta, tables = independently_read_event(directory, plan, receipt, reg)
            count_branches += len(meta)
            peak = max(peak, *(r["peak_gpu_allocated_bytes"] for r in meta.values()))
            results = []
            for name, spec in plan["comparisons"].items():
                rows, result = compare(label, name, spec, plan, tables, meta)
                results.append(result)
                worst_noise = max(worst_noise, *(row["pooled_mse_noise"] for row in result["noise"]), 0.)
                for row in rows:
                    output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                count_rows += len(rows)
            native = directory / "native_walltime"
            costs = read_json(native / "cost.json")
            for family, cost in costs.items():
                cost_table = table_of(read_json(native / f"distortion_{family}.json"))
                mse, _ = pool(cost_table, plan["views"]["dev_a"] + plan["views"]["dev_b"], 0, "full")
                cost["dev_psnr_db"] = -10 * math.log10(max(mse, 1e-12))
            events[label] = {"event": receipt["event"], "branches": len(meta), "cost": costs,
                             "comparisons": results, "infeasible": plan["infeasible"]}
    temporary.replace(root / "interventions.jsonl")
    replicated = {kind: [] for kind in FAMILIES}
    for kind in FAMILIES:
        for scale in (1, 16, 64, "event"):
            if len(events) == len(EVENTS) and all(any(
                    r["type"] == kind and r["scale"] == scale and r["primary_pass"]
                    for r in e["comparisons"]) for e in events.values()):
                replicated[kind].append(scale)
    if replicated["a"] or replicated["c"]:
        decision = "Advance only the split-ranking or fixed-count scales that passed the four-fork replication gate."
    elif replicated["b"]:
        decision = "Revise before Stage 4. A fixed-region action effect replicated, pending a matched-count advantage."
    else:
        decision = "Close Stage 3 with no Stage 4 advancement under the registered replication gate."
    summary = {"events": events, "infeasible_events": excluded, "decision": decision, "replicated_scales": replicated,
               "branches": count_branches, "intervention_records": count_rows, "worst_pooled_keep_noise": worst_noise,
               "peak_branch_allocated_bytes": peak, "device": read_json(root / "run_environment.json")["device"],
               "analysis_source_sha256": stage2.sha(Path(__file__))}
    stage2.write_json(root / "stage3_summary.json", summary)
    write_reports(root, summary)
    return {"branches": count_branches, "intervention_records": count_rows, "decision": decision,
            "replicated_scales": replicated}

