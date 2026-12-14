"""Audit D1/D2, run gate-selected D3 branches and report refinement recovery."""

import argparse
import hashlib
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import run_a05_refinement_recovery as study
from run_a05_refinement_recovery import EVENTS, MATERIAL, OFFSETS, SCENES, SEEDS, STAGES, stage2, torch
from stage3_experiment import free_run, verified_restore
from stage3_inputs import context_for, new_run, read_json


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def same_state(first, second):
    if isinstance(first, torch.Tensor):
        return torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(same_state(value, second[key]) for key, value in first.items())
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(same_state(a, b) for a, b in zip(first, second, strict=True))
    return first == second


def verify_prior_prefix(directory, label):
    receipt_file = stage2.REPO / "results/stage3_local_20261129" / f"{label}_first" / "input.json"
    if not receipt_file.is_file():
        return None
    receipt = read_json(receipt_file)
    previous = Path(receipt["checkpoint_location"]) / "fork_pre_refine.pt"
    check(stage2.sha(previous) == receipt["files"][previous.name], f"{label}: archived checkpoint changed")
    current = torch.load(directory / "step_600" / "before.pt", map_location="cpu", weights_only=True)
    archived = torch.load(previous, map_location="cpu", weights_only=True)
    fields = ("step", "phase", "identity", "camera_order", "splats", "adam", "scheduler", "strategy_state",
              "ids", "parents", "next_id")
    check(all(same_state(current[key], archived[key]) for key in fields), f"{label}: archived prefix differs")
    return {"archived_sha256": receipt["files"][previous.name], "verified_fields": fields}


def prune_reasons(event_dir, lineage):
    """Classify pruned pre-existing rows that retained their parameters during growth."""
    saved = torch.load(event_dir / "before.pt", map_location="cpu", weights_only=True)
    start, pruned = lineage["start_ids"], lineage["prune"]
    original = pruned[np.isin(pruned, start)]
    rows = torch.from_numpy(np.searchsorted(start, original))
    settings = saved["strategy_settings"]
    too_faint = saved["splats"]["opacities"][rows].flatten().sigmoid() < settings["prune_opa"]
    scale_limit = settings["prune_scale3d"] * saved["strategy_state"]["scene_scale"]
    too_large = saved["splats"]["scales"][rows].exp().amax(1) > scale_limit
    return {"opacity_only": int((too_faint & ~too_large).sum()), "scale_only": int((too_large & ~too_faint).sum()),
            "both": int((too_faint & too_large).sum()), "unclassified": int((~too_faint & ~too_large).sum()),
            "newly_created": len(pruned) - len(original)}


def audit(root, results):
    total_pairs, total_frames, total_rgb, full = 0, 0, 0, []
    gate = {}
    prior_prefixes = {}
    split_support = {}
    first_post_reset_pruning = {}
    for label, events in results["runs"].items():
        directory = root / label
        scene, seed = label[:-2], int(label[-2:])
        videos = root / f"inputs_{scene}"
        inputs = read_json(directory / "inputs.json")
        scenes_splits = read_json(videos / "splits.json")
        order_file = videos / f"order_{seed}.json"
        check(stage2.sha(videos / "cameras.json") == inputs["identity"]["cameras_sha256"]
              and stage2.sha(videos / "splits.json") == inputs["split_sha256"]
              and stage2.sha(order_file) == inputs["order_sha256"], f"{label}: camera provenance changed")
        order = set(read_json(order_file))
        sealed = set(scenes_splits["official_test"])
        check(set(inputs["sealed"]) == sealed and not sealed.intersection(order | set(inputs["dev"]))
              and not set(inputs["dev"]).intersection(order), f"{label}: camera exposure changed")
        grid = load_arrays(directory / "grid.npz")
        check(np.unique(grid["camera"]).tolist() == inputs["dev"], f"{label}: grid/dev mismatch")
        native = np.load(directory / "native_train_loss.npy")
        repeated = np.load(directory / "unprobed_train_loss.npy")
        check(np.isfinite(native).all() and np.array_equal(native[601:], repeated), f"{label}: mismatched losses")
        if prefix := verify_prior_prefix(directory, label):
            prior_prefixes[label] = prefix
        verification = read_json(directory / "verification.json")
        total_rgb += verification["rgb_camera_probes"]
        for step_string, event in events.items():
            step = int(step_string)
            event_dir = directory / f"step_{step}"
            metadata = event["metadata"]
            lineage = load_arrays(event_dir / "lineage.npz")
            children = np.arange(*metadata["child_id_range"])
            start = lineage["start_ids"]
            split = lineage["split"]
            pruned = lineage["prune"]
            ids = lineage["ids"]
            survivor = (ids >= metadata["child_id_range"][0])
            after_growth = np.union1d(np.setdiff1d(start, split), children)
            expected = np.setdiff1d(after_growth, pruned)
            check(np.array_equal(expected, ids) and len(children) == 2 * len(split)
                  and np.isin(lineage["parents"][survivor], split).all()
                  and np.isin(split, start).all() and np.isin(pruned, after_growth).all()
                  and len(ids) == metadata["count_after"]
                  and len(start) == metadata["count_before"] and len(ids) <= 250000,
                  f"{label}/{step}: lineage and action counts disagree")
            check(("reset" in lineage) == (step == 3000), f"{label}/{step}: opacity reset schedule")
            if "reset" in lineage:
                check(np.isin(lineage["reset"], ids).all(), f"{label}/{step}: reset included removed rows")
            if step == 3100:
                first_post_reset_pruning[label] = prune_reasons(event_dir, lineage)
            data = load_arrays(event_dir / "tiles.npz")
            matches = load_arrays(event_dir / "matches.npz")
            n = len(grid["pixels"])
            check(all(a.shape == (n,) and np.isfinite(a).all() and np.all(a >= 0) for a in data.values()),
                  f"{label}/{step}: invalid tile arrays")
            for h in OFFSETS:
                k = f"h{h:03d}"
                check(np.all(data[f"{k}_young_weight"] <= data[f"{k}_alpha"] + 0.003)
                      and np.all(data[f"{k}_young_error"] + data[f"{k}_older_error"] <= data[f"{k}_mse"] + 0.003),
                      f"{label}/{step}/{k}: compositing weights or residual exceeded the full image")
            for operation in metadata["counts"]:
                source, _ = STAGES[operation]
                pairs = matches[operation]
                left, right = pairs.T
                deviation = matches[f"{operation}_balance"]
                count = grid["pixels"].clip(min=1)
                dose = data[f"{source}_dose"] / count
                check(len(np.unique(pairs)) == pairs.size
                      and np.array_equal(grid["camera"][left], grid["camera"][right])
                      and np.all(dose[right] <= .25 * dose[left])
                      and np.all(dose[left] >= study.DOSE_MIN[operation])
                      and np.all(np.abs(deviation) <= 1.25)
                      and np.all((deviation ** 2).mean(axis=1) <= .25), f"{label}/{step}: invalid {operation} matches")
                total_pairs += len(pairs)
            for fold_name, fold in event["folds"].items():
                cameras = inputs["dev"][0 if fold_name == "dev_a" else 1::2]
                mask = np.isin(grid["camera"], cameras)
                full.append(len(cameras))
                total_frames += 4 + len(OFFSETS)
                for sample, metric in fold["mse"].items():
                    mse = data[f"{sample}_mse"][mask].astype(float).sum() / grid["pixels"][mask].astype(float).sum()
                    check(abs(mse - metric) < 1e-12, f"{label}/{step}/{fold_name}: cannot reproduce full-frame scores")
                dose = data["pre_dose"][mask].astype(float)
                if dose.sum() > 0:
                    baseline = data["pre_mse"][mask] / grid["pixels"][mask].clip(min=1)
                    ratio = np.average(baseline, weights=dose) / fold["mse"]["pre"]
                    split_support.setdefault(scene, {}).setdefault(str(step), {})[f"{seed}/{fold_name}"] = float(ratio)
                for operation, match in fold["matched"].items():
                    if match["pairs"]:
                        left, right = matches[operation].T
                        use = np.isin(grid["camera"][left], cameras)
                        left, right = left[use], right[use]
                        start_frame, end_frame = STAGES[operation]
                        scale = grid["pixels"].clip(min=1)
                        material = MATERIAL * (data["pre_mse"] / scale)[left].mean()
                        delta0 = (data[f"{end_frame}_mse"] - data[f"{start_frame}_mse"]) / scale
                        deltas = [(data[f"h{h:03d}_mse"] - data["pre_mse"]) / scale for h in (25, 50)]
                        passes = (len(left) >= 20 and len(np.unique(grid["camera"][left])) >= 3
                                  and delta0[left].mean() - delta0[right].mean() >= material
                                  and all(min(d[left].mean(), d[left].mean() - d[right].mean()) >= material
                                          for d in deltas))
                        check(len(left) == match["pairs"] and bool(passes) == match["qualifies"],
                              f"{label}/{step}/{fold_name}: cannot reproduce {operation} gate")
                    gate.setdefault((scene, step, operation), []).append(match["qualifies"])
    expected = {}
    for (scene, step, operation), evaluations in sorted(gate.items()):
        check(len(evaluations) == 4, "Gate comparison needs both folds and both seeds")
        if all(evaluations):
            family = "reset" if operation == "reset" else "topology"
            selection = expected.setdefault(f"{scene}_{family}", {"event": step, "operations": []})
            if selection["event"] == step:
                selection["operations"].append(operation)
    for selection in expected.values():
        selection["operations"].sort()
    actual = {key: dict(value, operations=sorted(value["operations"]))
              for key, value in results["d3_selections"].items()}
    check(expected == actual, "D3 gate selection does not reproduce")
    result = {"rgb_camera_probes": total_rgb, "matched_pairs": total_pairs,
              "matching_archived_step_600_prefixes": prior_prefixes,
              "pre_event_split_exposure_weighted_tile_mse_relative_to_frame": split_support,
              "first_post_reset_prune_breakdown": first_post_reset_pruning,
              "fold_view_counts": sorted(set(full)), "fold_frame_aggregates": total_frames,
              "independently_verified_d3_selections": expected, "replays_with_identical_losses_and_state": 4}
    stage2.write_json(root / "audit.json", result)
    return result


def branch(context, probes, directory, checkpoint, arm, baseline):
    run = new_run(directory, context)
    verified_restore(run, checkpoint)
    start = run.step
    losses, scores, elapsed, counts, vram = [], [], [], [], []
    seconds = 0.0
    for k in range(OFFSETS[-1] + 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = time.perf_counter()
        if k:
            losses.append(run.update())
        elif arm == "native":
            run.replay_fork()
        elif arm == "skip_reset":
            with patch.object(study.native_ops, "reset_opa", lambda **kwargs: None):
                run.replay_fork()
        torch.cuda.synchronize()
        seconds += time.perf_counter() - before
        vram.append(stage2.gpu_peaks())
        elapsed.append(seconds)
        counts.append(len(run.lineage.ids))
        scores.append(probes.observe(run)["mse"])
        if arm == "native" and k in OFFSETS:
            check(np.array_equal(scores[-1], baseline[f"h{k:03d}_mse"]),
                  f"{directory}: native replay differs from D1 step +{k}")
    check(run.step == start + OFFSETS[-1] and max(counts) <= context["protocol"].cap
          and len(set(counts)) == 1, f"{directory}: incorrect branch execution")
    measured_losses = torch.stack(losses).cpu().numpy()
    check(np.isfinite(measured_losses).all(), f"{directory}: invalid losses")
    np.savez_compressed(directory / "trajectory.npz", mse=np.stack(scores), losses=measured_losses,
                        seconds=elapsed, counts=counts)
    stage2.write_json(directory / "capture.json", {
        "arm": arm, "steps": list(range(start, run.step + 1)), "count": counts[-1],
        "train_seconds": seconds, **{key: max(row[key] for row in vram) for key in vram[0]},
        "pre_edit_checkpoint_sha256": stage2.sha(checkpoint),
        "trajectory_sha256": stage2.sha(directory / "trajectory.npz"),
        "end_state_sha256": stage2.tensor_sha(run.compare_tensors()),
    })
    free_run(run)
    print(f"{directory.parent.name}/{arm}: {seconds:.2f} training seconds, {counts[-1]:,} end Gaussians",
          flush=True)


def endpoints(native, keep, pre, native_tiles, keep_tiles, pre_tiles):
    def first(mask):
        return int(np.flatnonzero(mask)[0]) if mask.any() else None

    delta = native - keep
    recovery = native <= pre
    equal = delta <= 0
    return {
        "birth_mse_increase": float(native[0] - pre),
        "recovery_first": first(recovery),
        "recovery_sustained": first(np.logical_and.accumulate(recovery[::-1])[::-1]),
        "break_even_first": first(equal),
        "break_even_sustained": first(np.logical_and.accumulate(equal[::-1])[::-1]),
        "positive_excess_mse_updates": float(np.maximum(delta, 0).sum()),
        "positive_excess_mse_updates_mean_across_tiles": float(np.maximum(native_tiles - keep_tiles, 0).sum(0).mean()),
        "terminal_native_minus_keep_mse": float(delta[-1]),
        "terminal_native_psnr_gain_db": float(10 * np.log10(keep[-1] / native[-1])),
        "unrecovered_tile_fraction_vs_pre": float(np.mean(native_tiles[-1] > pre_tiles)),
        "unrecovered_tile_fraction_vs_keep": float(np.mean(native_tiles[-1] > keep_tiles[-1])),
        "native_mse": native.tolist(), "keep_mse": keep.tolist(), "pre_event_mse": float(pre),
    }


def d3(root, results):
    selections = results["d3_selections"]
    if not selections:
        return {}
    stage2.configure_runtime(pilot=False)
    output = root / "d3"
    output.mkdir(exist_ok=True)
    summary = {}
    for selection, spec in selections.items():
        scene, family = selection.split("_")
        event = spec["event"]
        for seed in SEEDS:
            label = f"{scene}{seed}_step{event}_{family}"
            directory = output / label
            directory.mkdir(exist_ok=True)
            source = root / f"{scene}{seed}"
            input_dir = source / f"step_{event}"
            context = context_for(root, scene, seed)
            inputs = read_json(source / "inputs.json")
            check(context["identity"] == inputs["identity"] and context["dev"] == inputs["dev"]
                  and stage2.sha(context["order_file"]) == inputs["order_sha256"],
                  f"{label}: replay did not restore the registered cameras and order")
            probes = study.Probes(context)
            grid = load_arrays(source / "grid.npz")
            check(all(np.array_equal(grid[key], value) for key, value in probes.grid().items()),
                  f"{label}: changed fixed tile grid")
            frames = load_arrays(input_dir / "tiles.npz")
            matches = load_arrays(input_dir / "matches.npz")
            checkpoint = input_dir / "before.pt"
            check(stage2.sha(checkpoint) == read_json(input_dir / "event.json")["checkpoint_sha256"],
                  f"{label}: changed pre-edit checkpoint")
            arms = ("native", "keep", "skip_reset") if family == "reset" else ("native", "keep")
            if seed == SEEDS[-1]:
                arms = arms[::-1]
            for arm in arms:
                if not (directory / arm / "capture.json").exists():
                    branch(context, probes, directory / arm, checkpoint, arm, frames)
                torch.cuda.empty_cache()
            captures = {arm: read_json(directory / arm / "capture.json") for arm in arms}
            for arm, capture in captures.items():
                check(capture["pre_edit_checkpoint_sha256"] == stage2.sha(checkpoint)
                      and capture["trajectory_sha256"] == stage2.sha(directory / arm / "trajectory.npz"),
                      f"{label}/{arm}: causal artifact changed")
            simulations = {arm: load_arrays(directory / arm / "trajectory.npz") for arm in arms}
            archived = np.load(source / "native_train_loss.npy")
            check(np.array_equal(simulations["native"]["losses"], archived[event + 1:event + 100]),
                  f"{label}: D3 native optimizer losses differ from D1")
            check(np.array_equal(simulations["keep"]["mse"][0], frames["pre_mse"]),
                  f"{label}: no-event baseline differs from the pre-edit measurement")
            check(all(np.array_equal(simulations["native"]["mse"][h], frames[f"h{h:03d}_mse"]) for h in OFFSETS),
                  f"{label}: D3 native development sample differs from D1")
            local = {"arms": captures, "folds": {}}
            for fold, cameras in probes.folds.items():
                mask = np.isin(grid["camera"], cameras) & (grid["pixels"] > 0)
                weights = grid["pixels"][mask].astype(float)
                pre = frames["pre_mse"]
                fold_result = {}
                for comparator in ("keep", "skip_reset") if family == "reset" else ("keep",):
                    def evaluate(index, pixel_weights):
                        values = [simulations[arm]["mse"][:, index] / pixel_weights
                                  for arm in ("native", comparator)]
                        start = pre[index] / pixel_weights
                        average_weights = pixel_weights if index.dtype == bool else None
                        pooled = [np.average(value, weights=average_weights, axis=1) for value in values]
                        return endpoints(*pooled, np.average(start, weights=average_weights), *values, start)

                    compared = {"full": evaluate(mask, weights)}
                    for operation in spec["operations"]:
                        left, right = matches[operation].T
                        keep = np.isin(grid["camera"][left], cameras)
                        for name, indices in (("exposed", left[keep]), ("matched", right[keep])):
                            compared[f"{operation}_{name}"] = evaluate(indices, grid["pixels"][indices].astype(float))
                    fold_result[comparator] = compared
                local["folds"][fold] = fold_result
            summary[label] = local
            del probes, context
            torch.cuda.empty_cache()
    stage2.write_json(output / "summary.json", summary)
    return summary


def figure(root, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 2, figsize=(9.4, 5.9), sharex=True, constrained_layout=True)
    x = [-8, *OFFSETS]
    for column, scene in enumerate(SCENES):
        for row, events in enumerate((EVENTS[:3], EVENTS[3:])):
            ax = panels[row, column]
            for step, color in zip(events, ("#1f6a98", "#aa4b1e", "#308468"), strict=True):
                curves = []
                for seed in SEEDS:
                    for fold in results["runs"][f"{scene}{seed}"][str(step)]["folds"].values():
                        values = fold["psnr"]
                        curves.append([0, *(values[f"h{h:03d}"] - values["pre"] for h in OFFSETS)])
                curves = np.array(curves)
                ax.plot(x, np.median(curves, axis=0), color=color, marker="o", markersize=3, label=str(step))
                ax.fill_between(x, curves.min(0), curves.max(0), color=color, alpha=.12)
            ax.axhline(0, color="#686868", linewidth=.75)
            ax.set_title(f"{scene.title()} · {'early events' if row == 0 else 'around opacity reset'}")
            ax.set_xticks([-8, 0, 10, 25, 50, 99], ["Pre", "0", "10", "25", "50", "99"])
            ax.grid(axis="y", alpha=.19)
            ax.legend(title="Event step", frameon=False, fontsize=8, ncol=3, loc="lower right")
            if column == 0:
                ax.set_ylabel("PSNR change (dB)")
            if row == 1:
                ax.set_xlabel("Optimizer updates after event")
    fig.suptitle("Native A05-Abs refinement and recovery on development views", fontweight="bold")
    fig.savefig(root / "recovery.png", dpi=180, facecolor="white")
    plt.close(fig)


def causal_figure(root, causal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = {}
    for label, result in causal.items():
        scene_seed, step, family = label.split("_")
        title = f"{scene_seed[:-2].title()} · Step {step[4:]} {family}"
        families.setdefault(title, []).append((scene_seed[-2:], result))
    fig, panels = plt.subplots(1, len(families), figsize=(4.5 * len(families), 3.8),
                               squeeze=False, constrained_layout=True)
    for ax, (title, runs) in zip(panels[0], families.items(), strict=True):
        for seed, result in runs:
            for fold, groups in result["folds"].items():
                outcomes = groups["keep"]["full"]
                gain = 10 * np.log10(np.array(outcomes["keep_mse"]) / np.array(outcomes["native_mse"]))
                ax.plot(gain, color={"42": "#1f6a98", "43": "#a84924"}[seed],
                        linestyle="-" if fold == "dev_a" else "--", label=f"Seed {seed} · {fold[-1].upper()}")
        ax.axhline(0, color="#686868", linewidth=.75)
        ax.set_title(title)
        ax.set_xlabel("Optimizer updates after event")
        ax.set_xticks((0, 20, 40, 60, 80, 99))
        ax.grid(axis="y", alpha=.19)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    panels[0, 0].set_ylabel("Native minus no-event PSNR (dB)")
    fig.suptitle("Matched causal recovery on development views", fontweight="bold")
    fig.savefig(root / "d3" / "recovery.png", dpi=180, facecolor="white")
    plt.close(fig)


def bounds(values, precision=3):
    return f"{min(values):+.{precision}f} to {max(values):+.{precision}f}"


def report(root, results, causal, audit_result):
    primary = [comparison["keep"] for run in causal.values() for comparison in run["folds"].values()]
    full_debt = [row["full"]["positive_excess_mse_updates"] for row in primary]
    full_parity = sum(row["full"]["break_even_first"] is not None for row in primary)
    exposed = [row["split_exposed"] for row in primary if "split_exposed" in row]
    exposed_parity = sum(row["break_even_first"] is not None for row in exposed)
    overview = []
    if full_debt:
        overview += [f"The selected native events incurred positive full-frame optimization debt in "
                     f"{sum(debt > 0 for debt in full_debt)}/{len(full_debt)} seed/fold comparisons. "
                     f"Full frames caught up to the no-event branch by +99 in {full_parity}/{len(primary)} checks. "
                     f"Split-exposed regions caught up in {exposed_parity}/{len(exposed)} checks.",
                     ""]
    lines = ["# A05-Abs refinement disturbance and recovery", "",
             "Native A05-Abs on Bonsai and Garden, seeds 42 and 43, using fixed 32-pixel regions on the existing development views.",
             "", *overview, "## D1. Native changes and recovery", "",
             "Ranges span two seeds and two development folds per scene. All values are PSNR changes in dB, "
             "computed by pooling valid RGB squared error. "
             "The split, prune and reset columns compare adjacent renders at the same optimizer step. "
             "The remaining columns compare against the same-step render before any structural edit.", "",
             "| Scene | Step | Split | Prune | Opacity reset | All edits | +25 | +50 | +99 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for scene in SCENES:
        for step in EVENTS:
            folds = [fold["psnr"] for seed in SEEDS
                     for fold in results["runs"][f"{scene}{seed}"][str(step)]["folds"].values()]
            before_after = [("pre", "grown"), ("grown", "pruned"), ("pruned", "h000"), ("pre", "h000"),
                            ("pre", "h025"), ("pre", "h050"), ("pre", "h099")]
            ranges = [bounds([f[after] - f[before] for f in folds]) for before, after in before_after]
            if step != 3000:
                ranges[2] = "—"
            lines.append(f"| {scene.title()} | {step} | " + " | ".join(ranges) + " |")
    lines += ["", "![Full-frame PSNR recovery curves](recovery.png)", "",
              "Curves show the median and band spanning both seeds and both development folds.", "",
              "At step 3100 the stock strategy uses its 3D scale threshold for the first time. "
              "Pruned IDs that existed before that event can be classified using their pre-edit opacity and scale. "
              "The categories below exclude children created during the event, shown separately.", "",
              "| Scene and seed | Opacity only | Scale only | Both | New child | Unclassified |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, values in audit_result["first_post_reset_prune_breakdown"].items():
        counts = [values[key] for key in ("opacity_only", "scale_only", "both", "newly_created", "unclassified")]
        lines.append(f"| {label} | " + " | ".join(f"{count:,}" for count in counts) + " |")
    lines += ["",
              "## D2. Fixed-region matched comparison", "",
              "Each row pools the four seed/fold checks only for display. The gate uses each check separately. "
              "An IQR-scaled caliper controlled for pre-event error, alpha, overlap, projected radius, texture "
              "and recent error change. Controls share the camera and have at most one quarter of the treated "
              "region's pre-operation exposure. Sparse exposure and limited common support can leave the gate unevaluable.",
              "", "| Scene | Step | Operation | Matched pairs per fold | Coverage checks | Persistence passes |",
              "| --- | ---: | --- | ---: | ---: | ---: |"]
    for scene in SCENES:
        for step in EVENTS:
            folds = [fold["matched"] for seed in SEEDS
                     for fold in results["runs"][f"{scene}{seed}"][str(step)]["folds"].values()]
            for op in folds[0]:
                rows = [fold[op] for fold in folds]
                pairs = [row["pairs"] for row in rows]
                covered = sum(row["pairs"] >= 20 and row["cameras"] >= 3 for row in rows)
                passed = sum(row["qualifies"] for row in rows)
                lines.append(f"| {scene.title()} | {step} | {op} | {min(pairs)}–{max(pairs)} | {covered}/4 | {passed}/4 |")
    lines += ["", "## D3. Matched no-event recovery", ""]
    if not causal:
        lines += ["The registered D1/D2 gate selected zero scene–event groups. D3 was not run. "
                  "The native pre/post shock and subsequent return toward pre-event quality are measured. "
                  "Excess loss relative to skipping an event and the associated break-even update remain open."]
    else:
        lines += ["Every branch restores the same splats, Adam state, scheduler, RNG and camera cursor. "
                  "KEEP skips the selected structural event. Subsequent optimizer cameras are identical. "
                  "The native branch reproduces the D1 training losses and all seven sampled development tile-MSE arrays.",
                  "", "Debt is the sum of positive full-frame native-minus-comparator MSE at every update 0–99. "
                  "The recovery column gives the first return to pre-event MSE. Break-even gives the first native "
                  "MSE at or below the comparator. See the full results for sustained crossings and fixed-region metrics.",
                  "", "| Run | Comparator | Fold | Debt (MSE × updates) | Recovery | Break-even | Native PSNR gain at +99 |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
        for label, run in causal.items():
            for fold, arms in run["folds"].items():
                for arm, comparison in arms.items():
                    f = comparison["full"]
                    recovery = "—" if f["recovery_first"] is None else f["recovery_first"]
                    equal = "—" if f["break_even_first"] is None else f["break_even_first"]
                    lines.append(f"| {label} | {arm} | {fold} | {f['positive_excess_mse_updates']:.6f} "
                                 f"| {recovery} | {equal} | {f['terminal_native_psnr_gain_db']:+.4f} dB |")
        lines += ["", "![Matched no-event recovery curves](d3/recovery.png)", "",
                  "### Split-exposed regions against the no-event branch", "",
                  "| Run | Fold | Debt (MSE × updates) | Break-even | Native PSNR gain at +99 | Exposed tiles behind at +99 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for label, run in causal.items():
            for fold, arms in run["folds"].items():
                if f := arms["keep"].get("split_exposed"):
                    equal = "—" if f["break_even_first"] is None else f["break_even_first"]
                    lines.append(f"| {label} | {fold} | {f['positive_excess_mse_updates']:.6f} | {equal} "
                                 f"| {f['terminal_native_psnr_gain_db']:+.4f} dB "
                                 f"| {100 * f['unrecovered_tile_fraction_vs_keep']:.1f}% |")
        lines += ["",
                  "### Branch resource use", "",
                  "| Run | Branch | End count | Training seconds | Peak allocated GPU MiB |",
                  "| --- | --- | ---: | ---: | ---: |"]
        for label, run in causal.items():
            for arm, capture in run["arms"].items():
                lines.append(f"| {label} | {arm} | {capture['count']:,} | {capture['train_seconds']:.2f} "
                             f"| {capture['peak_gpu_allocated_bytes'] / 2**20:.0f} |")
        lines += ["", "Timing includes the selected native operation, when run, and 99 synchronized optimizer updates. "
                  "Development probes and restoring the checkpoint are excluded. The branches may realize different "
                  "counts. The 99-update horizon ends immediately before the next scheduled event."]
    cohort = {}
    lines += ["", "## Split-child residual by age", "",
              "Residual and weight are fractions of all valid-pixel residual and all valid pixels, respectively. "
              "The per-age footprint moves with the children. Fixed-tile recovery supplies a separate measure.", "",
              "| Scene | Child age | Child residual share | Child weight share | Residual / weight share |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for scene in SCENES:
        cohort[scene] = {}
        for age in (0, 25, 50, 99):
            rows = [fold["child_cohort"][str(age)] for seed in SEEDS
                    for event in results["runs"][f"{scene}{seed}"].values() for fold in event["folds"].values()]
            residual = [100 * r["residual_share"] for r in rows]
            weight = [100 * r["compositing_weight_share"] for r in rows]
            ratio = [a / b for a, b in zip(residual, weight, strict=True) if b > 0]
            cohorts = (residual, weight, ratio)
            cohort[scene][age] = dict(zip(("residual_percent", "weight_percent", "enrichment"),
                                            ([min(v), max(v)] for v in cohorts), strict=True))
            lines.append(f"| {scene.title()} | {age} | {min(residual):.2f}–{max(residual):.2f}% "
                         f"| {min(weight):.2f}–{max(weight):.2f}% | {min(ratio):.2f}–{max(ratio):.2f}× |")
    inherited = audit_result["pre_event_split_exposure_weighted_tile_mse_relative_to_frame"]
    support_phrases = []
    for scene, events in inherited.items():
        ratios = [value for comparisons in events.values() for value in comparisons.values()]
        support_phrases.append(f"{min(ratios):.2f}–{max(ratios):.2f}× on {scene.title()}")
    lines += ["", "Weighting each fixed tile by the pre-edit compositing mass of selected split parents gives "
              "pre-edit MSE relative to the full frame of " + " and ".join(support_phrases) + ". "
              "This descriptive comparison uses tile-mean MSE and measures difficulty already present before splitting."]
    lines += ["", "## Verification and limits", "",
              f"Verified {audit_result['rgb_camera_probes']:,} camera probes and {audit_result['matched_pairs']:,} "
              "within-camera matched pairs. All four unprobed continuations reproduced the matching training losses "
              "and terminal model, optimizer, strategy, lineage and RNG state. Official benchmark cameras were excluded.",
              "", "The six events per trajectory cover early training and the native opacity reset. The sample ends "
              "at step 3199. The folds share each trajectory and are consistency checks. D2 estimates relative change "
              "among observed fixed tiles and cannot capture the full causal effect of suppressing an event.",
              "", "[D1/D2 scores and selection](d1_d2.json) · [Verification](audit.json) · [Protocol](protocol.json)"]
    if causal:
        lines += ["", "[D3 trajectories and resource use](d3/summary.json)"]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stage2.write_json(root / "child_age_ranges.json", cohort)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    outcomes = read_json(root / "d1_d2.json")
    verification = audit(root, outcomes)
    causal = d3(root, outcomes)
    figure(root, outcomes)
    if causal:
        causal_figure(root, causal)
    report(root, outcomes, causal, verification)
    artifacts = [root / name for name in ("d1_d2.json", "report.md", "recovery.png", "child_age_ranges.json", "audit.json")]
    if causal:
        artifacts.extend([root / "d3" / "summary.json", root / "d3" / "recovery.png"])
    hashed = {}
    for path in (Path(__file__), Path(study.__file__), *artifacts):
        with path.open("rb") as stream:
            key = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
            hashed[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    stage2.write_json(root / "report_sha256.json", hashed)
    print(f"Audit and report complete. D3 selections: {outcomes['d3_selections']}", flush=True)


if __name__ == "__main__":
    main()
