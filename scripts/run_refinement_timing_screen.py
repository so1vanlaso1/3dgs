"""Replay the same native split and prune IDs at two preregistered event timings."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from run_split_event_screen import EVENTS, FOLDS, evaluate, tick, verified_inputs
from gsplat.strategy.ops import remove, split
import run_stage2_a6000 as stage2
from stage3_experiment import free_run, verified_restore
from stage3_inputs import new_run, read_json


DELAY = 25
ARMS = {"native": (0, 0), "defer_split": (DELAY, 0), "defer_prune": (0, DELAY),
        "defer_both": (DELAY, DELAY)}
HORIZONS = (0, 24, 25, 50, 100, 200)


def edit(run, horizon, next_id, parents, pruned, split_at, prune_at):
    if horizon == split_at:
        selected = torch.isin(run.lineage.ids, parents)
        if int(selected.sum()) != len(parents):
            raise ValueError("A pending split parent disappeared before replay")
        split(run.splats, run.optimizers, run.state, selected, scene=run.lineage,
              mode=run.strategy.split_mode, split_distance=run.strategy.split_distance,
              opacity_reduction=run.strategy.opacity_reduction, revised_opacity=run.strategy.revised_opacity)
    if horizon == prune_at or (horizon == split_at and prune_at < split_at):
        # If pruning precedes splitting, prune existing rows on schedule and
        # apply the native child-prune IDs immediately when those children appear.
        if horizon < split_at:
            targets = pruned[pruned < next_id]
        elif prune_at < horizon:
            targets = pruned[pruned >= next_id]
        else:
            targets = pruned
        if len(targets):
            found = torch.isin(run.lineage.ids, targets)
            if int(found.sum()) != len(targets):
                raise ValueError("A registered prune ID was missing at replay")
            remove(run.splats, run.optimizers, run.state, found, scene=run.lineage)


def trajectory(run, checkpoint, parents, pruned, arm, views):
    verified_restore(run, checkpoint)
    next_id = run.lineage.next_id
    expected = len(run.lineage.ids) + len(parents) - len(pruned)
    elapsed = 0.0
    scores = {}
    for h in range(HORIZONS[-1] + 1):
        started = tick()
        if h and not math.isfinite(run.update(frozen=True).item()):
            raise ValueError("Nonfinite timing-branch loss")
        if arm == "native" and h == 0:
            run.replay_fork()
        if arm != "native":
            edit(run, h, next_id, parents, pruned, *ARMS[arm])
        elapsed += tick() - started
        if h in HORIZONS:
            stats = run.telemetry()
            if h >= DELAY and stats["count"] != expected:
                raise ValueError("Timing comparison did not match terminal Gaussian count")
            if stats["count"] > run.proto.cap:
                raise ValueError("Timing comparison exceeded the cap")
            scores[str(h)] = {
                "stats": stats, "optimization_seconds": elapsed,
                "scores": {fold: evaluate(run, cameras) for fold, cameras in views.items()},
            }
    return {
        "scores": scores, "final_lineage_sha256": stage2.tensor_sha(
            {"ids": run.lineage.ids, "parents": run.lineage.parents}),
    }


def run_all(root, seed44, archive):
    outcomes = {}
    for label, scene, seed, _ in EVENTS:
        event = (seed44 if seed == 44 else archive) / label
        registration = read_json(event / "input.json")
        if registration["status"] != "ready":
            raise ValueError(f"Missing qualifying checkpoint for {label}")
        context, settings = verified_inputs(root, registration, event)
        views = dict(zip(FOLDS, (context["dev"][::2], context["dev"][1::2])))
        old_native = archive / label / "100_native"
        stem = f"{registration['event']['step']:05d}"
        with np.load(old_native / f"{stem}_split.npz") as data:
            unique_parents, occurrences = np.unique(data["parent"], return_counts=True)
        if len(unique_parents) != registration["event"]["slots"] or not np.all(occurrences == 2):
            raise ValueError("Reference branch did not record the expected split parent multiset")
        prune_path = old_native / f"{stem}_prune.npz"
        if prune_path.exists():
            with np.load(prune_path) as data:
                pruned_np = data["removed"]
        else:
            pruned_np = np.empty((0,), dtype=np.int64)
        parents = torch.as_tensor(unique_parents, device="cuda")
        pruned = torch.as_tensor(pruned_np, device="cuda")
        folder = root / label
        folder.mkdir()
        stage2.write_json(folder / "event.json", {
            "fork_sha256": registration["files"]["fork_pre_refine.pt"],
            "source_receipt_sha256": stage2.sha(event / "input.json"), "views": views,
            "native_parents": unique_parents.tolist(), "native_pruned_ids": pruned_np.tolist(),
        })
        arms = {}
        for arm in ARMS:
            run = new_run(folder / arm, context, settings)
            arms[arm] = trajectory(run, event / "fork_pre_refine.pt", parents, pruned, arm, views)
            stage2.write_json(run.path / "result.json", arms[arm])
            free_run(run)
            del run
        reference = arms["native"]
        archived_reference = read_json(old_native / "result.json")
        reference_noise = {}
        for fold in FOLDS:
            reference_noise[fold] = abs(reference["scores"]["100"]["scores"][fold]["mse"]
                                        - archived_reference["scores"][fold]["mse"])
            if reference_noise[fold] > 1e-12:
                raise ValueError(f"{label}: archived native reference drifted")
        for record in arms.values():
            if record["final_lineage_sha256"] != reference["final_lineage_sha256"]:
                raise ValueError("Post-edit lineage differed from native")
            for h in ("25", "50", "100", "200"):
                if any(record["scores"][h]["stats"][k] != reference["scores"][h]["stats"][k]
                       for k in ("count", "parameter_bytes", "adam_bytes", "sh_degree", "camera")):
                    raise ValueError("Final Gaussian resources or optimizer schedule differed from native")
        folds = {}
        for h in ("100", "200"):
            rows = []
            for selector, score in (FOLDS, FOLDS[::-1]):
                chosen = min(ARMS, key=lambda arm: (arms[arm]["scores"][h]["scores"][selector]["mse"],
                                                   arm != "native", arm))
                base = reference["scores"][h]["scores"][score]["mse"]
                gain = base - arms[chosen]["scores"][h]["scores"][score]["mse"]
                margin = max(.01 * base, 1e-6, reference_noise[score])
                rows.append(dict(choose=selector, score=score, choice=chosen, gain=gain, margin=margin,
                                 material=gain > margin, harmful=gain < -margin))
            folds[h] = rows
        outcomes[label] = {"scene": scene, "seed": seed, "comparison": folds, "native_noise": reference_noise}
        print(f"{label}: {sum(r['material'] for r in folds['100'])}/2 material directions at 100", flush=True)
        stage2.write_json(root / "progress.json", outcomes)
        del context
        torch.cuda.empty_cache()
    lines = ["# Matched refinement timing screen", "",
             "The native event and three timing variants use the same split parents and prune IDs. "
             "The alternatives defer splitting, pruning, or both by 25 matched optimizer updates. "
             "If a split is deferred after pruning, the designated child IDs are removed at creation. "
             "The four arms have identical model resources once the deferred edits finish.", "",
             "| Fork | Updates | Scoring fold | Oracle choice | Gain vs native | Margin |",
             "| --- | ---: | --- | --- | ---: | ---: |"]
    for label, result in outcomes.items():
        for h, cases in result["comparison"].items():
            for row in cases:
                lines.append(f"| {label} | {h} | {row['score']} | {row['choice']} | "
                             f"{row['gain']:+.3g} | {row['margin']:.3g} |")
    passes = {h: sum(row["material"] for result in outcomes.values()
                     for row in result["comparison"][h]) for h in ("100", "200")}
    gate = passes["100"] == 2 * len(EVENTS)
    lines += ["", f"The registered scientific gate {('passed' if gate else 'missed')}. "
              f"The 100-update outcome is {passes['100']}/8 material directions. "
              f"The 200-update diagnostic is {passes['200']}/8. The official benchmark views stayed sealed.", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
    stage2.write_json(root / "summary.json", dict(events=outcomes, passes=passes, scientific_gate=gate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed44", type=Path, required=True)
    parser.add_argument("--prior-screen", type=Path, required=True)
    args = parser.parse_args()
    root, source, archive = args.output.resolve(), args.seed44.resolve(), args.prior_screen.resolve()
    root.mkdir()
    stage2.write_json(root / "protocol.json", {
        "arms_split_then_prune_update": ARMS, "horizons": HORIZONS, "primary": 100,
        "events": EVENTS, "seed44": str(source), "prior_screen": str(archive),
        "runner_sha256": stage2.sha(Path(__file__)),
        "gate": "Both scoring folds in all four forks exceed 1% of native MSE, 1e-6 MSE and "
                "native replay noise at the primary 100-update horizon.",
        "view_roles": "Alternating reserved development cameras, cross-scored. Official benchmark views sealed.",
    })
    stage2.write_json(root / "environment.json", stage2.configure_runtime(pilot=False))
    run_all(root, source, archive)


if __name__ == "__main__":
    main()
