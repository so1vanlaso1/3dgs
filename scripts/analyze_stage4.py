"""Cross-score the two local selectors with archived full-scene branch measurements."""

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from scipy.stats import spearmanr


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def analyze(root, archive):
    ref = {}
    with (archive / "interventions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["experiment"] == "b" and r["scale"] == 16 and r["view_set"].startswith("dev"):
                key = (r["event"], r["comparison"], r["branch"], r["horizon"], r["view_set"])
                assert key not in ref
                ref[key] = r
    levels = ("L0", "L1", "L2")
    costs = {lev: defaultdict(float) for lev in levels}
    rows, probes, support, active = [], [], [], []
    changed, new_tiles = 0, []
    archive_error = 0.
    for event, region in sorted({(k[0], k[1]) for k in ref}):
        setup = read(root / event / "setup.json")
        spec = read(archive / event / "registration/plan.json")["comparisons"][region]
        actions = spec["candidates"]
        for level in levels:
            totals = costs[level]
            totals["shared_setup"] += setup["total_seconds"] / 2
            totals["proposal_build"] += setup["proposal_seconds"] / 2
            totals["mask_build"] += setup["mask_seconds"] / 2
            data = {a: read(root / event / region / level / a / "measurements.json") for a in actions}
            for d in data.values():
                for k, v in d["phases"].items():
                    totals[k] += v
                for key in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"):
                    totals[key] = max(totals[key], d[key], setup[key])
                if level != "L0":
                    assert len(d["frozen_sha256"]) == 64
                    active.append(d["active_count"])
                if level == "L2":
                    probes.extend(d["audits"].values())
                    support.extend(s["fraction"] for s in d["support"])
                    first, last = (d["audits"][k] for k in ("0", "100"))
                    if first["visible"] and last["visible"]:
                        a, b = set(first["tiles"]), set(last["tiles"])
                        changed += a != b
                        new_tiles.append(len(b - a))
            for h in (0, 10, 25, 50, 100):
                for source, target in (("dev_a", "dev_b"), ("dev_b", "dev_a")):
                    full = {a: ref[event, region, a, h, source]["action_mse"] for a in actions}
                    oracle = min(actions, key=lambda a: (full[a], a))
                    start = time.perf_counter()
                    local = {a: data[a]["scores"][str(h)][source] for a in actions}
                    choice = min(actions, key=lambda a: (local[a], a))
                    totals["selection_rank"] += time.perf_counter() - start
                    if level == "L0":
                        archive_error = max(archive_error, max(abs(local[a]-full[a]) for a in actions))
                        if choice != oracle:
                            raise ValueError(f"L0 choice drift at {event}/{region}/{h}/{source}")
                    selected = ref[event, region, choice, h, target]
                    control = ref[event, region, spec["control"], h, target]["utility"]
                    gap = ref[event, region, oracle, h, target]["utility"] - control
                    gain = selected["utility"] - control
                    margin = selected["threshold"]
                    eligible = gap > margin
                    frame = selected["full_image"]
                    rho = spearmanr(list(full.values()), list(local.values())).statistic
                    rows.append(dict(event=event, region=region, level=level, horizon=h, choose=source, score=target,
                                     control=spec["control"], oracle=oracle, choice=choice, full_gap=gap, gain=gain,
                                     regret=gap-gain, threshold=margin, eligible=eligible,
                                     retention=gain/gap if eligible else None, harmful=gain < -margin,
                                     full_image_gain=frame["utility"],
                                     full_harm=frame["utility"] < -max(1e-6, .01*frame["keep_mse"]),
                                     agreement=oracle == choice, rho=rho if math.isfinite(rho) else None))
    if archive_error > 1e-8:
        raise ValueError(f"Archived L0 MSE differs by {archive_error}")
    assert len(rows) == 240 and len(support) == 3200 and len(probes) == 64
    with (root / "crossfit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for level in levels:
        group = [r for r in rows if r["level"] == level and r["horizon"] == 100]
        eligible = [r for r in group if r["eligible"]]
        harmful = [r for r in group if r["harmful"]]
        base = {(r["event"], r["region"], r["score"]): r for r in rows if r["level"] == "L0" and r["horizon"] == 100}
        cost = costs[level]
        wall = sum(cost[k] for k in ("shared_setup", "restore", "edit_and_neighborhood", "optimization",
                                     "selection_render", "selection_rank"))
        summary[level] = dict(cases=len(group), eligible=len(eligible),
                              retention=sum(r["gain"] for r in eligible)/sum(r["full_gap"] for r in eligible),
                              harmful=len(harmful), harm_magnitudes=[-r["gain"] for r in harmful],
                              negative=sum(r["gain"] < 0 for r in group),
                              worst_gain=min(r["gain"] for r in group),
                              new_harm=sum(not base[r["event"],r["region"],r["score"]]["harmful"] for r in harmful),
                              new_full_harm=sum(r["full_harm"] and not base[r["event"], r["region"], r["score"]]["full_harm"] for r in group),
                              full_harm=sum(r["full_harm"] for r in group), mean_regret=mean(r["regret"] for r in group),
                              min_regret=min(r["regret"] for r in group), max_regret=max(r["regret"] for r in group),
                              agreement=sum(r["agreement"] for r in group), median_rho=median(r["rho"] for r in group if r["rho"] is not None),
                              seconds=wall, costs=dict(cost))
    visible = [p for p in probes if p["visible"]]
    details = dict(levels=summary, l0_max_mse_error=archive_error, active_range=[min(active), max(active)],
                   support_fraction_median=median(support), support_fraction_mean=mean(support),
                   skipped_camera_steps=sum(x==0 for x in support), total_camera_steps=len(support),
                   audit_count=len(visible), audit_pass=sum(p["pass"] for p in visible),
                   max_rgb_error=max(p["rgb_max"] for p in visible),
                   worst_gradient_relative_above_floor=max(v["error_l2"]/v["reference_l2"] for p in visible for v in p["gradients"].values() if v["reference_l2"]>=1e-5),
                   changed_support=changed, same_camera_pairs=len(new_tiles), max_entering_tiles=max(new_tiles))
    (root/"summary.json").write_text(json.dumps(details, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return details


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--archive", type=Path, default=Path("results/stage3_local_20261129"))
    args = cli.parse_args()
    print(json.dumps(analyze(args.output, args.archive), indent=2))
