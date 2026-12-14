"""Audit completed A07 Stage 1 receipts and summarize the local comparisons."""

import argparse
import csv
from hashlib import sha256 as hash_bytes
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from a07_stage1 import A06_ARCHIVE, DEVELOPMENT_SCENES, FASTGS_REVISION, MILESTONES, PROFILE_WINDOWS, SCENES
from run_a05_mip360 import read_json, sha256, write_csv, write_json
from score_a06_png import GRAPHDECO_REVISION, METRICS


GPU = "NVIDIA GeForce GTX 1660 SUPER"


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archived_results(verify_pngs):
    provenance = read_json(A06_ARCHIVE / "graphdeco_summary.json")
    require(provenance["evaluator_revision"] == GRAPHDECO_REVISION, "A06 scorer revision differs")
    require(provenance["campaign_protocol_sha256"] == sha256(A06_ARCHIVE / "protocol.json"),
            "A06 archive protocol changed")
    environment, = read_json(A06_ARCHIVE / "environment.json")
    require(environment["gpu"] == GPU, "A06 archive uses a different GPU model")

    grouped = {}
    for row in table(A06_ARCHIVE / "graphdeco_per_view.csv"):
        grouped.setdefault(row["scene"], []).append(row)
    scenes = {}
    for row in table(A06_ARCHIVE / "graphdeco_per_scene.csv"):
        scene = row["scene"]
        run = A06_ARCHIVE / "runs" / f"{scene}_a06_s42"
        result = read_json(run / "result.json")
        require(row["arm"] == "a06" and row["seed"] == "42" and row["split"] == "official_test",
                f"Unexpected archive protocol for {scene}")
        views = table(run / "stats/views_30000.csv")
        require([(r["view"], r["target_sha256"]) for r in grouped[scene]] ==
                [(r["name"], r["decoded_rgb_sha256"]) for r in views],
                f"Archived scores use unexpected targets for {scene}")
        require(all(isclose(float(row[metric]), mean(float(v[metric]) for v in grouped[scene]))
                    for metric in METRICS), f"Archived per-view means differ for {scene}")
        require(result["metrics"][-1]["updates"] == 30000 and len(views) == int(row["views"]),
                f"Incomplete archive for {scene}")
        if verify_pngs:
            from PIL import Image

            for index, view in enumerate(views):
                width, height = int(view["width"]), int(view["height"])
                path = run / "renders" / f"{index:04}.png"
                with Image.open(path) as pair:
                    require(pair.size == (2 * width, height), f"Unexpected render dimensions in {path}")
                    rgb = pair.crop((0, 0, width, height)).convert("RGB").tobytes()
                require(hash_bytes(rgb).hexdigest() == view["decoded_rgb_sha256"],
                        f"Archived target RGB differs in {path}")
        scenes[scene] = (result, views, row)
    require(set(scenes) == set(SCENES), "Wrong scene coverage in A06 archive")
    return scenes, environment["gpu_uuid"]


def check_environment(root, run, scene, uuid):
    info = read_json(run / "environment.json")
    require(info["gpu"] == GPU and info["driver"].split(",")[0] == f"GPU-{uuid}",
            f"Different GPU in {run}")
    require(info["inputs_sha256"] == sha256(A06_ARCHIVE / "datasets" / f"{scene}.json"),
            f"Different input manifest in {run}")
    if root is not None:
        protocol = read_json(root / "protocol.json")
        require(info["script_sha256"] == protocol["script_sha256"] and protocol["seed"] == 42,
                f"Runner provenance differs in {run}")
        require(protocol["a06_protocol_sha256"] == sha256(A06_ARCHIVE / "protocol.json"),
                f"Archive protocol differs in {root}")
    return info


def check_a06(run, archived):
    result = read_json(run / "result.json")
    spec = result["spec"]
    require(spec["steps"] == 30000 and spec["seed"] == 42 and
            result["initial_sha256"] == archived["initial_sha256"] and
            result["camera_sequence_sha256"] == archived["camera_sequence_sha256"],
            f"A06 initialization or camera sequence differs in {run}")
    return result


def scored_run(root, scene, arm, source, uuid, verify_pngs):
    run = root / f"{scene}_{arm}"
    info = check_environment(root, run, scene, uuid)
    require(tuple(info["milestones"]) == MILESTONES and not info["profile_windows"],
            f"Unexpected timing protocol in {run}")
    archived, views, _ = source
    if arm == "a06":
        check_a06(run, archived)
    else:
        preset = read_json(run / "preset.json")
        expected_script = "train_base.sh" if arm == "fastgs" else "train_big.sh"
        require(preset["script"] == expected_script and preset["revision"] == FASTGS_REVISION and
                preset["seed"] == 42 and preset["effective_arguments"]["resolution"] == 1 and
                preset["effective_arguments"]["data_device"] == "cpu",
                f"Unexpected FastGS preset in {run}")
        require(read_json(run / "completed.json")["steps"] == 30000 and
                (run / "point_cloud/iteration_30000/point_cloud.ply").stat().st_size > 0,
                f"Incomplete run in {run}")
    expected = [(r["name"], int(r["width"]), int(r["height"]), r["decoded_rgb_sha256"]) for r in views]
    previous_time = 0
    for step in MILESTONES:
        path = run / f"step_{step:05}" / "snapshot.json"
        snapshot = read_json(path)
        score = read_json(path.with_name("scores.json"))
        actual = [(r["name"], r["width"], r["height"], r["sha256"]) for r in snapshot["views"]]
        require(actual == expected, f"Target mismatch at {path}")
        require(score["evaluator_revision"] == GRAPHDECO_REVISION and
                score["sources"]["snapshot_sha256"] == sha256(path) and
                len(score["sources"]["png_sha256"]) == len(actual),
                f"Stale or incomplete scoring receipt at {path}")
        if verify_pngs:
            pngs = {p.name: sha256(p) for p in path.parent.glob("*.png")}
            require(pngs == score["sources"]["png_sha256"], f"Render bytes changed at {path.parent}")
        row = score["summary"]
        require(row["scene"] == scene and row["arm"] == arm and row["updates"] == step and
                row["views"] == len(actual) and all(row[k] == v for k, v in snapshot.items() if k != "views"),
                f"Score metadata differs from snapshot at {path}")
        require(len(score["per_view"]) == len(actual) and
                all(isfinite(row[metric]) and isclose(row[metric], mean(values))
                    for metric, values in zip(METRICS, zip(*score["per_view"]))) and
                all(len(values) == len(METRICS) for values in score["per_view"]),
                f"Invalid per-view metrics at {path}")
        require(isfinite(row["training_seconds"]) and row["training_seconds"] > previous_time,
                f"Invalid training clock at {path}")
        previous_time = row["training_seconds"]
        yield row


def profile_run(root, scene, source, uuid):
    run = root / f"{scene}_a06_profile"
    info = check_environment(root, run, scene, uuid)
    require(info["milestones"] == [30000] and
            [tuple(window) for window in info["profile_windows"]] == list(PROFILE_WINDOWS),
            f"Unexpected profile windows in {run}")
    check_a06(run, source[0])
    return profile_rows(run, scene, PROFILE_WINDOWS, "full")


def prefix_profile(run, uuid):
    scene = "bonsai"
    info = check_environment(None, run, scene, uuid)
    original = read_json(A06_ARCHIVE / "runs/bonsai_a06_s42/experiment.json")
    replay = read_json(run / "experiment.json")
    steps = replay["completed_updates"]
    windows = PROFILE_WINDOWS[:2]
    require(info["milestones"] == [steps] and steps == 3012 and replay["finite_parameters"] and
            replay["seed"] == original["seed"] == 42 and
            replay["initial_sha256"] == original["initial_sha256"] and
            replay["camera_sequence"] == original["camera_sequence"][:steps] and
            [tuple(window) for window in info["profile_windows"]] == list(windows),
            f"Early A06 replay differs from its archived prefix at {run}")
    return profile_rows(run, scene, windows, "early_prefix")


def profile_rows(run, scene, windows, coverage):
    profile = read_json(run / "profile.json")
    components = table(run / "profile_components.csv")
    require([(row["start"], row["stop_exclusive"]) for row in profile] == list(windows),
            f"Incomplete trace coverage in {run}")
    for begin, end in windows:
        label = f"trace_{begin:05}"
        require((run / f"{label}.json").stat().st_size > 0, f"Empty trace {label} in {run}")
        rows = [row for row in components if row["trace"] == label]
        totals = {row["region"]: float(row["cuda_exclusive_ms"]) for row in rows}
        total = sum(value for region, value in totals.items() if "/" not in region)
        for row in rows:
            cuda_ms = totals[row["region"]]
            yield dict(scene=scene, coverage=coverage, first_step=begin, end_exclusive=end, region=row["region"],
                       cuda_ms_per_update=cuda_ms / (end - begin), cuda_activity_share=cuda_ms / total,
                       host_cuda_wait_ms=float(row["host_cuda_wait_ms"] or 0))


def endpoint_gap(scene, control, reference, clock):
    a06_time = control["training_seconds"]
    fastgs_time = reference["training_seconds"]
    budget = 1.25 * fastgs_time
    row = dict(scene=scene, reference=reference["arm"], a06_clock=clock, views=reference["views"],
               a06_minutes=a06_time / 60, reference_minutes=fastgs_time / 60,
               a06_time_ratio=a06_time / fastgs_time, a07_target_minutes=budget / 60,
               required_a06_speedup=a06_time / budget)
    for field in (*METRICS, "gaussians", "peak_reserved_bytes"):
        row[f"a06_{field}"] = control[field]
        row[f"reference_{field}"] = reference[field]
        row[f"reference_minus_a06_{field}"] = reference[field] - control[field]
    return row


def plot(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenes = [scene for scene in DEVELOPMENT_SCENES if len({r["arm"] for r in rows if r["scene"] == scene}) > 1]
    scenes = scenes or DEVELOPMENT_SCENES
    fig, axes = plt.subplots(len(scenes), len(METRICS), figsize=(12, max(4, 2.65 * len(scenes))),
                            layout="constrained", squeeze=False)
    arms = (("a06", "A06", "#345995"), ("fastgs", "FastGS", "#0b806d"),
            ("fastgs_big", "FastGS-Big", "#c45534"))
    for col, (metric, title) in enumerate(zip(METRICS, ("PSNR (dB)", "SSIM", "VGG LPIPS"))):
        for index, scene in enumerate(scenes):
            ax = axes[index, col]
            for arm, label, color in arms:
                selected = sorted((r for r in rows if r["scene"] == scene and r["arm"] == arm),
                                  key=lambda r: r["updates"])
                if selected:
                    ax.plot([r["training_seconds"] / 60 for r in selected], [r[metric] for r in selected],
                            marker="o", markersize=3, linewidth=1.6, color=color, label=label)
            ax.grid(alpha=0.22)
            if index == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(scene.capitalize())
            if index == len(scenes) - 1:
                ax.set_xlabel("Training time (min)")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_nine_scene_comparison(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda row: row["scene"])
    positions = list(range(len(rows)))
    a06_color, fastgs_color = "#345995", "#0b806d"
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True, layout="constrained")
    fig.suptitle("Stage 1 on the GTX 1660 SUPER · 30,000 iterations")
    timing = axes[0, 0]
    timing.barh([y - 0.18 for y in positions], [r["a06_minutes"] for r in rows],
                height=0.34, label="Archived A06", color=a06_color)
    timing.barh([y + 0.18 for y in positions], [r["reference_minutes"] for r in rows],
                height=0.34, label="Base FastGS", color=fastgs_color)
    timing.set_title("Training time (min)")
    fig.legend(*timing.get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    for ax, metric, title in zip((axes[0, 1], axes[1, 0], axes[1, 1]), METRICS,
                                 ("Δ PSNR (dB ↑)", "Δ SSIM (↑)", "Δ VGG LPIPS (↓)")):
        values = [r[f"reference_minus_a06_{metric}"] for r in rows]
        direction = -1 if metric == "lpips_vgg" else 1
        ax.barh(positions, values, height=0.55,
                color=[fastgs_color if direction * value > 0 else a06_color for value in values])
        ax.axvline(0, color="#555", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Base FastGS minus A06")
    timing.set_yticks(positions, [r["scene"].capitalize() for r in rows])
    timing.invert_yaxis()
    for ax in axes.flat:
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("completion", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--verify-pngs", action="store_true", help="Verify archived targets and scored PNG hashes")
    parser.add_argument("--a06-prefix-profile", type=Path, help="Include the recorded early A06 profile on Bonsai")
    args = parser.parse_args()
    archive, uuid = archived_results(args.verify_pngs)
    base_status = {r["run"]: r for r in read_json(args.base / "suite_progress.json")}
    rows = []
    for scene in SCENES:
        status = base_status[f"{scene}_fastgs"]
        require(status["return_code"] == status.get("score_return_code") == 0,
                f"Base FastGS is incomplete on {scene}")
        rows.extend(scored_run(args.base, scene, "fastgs", archive[scene], uuid, args.verify_pngs))
    endpoints = {(r["scene"], r["arm"]): r for r in rows if r["updates"] == 30000}
    historical = []
    for scene in SCENES:
        result, _, metrics = archive[scene]
        control = dict(result["metrics"][-1], **{k: float(metrics[k]) for k in METRICS})
        historical.append(endpoint_gap(scene, control, endpoints[scene, "fastgs"], "archive"))

    progress = args.completion / "suite_progress.json"
    status = {r["run"]: r for r in read_json(progress)} if progress.exists() else {}
    pending = []
    profiles = list(prefix_profile(args.a06_prefix_profile, uuid)) if args.a06_prefix_profile else []
    for scene in DEVELOPMENT_SCENES:
        for arm in ("fastgs_big", "a06", "a06_profile"):
            tag = f"{scene}_{arm}"
            receipt = status.get(tag, {})
            complete = receipt.get("return_code") == 0
            if arm == "a06_profile" and complete:
                complete = (args.completion / tag / "profile_components.csv").exists()
                if complete:
                    profiles.extend(profile_run(args.completion, scene, archive[scene], uuid))
            elif complete:
                complete = receipt.get("score_return_code") == 0
                if complete:
                    rows.extend(scored_run(args.completion, scene, arm, archive[scene], uuid, args.verify_pngs))
            if not complete:
                pending.append(tag)
    require(not args.require_complete or not pending, f"Runs still pending or failed: {', '.join(pending)}")
    endpoints = {(r["scene"], r["arm"]): r for r in rows if r["updates"] == 30000}
    matched = [endpoint_gap(scene, endpoints[scene, "a06"], endpoints[scene, arm], "stage1")
               for scene in DEVELOPMENT_SCENES for arm in ("fastgs", "fastgs_big")
               if (scene, "a06") in endpoints and (scene, arm) in endpoints]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "quality_vs_time.csv", rows)
    write_csv(args.out / "a06_archive_native_quality_vs_time.csv", (
        dict(scene=scene, **checkpoint) for scene in SCENES for checkpoint in archive[scene][0]["metrics"]
    ))
    write_csv(args.out / "fastgs_vs_archived_a06.csv", historical)
    write_csv(args.out / "matched_runtime_gaps.csv", matched)
    write_csv(args.out / "profile_by_window.csv", profiles)
    plot(args.out / "quality_vs_time.png", rows)
    plot_nine_scene_comparison(args.out / "all9_comparison.png", historical)
    write_json(args.out / "audit.json", dict(
        base_source=str(args.base.resolve()), completion_source=str(args.completion.resolve()),
        a06_archive=str(A06_ARCHIVE), gpu_uuid=uuid, evaluator_revision=GRAPHDECO_REVISION,
        base_scenes=len(SCENES), base_final_views=sum(row["views"] for row in historical),
        base_verified_milestone_views=sum(row["views"] for row in historical) * len(MILESTONES),
        completed_matched_pairs=len(matched), profile_windows=len({(r["scene"], r["first_step"]) for r in profiles}),
        a06_prefix_profile=str(args.a06_prefix_profile.resolve()) if args.a06_prefix_profile else None,
        pngs_reverified=args.verify_pngs, additional_jobs_without_completed_receipts=pending,
    ))


if __name__ == "__main__":
    main()
