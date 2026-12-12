"""Audit the saved A06 late refinement and opacity-reset intervals on CPU."""

import argparse
from pathlib import Path
from statistics import mean

from a07_stage1 import A06_ARCHIVE, SCENES
from run_a05_mip360 import QUALITY, read_json, sha256, write_csv, write_json


def audit(archive, output):
    protocol = read_json(archive / "protocol.json")
    events, windows, scene_rows, artifacts = [], [], [], {}
    for scene in SCENES:
        job, = [job for job in protocol["jobs"] if job["scene"] == scene]
        first, stop = 15_000, job["refine_stop"]
        interval, reset = job["refine_every"], job["reset_every"]
        run = archive / "runs" / job["id"]
        growth_path = run / "growth.json"
        history = read_json(growth_path)
        artifacts[str(growth_path.relative_to(archive))] = sha256(growth_path)
        live = history[0]["before"]
        for event in history:
            if (event["before"] != live or event["added"] != event["duplicated"] + event["split"]
                    or event["after"] != live + event["added"] - event["pruned"] - event["recycled"]):
                raise ValueError(f"{scene}, invalid population accounting at {event['step']}")
            live = event["after"]
        late = [event for event in history if first <= event["step"] < stop]
        if [event["step"] for event in late] != list(range(first, stop, interval)):
            raise ValueError(f"{scene}, incomplete refinement series")
        snapshots = {}
        for updates in (first, stop, job["steps"]):
            path = run / "stats" / f"metrics_{updates:05}.json"
            snapshots[updates] = read_json(path)
            artifacts[str(path.relative_to(archive))] = sha256(path)
        if (snapshots[first]["gaussians"] != late[0]["before"]
                or any(snapshots[n]["gaussians"] != live for n in (stop, job["steps"]))):
            raise ValueError(f"{scene}, checkpoint and edit counts disagree")
        when = {
            0: "reset_after_refinement",
            interval: "first_refinement_after_reset",
        }
        scene_events = [
            dict(scene=scene, phase=when.get(row["step"] % reset, "other_refinement"), **row)
            for row in late
        ]
        events.extend(scene_events)
        totals = {key: sum(row[key] for row in late) for key in ("added", "recycled", "pruned")}
        post_reset = [row for row in scene_events if row["phase"] == "first_refinement_after_reset"]
        post_reset_prunes = sum(row["pruned"] for row in post_reset)
        scene_rows.append(dict(
            scene=scene, **totals, net=late[-1]["after"] - late[0]["before"],
            immediate_post_reset_pruned=post_reset_prunes,
            immediate_post_reset_prune_fraction=post_reset_prunes / totals["pruned"],
        ))
        for start, end in ((first, stop), (stop, job["steps"])):
            left, right = snapshots[start], snapshots[end]
            windows.append(dict(
                scene=scene, start_updates=start, end_updates=end,
                elapsed_seconds=right["training_seconds"] - left["training_seconds"],
                gaussian_delta=right["gaussians"] - left["gaussians"],
                **{f"delta_{metric}": right[metric] - left[metric] for metric in QUALITY},
            ))

    summed = {key: sum(row[key] for row in scene_rows) for key in (
        "added", "recycled", "pruned", "net", "immediate_post_reset_pruned",
    )}
    write_json(output / "audit.json", dict(
        archive=str(archive.resolve()), protocol_sha256=sha256(archive / "protocol.json"),
        input_sha256=artifacts, scenes=len(scene_rows), refinement_events=len(events),
        totals=summed,
        immediate_post_reset_prune_fraction=summed["immediate_post_reset_pruned"] / summed["pruned"],
        mean_late_refinement_seconds=mean(row["elapsed_seconds"] for row in windows
                                          if row["start_updates"] == 15_000),
        evidence="Observational, native A06 metrics; no per-Gaussian identity or intervention evidence.",
    ))
    write_csv(output / "late_refinement_events.csv", events)
    write_csv(output / "scene_churn.csv", scene_rows)
    write_csv(output / "archived_quality_windows.csv", windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", type=Path, default=A06_ARCHIVE)
    args = parser.parse_args()
    audit(args.archive, args.out)
