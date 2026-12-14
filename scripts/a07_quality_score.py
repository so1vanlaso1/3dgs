"""Verify a complete A07 quality scene and report all registered contrasts."""

import math
import struct
import zipfile
from hashlib import sha256 as digest
from statistics import mean

from a07_quality_engine import ARMS, CONTRAST, FORK, Schedule, a, end_step
from run_a05_mip360 import read_json, sha256, write_csv, write_json


def review_archive(root, scenes):
    """Portable evidence after each scored scene, without model tensors or images."""
    tmp = root / "review.zip.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name in (
            "protocol.json",
            "summary.json",
            "aggregate.csv",
            "quality.csv",
            "comparisons.csv",
        ):
            out.write(root / name, name)
        for scene in scenes:
            for arm in ARMS:
                folder = root / scene / arm
                for file in [*folder.glob("*.json"), *folder.glob("*/stats/*")]:
                    if file.is_file() and file.suffix in {".json", ".csv"}:
                        out.write(file, file.relative_to(root))
    tmp.replace(root / "review.zip")


def score_scene(root, scene, job):
    a.stage.A06_ARCHIVE = root / "inputs"
    if sha256(root / "inputs/datasets" / f"{scene}.json") != job["manifest"]:
        raise ValueError("Dataset manifest changed")
    split = a.split_for(scene)
    reference = None
    identity = None
    records = {}
    for arm in ARMS:
        folder = root / scene / arm
        rec = read_json(folder / "completed.json")
        who = rec["identity"]
        order = read_json(folder / "camera_order.json")
        model = "fork.pt" if arm == "prefix" else "final.pt"
        if (
            who["scene"] != scene
            or who["device"] != job["device"]
            or who["protocol"] != sha256(root / "protocol.json")
            or (identity is not None and who != identity)
            or rec["arm"] != arm
            or rec["updates"] != end_step(arm)
            or not 0 < rec["seconds"] < math.inf
            or rec["checkpoint"] != sha256(folder / model)
            or digest(struct.pack("<30000q", *order)).hexdigest() != who["order"]
            or read_json(folder / "development_split.json") != split
            or read_json(folder / "trained.json") != {k: v for k, v in rec.items() if k != "rows"}
        ):
            raise ValueError(f"Unmatched receipt at {folder}")
        records[arm] = rec
        identity = who
        if arm == "prefix":
            continue
        if arm in CONTRAST:
            parent = records["prefix"]
            if (
                rec["parent"] != parent["checkpoint"]
                or rec["prefix_seconds"] != parent["seconds"]
                or rec["seconds"] <= parent["seconds"]
            ):
                raise ValueError(f"Wrong prefix {folder}")
            policy = Schedule(arm, len(split["train"]))
            for step in range(FORK, end_step(arm)):
                policy.choose(step, order[step])
            if (
                policy.uniform.rows != read_json(folder / "decisions.json")
                or policy.counts != rec["counts"]
            ):
                raise ValueError(f"Invalid sampling decisions {folder}")
        modes = {"native", "clip"} if arm == "a0" else {"native", "clip", "raw_clip"}
        if set(rec["rows"]) != modes:
            raise ValueError(f"Missing evaluation {folder}")
        for mode, row in rec["rows"].items():
            if (
                row["updates"] != rec["updates"]
                or row["training_seconds"] != rec["seconds"]
                or row["views"] != len(split["development"])
                or row["sh_degree"] != 3
                or read_json(folder / mode / "stats" / f"metrics_{rec['updates']}.json") != row
            ):
                raise ValueError(f"Wrong evaluation clock/split {folder}")
            views = a.view_hashes(folder, mode, row)
            if list(views) != split["development"] or (
                reference is not None and views != reference
            ):
                raise ValueError(f"Wrong development views {folder}")
            reference = views
    return compare(scene, records)


def compare(scene, records):
    base = records["a0"]["rows"]
    sec = base["native"]["training_seconds"]
    results = []
    for arm, control in CONTRAST.items():
        rec = records[arm]
        b = rec["rows"]["clip"]
        prev = records[control]["rows"]["clip"]
        screen = a.peak.h.screen(b, base["native"], base["clip"], sec)
        native = screen["vs_a0"]
        clip = screen["vs_clipped_a0"]
        row = {
            "scene": scene,
            "arm": arm,
            "control": control,
            "seconds": rec["seconds"],
            "speedup": screen["speedup"],
            "seconds_left": sec / 2 - rec["seconds"],
            "quality_pass": native["joint_win"] and clip["joint_win"],
            "speed_pass": screen["speedup"] >= 2,
            "passed": screen["native_screen_pass"],
            "gaussians": b["gaussians"],
            "peak_bytes": rec["peak_bytes"],
            "delta_seconds": rec["seconds"] - prev["training_seconds"],
        }
        for k in a.s.METRICS:
            row[k] = b[k]
            row["vs_native_a0_" + k] = native[k]
            row["vs_clip_a0_" + k] = clip[k]
            row["vs_control_" + k] = b[k] - prev[k]
            row["ema_minus_raw_" + k] = b[k] - rec["rows"]["raw_clip"][k]
        results.append(row)
    return results


def report(root, scored, jobs):
    scenes = [s for s in jobs if s in scored]
    rows = [r for s in scenes for r in scored[s]]
    write_csv(root / "comparisons.csv", rows)
    quality = []
    for scene in scenes:
        for arm in ARMS:
            if arm == "prefix":
                continue
            rec = read_json(root / scene / arm / "completed.json")
            for mode, row in rec["rows"].items():
                quality.append({"scene": scene, "arm": arm, "mode": mode, **row})
    write_csv(root / "quality.csv", quality)
    summary = []
    for arm, control in CONTRAST.items():
        sub = [r for r in rows if r["arm"] == arm]
        total = sum(r["seconds"] for r in sub)
        counts = {k: sum(r[k] for r in sub) for k in ("speed_pass", "quality_pass", "passed")}
        summary.append(
            {
                "arm": arm,
                "control": control,
                "scenes": len(sub),
                **counts,
                "speedup": sum(
                    r["training_seconds"]
                    for r in quality
                    if r["arm"] == "a0" and r["mode"] == "native"
                )
                / total,
                **{
                    k: mean(r[k] for r in sub)
                    for k in sub[0]
                    if k not in {"scene", "arm", "control", "speedup", *counts}
                },
            }
        )
    write_csv(root / "aggregate.csv", summary)
    write_json(
        root / "summary.json",
        {
            "complete": len(scenes) == len(jobs),
            "scenes": scenes,
            "aggregate": summary,
            "results": rows,
        },
    )
    review_archive(root, scenes)
    print(f"Verified {len(scenes)}/{len(jobs)} scenes. Per-scene passes:", flush=True)
    for r in summary:
        print(
            f"{r['arm']:14} {r['speedup']:.3f}x  quality {r['quality_pass']}/{len(scenes)}  joint {r['passed']}/{len(scenes)}",
            flush=True,
        )
