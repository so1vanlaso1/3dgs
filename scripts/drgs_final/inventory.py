"""Discover relevant campaign evidence without mutating prior runs."""

import json
import zipfile
from pathlib import Path
from statistics import mean

from core import (
    DATA,
    EXT,
    FAST,
    GRAPH,
    HERE,
    METRICS,
    PIN,
    ROOT,
    SCENES,
    archive,
    archive_path,
    load,
    manifest,
    need,
    rows,
    scheduled,
    sha,
    write,
)


def history():
    paired = rows(DATA / "c3_pairs.csv")
    primary = [v for v in paired if v["seed"] == "42"]
    other = [v for v in paired if v["seed"] != "42"]
    official = rows(DATA / "official_pairs.csv")
    need(
        len(primary) == 9 and len(other) == 6 and len(official) == 246,
        "incomplete history",
    )
    failed = [(r["scene"], r["seed"]) for r in paired if r["quality_pass"] != "True"]
    need(failed == [("bicycle", "44")], "development decision changed")
    values = {
        k: mean(
            mean(float(v["png_" + k]) for v in official if v["scene"] == s)
            for s in SCENES
        )
        for k in METRICS[:3]
    }
    speed = sum(float(r["a0_seconds"]) for r in primary) / sum(
        float(r["seconds"]) for r in primary
    )
    need(
        abs(speed - 1.89072) < 0.0001 and abs(values["psnr"] - 27.593039) < 1e-6,
        "archive aggregate",
    )
    return {
        "primary": 9,
        "repeats": 6,
        "quality_pass": 14,
        "failed": failed,
        "speed": speed,
        "saving": 1 - 1 / speed,
        "official": values,
        "views": len(official),
    }


def discover(local=False):
    facts = history()
    assets = []
    reuse = {}
    base = ROOT / "results"

    def add(p, status, **more):
        display = (
            p.relative_to(ROOT).as_posix()
            if p.is_relative_to(ROOT)
            else "~/Downloads/" + p.name
        )
        row = {
            "path": display,
            "status": status,
            "revision": None,
            "configuration": None,
            "dataset": None,
            "protocol": None,
            "resolution": None,
            "seed": None,
            "updates": None,
            "sha256": None,
            "device": None,
            "evaluator": None,
            "near": None,
            "timing": None,
        }
        row.update(more)
        assets.append(row)

    for s in SCENES:
        p = manifest(s)
        add(
            p,
            "available" if p.exists() else "referenced but unavailable",
            dataset=PIN["jobs"][s]["manifest"],
        )
        p = base / "a07_closeout/official" / s / "short/final.pt"
        h = sha(p) if p.exists() else None
        add(
            p,
            ("incompatible clock" if h == PIN["official"][s] else "invalid")
            if h
            else "referenced but unavailable",
            sha256=h,
            expected=PIN["official"][s],
            revision="ef374428",
            configuration="C3_dual_rms",
            dataset=PIN["jobs"][s]["manifest"],
            protocol="official",
            seed=42,
            updates=21000,
            device=PIN["jobs"][s]["device"],
            evaluator=GRAPH,
            near="calibrated",
            timing="historical method",
        )
        if h == PIN["official"][s]:
            try:
                value = archive(s, 42, "closeout", False)
                if value:
                    reuse[s, 42, "closeout"] = value
                    assets[-1]["status"] = (
                        "verified and reusable for geometry and rescoring"
                    )
            except (KeyError, ValueError, OSError) as exc:
                assets[-1].update(status="invalid", reason=str(exc))
        if s not in ("bicycle", "garden"):
            continue
        for i in (42, 43, 44, 45):
            for m in (
                ("DRGS", "standard", "no_rms")
                if i == 42
                else ("control", "fork", "DRGS")
            ):
                a = archive_path(s, i, m)
                try:
                    val = archive(s, i, m)
                except (KeyError, ValueError, OSError) as exc:
                    add(a, "invalid", reason=str(exc))
                    continue
                if val:
                    reuse[s, i, m] = val
                    rec = val["record"]
                    add(
                        a,
                        "verified and reusable",
                        dataset=PIN["jobs"][s]["manifest"],
                        configuration=m,
                        protocol="dev",
                        seed=i,
                        updates=rec["updates"],
                        sha256=rec["checkpoint"],
                        device=rec["identity"]["device"],
                        evaluator=GRAPH,
                        near=rec["identity"]["band"],
                        timing="historical method",
                    )
                else:
                    add(a, "referenced but unavailable", seed=i, configuration=m)
    if local:
        historic = (
            base
            / "final_report_original_template_20261210/archive_check/results/final_report_room_replay_20261119"
        )
        for f in historic.rglob("*"):
            if f.is_file() and f.suffix in (".blend", ".ply", ".json"):
                add(
                    f,
                    "available but incompatible",
                    configuration="Room prototype before DRGS",
                    sha256=sha(f),
                )
        for name in (
            "a06_growth_repair_all9_uncapped",
            "fastgs_all999_20261212_125809",
            "a07_stage2_bonsai",
            "a07_stage4_bonsai",
        ):
            for f in (base / name).rglob("*"):
                if f.is_file() and (
                    f.suffix == ".pt"
                    or f.name
                    in (
                        "point_cloud.ply",
                        "scores.json",
                        "completed.json",
                        "snapshot.json",
                        "protocol.json",
                        "registration.json",
                    )
                ):
                    meta = {
                        "sha256": sha(f),
                        "configuration": name,
                        "device": "GTX 1660 SUPER",
                        "timing": "historical",
                    }
                    scene = next(
                        (
                            s
                            for s in SCENES
                            if any(v.startswith(s + "_") for v in f.parts)
                        ),
                        None,
                    )
                    if scene and name.startswith(("fastgs", "a06")):
                        mp = (
                            base
                            / "a06_growth_repair_all9_uncapped/datasets"
                            / (scene + ".json")
                        )
                        view = load(mp)["views"][0]
                        meta.update(
                            dataset=sha(mp),
                            protocol="official",
                            scene=scene,
                            seed=42,
                            near=0.01,
                            evaluator=GRAPH,
                            resolution=[view["camera_width"], view["camera_height"]],
                        )
                        if name.startswith("fastgs"):
                            snap = f.parent / "snapshot.json"
                            meta.update(
                                revision=FAST,
                                updates=load(snap)["updates"]
                                if snap.exists()
                                else 30000,
                            )
                        else:
                            r = load(
                                base
                                / name
                                / "runs"
                                / (scene + "_a06_s42")
                                / "completed.json"
                            )
                            meta.update(
                                configuration=r["spec"], updates=r["spec"]["steps"]
                            )
                            if f.name == "final_post_update.pt":
                                need(meta["sha256"] == r["checkpoint_sha256"], f)
                    add(f, "available but incompatible", **meta)
        for f in sorted((Path.home() / "Downloads").glob("review*/*.zip")) + sorted(
            (Path.home() / "Downloads").glob("review_*.zip")
        ):
            if f.stem.removeprefix("review_") not in (
                "closeout",
                *[
                    f"4{x}"
                    for x in list("jklmnopqrstuvwxyz") + ["aa", "ab", "ac", "ad"]
                ],
            ):
                continue
            h = sha(f)
            with zipfile.ZipFile(f) as z:
                ok = (
                    not z.testzip()
                    and len(z.namelist()) == len(set(z.namelist()))
                    and h == PIN.get(f.stem.removeprefix("review_"), h)
                )
                add(
                    f,
                    "verified historical evidence" if ok else "invalid",
                    sha256=h,
                    entries=len(z.namelist()),
                )
    else:
        for root in base.glob("a07*"):
            if not root.is_dir():
                continue
            for f in root.rglob("*"):
                if f.is_file() and (
                    f.name
                    in (
                        "final.pt",
                        "ema.pt",
                        "fork.pt",
                        "registration.json",
                        "completed.json",
                        "trained.json",
                        "protocol.json",
                        "summary.json",
                        "comparisons.csv",
                    )
                    or f.name.startswith("ckpt_")
                ):
                    info = {}
                    rp = f.parent / "trained.json"
                    try:
                        if rp.exists():
                            record = load(rp)
                            ident = record.get("identity", {})
                            info = {
                                "updates": record.get("updates"),
                                "configuration": record.get(
                                    "config", record.get("arm")
                                ),
                                "seed": ident.get("seed"),
                                "near": ident.get("band"),
                                "device": ident.get("device"),
                                "protocol": ident.get("protocol"),
                                "timing": record.get("seconds"),
                            }
                        h = (
                            sha(f)
                            if f.suffix != ".pt" or not rp.exists()
                            else record.get(
                                "ema" if f.name == "ema.pt" else "checkpoint"
                            )
                        )
                        add(
                            f,
                            "historical only",
                            sha256=h,
                            digest_source="receipt only"
                            if f.suffix == ".pt" and rp.exists()
                            else "bytes",
                            **info,
                        )
                    except Exception as exc:  # noqa: BLE001 - preserve extraction when Blender fails
                        add(f, "invalid", reason=str(exc))
    for f in DATA.glob("*.csv"):
        add(f, "historical evidence", sha256=sha(f))
    return {"history": facts, "assets": assets}, reuse


def estimate(jobs):
    planned = list(jobs.values())
    primary = {r["scene"]: r for r in rows(DATA / "c3_pairs.csv") if r["seed"] == "42"}
    seconds = 0
    views = 0
    count = 0
    for j in planned:
        if j["protocol"] == "mesh":
            continue
        s, m = j["scene"], j["method"]
        ref = primary[s]
        seconds += (
            j["new_updates"]
            * float(ref["a0_seconds" if m == "control" or m in EXT else "seconds"])
            / (30000 if m == "control" or m in EXT else 21000)
        )
        n = next(int(v["views"]) for v in [ref])
        if j["protocol"] in ("official", "closeout"):
            n = sum(v["scene"] == s for v in rows(DATA / "official_pairs.csv"))
        k = 1
        if j["protocol"] == "dev" and j["seed"] == 42 and m in ("control", "DRGS"):
            k += 9 if m == "control" else 7
        if j["protocol"] != "official" and m == "control":
            k += 1
        if m == "DRGS":
            count += n
        views += k * n
    return {
        "new_trajectories": sum(j["new_updates"] > 0 for j in planned),
        "new_updates": sum(j["new_updates"] for j in planned),
        "reused": sum(j["source"] is not None for j in planned),
        "mesh_arms": sum(j["protocol"] == "mesh" for j in planned),
        "min_pairs": views,
        "max_pairs": views + count,
        "proxy_gpu_hours": round(seconds / 3600, 2),
        "estimated_peak_gib": "8–40 per device, external unmeasured",
        "estimated_disk_gib": "250–500 including ZIP64, check actual pilot",
    }


def report_inventory(p, obj, work):
    write(p / "FINAL_BENCHMARK_INVENTORY.json", dict(obj, workload=work))
    from collections import Counter

    counts = Counter(r["status"] for r in obj["assets"])
    text = [
        "# Final evidence inventory",
        "",
        "This inventory covers the project evidence roots visible on this machine. The companion JSON lists paths, digests, decisions and unknowns. Referenced Calypso artifacts are checked again on the remote host. Unpinned historical files are excluded from training reuse.",
        "",
        *[f"- {k} — {v}" for k, v in counts.items()],
        "",
        "## Workload for this inventory",
        "",
        *[f"- {k} — {v}" for k, v in work.items()],
        "",
        "The estimate uses measured development times per update and the project control as a placeholder for both external implementations. It excludes setup, export, meshing and scoring. Actual GPU hours and disk consumption may differ substantially.",
        "",
        "Only sealed full endpoints, calibration decisions and shared forks qualify. Original Graphdeco and comparable FastGS timings, official project controls, complete milestone series, full alternate-backbone predictions and direct DRGS edit verification require execution. No historical mesh is accepted as DRGS. Historical reset and growth controls concern an earlier schedule.",
        "",
        "## Recovered measurements",
        "",
        json.dumps(obj["history"]),
    ]
    write(p / "FINAL_BENCHMARK_INVENTORY.md", "\n".join(text) + "\n")


if __name__ == "__main__":
    obj, reuse = discover(True)
    work = estimate(scheduled(reuse))
    report_inventory(HERE, obj, work)
    print(work)
