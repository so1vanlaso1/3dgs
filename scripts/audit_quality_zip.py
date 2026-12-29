"""Offline audit of the eight-scene Calypso quality screen. No extraction or training."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import struct
import zipfile
from pathlib import Path
from statistics import mean

import a07_quality_data as data
import a07_quality_engine as e
import a07_quality_score as score
from run_a05_mip360 import REPO, sha256, write_csv, write_json

METRICS = ("psnr", "ssim", "lpips_vgg")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def audit(z, inputs, out):
    def read(name):
        return json.loads(z.read(name))

    def rows(name):
        return list(csv.DictReader(io.StringIO(z.read(name).decode(), newline="")))

    def verify_csv(name, records):
        check(rows(name) == [{k: str(v) for k, v in r.items()} for r in records], name)

    check(len(z.namelist()) == len(set(z.namelist())) and z.testzip() is None, "archive integrity")
    p = read("protocol.json")
    s = read("summary.json")
    jobs = p["jobs"]
    devices = list(dict.fromkeys(j["device"] for j in jobs.values()))
    check(s["complete"] and s["scenes"] == list(jobs) and set(jobs) == set(e.a.OTHER), "scene set")
    check(
        p["contrasts"] == e.CONTRAST and p["sources"] == data.sources() and p["seed"] == 42,
        "registration",
    )
    check(len(devices) == 2, "two GPUs")
    protocol = digest(z.read("protocol.json"))
    e.a.stage.A06_ARCHIVE = inputs
    quality, comparisons, paired, gaps = [], [], [], []
    decisions = 0
    nviews = 0
    for i, (scene, job) in enumerate(jobs.items()):
        check(job["device"] == devices[i % 2], scene)
        raw = (inputs / "datasets" / f"{scene}.json").read_bytes()
        check(digest(raw.replace(b"\r\n", b"\n")) == job["manifest"], scene + " manifest")
        split = e.a.split_for(scene)
        n = len(split["train"])
        nviews += len(split["development"])
        records, views = {}, {}
        reference = None
        for arm in e.ARMS:
            path = f"{scene}/{arm}/"
            rec = read(path + "completed.json")
            who = rec["identity"]
            check(
                rec["arm"] == arm
                and rec["updates"] == e.end_step(arm)
                and 0 < rec["seconds"] < math.inf,
                path,
            )
            check(
                read(path + "trained.json") == {k: v for k, v in rec.items() if k != "rows"},
                path + "receipt",
            )
            check(
                who["protocol"] == protocol
                and who["device"] == job["device"]
                and who["scene"] == scene
                and who["torch"] == p["runtime"]["torch"]
                and (not records or who == records["a0"]["identity"]),
                path + "identity",
            )
            check(read(path + "development_split.json") == split, path + "split")
            order = read(path + "camera_order.json")
            check(
                digest(struct.pack("<30000q", *order)) == who["order"]
                and min(order) == 0
                and max(order) == n - 1
                and all(
                    len(set(order[t : t + n])) == len(order[t : t + n])
                    for t in range(0, len(order), n)
                ),
                path + "order",
            )
            hist = read(path + "growth.json")
            stop = 20001 if arm == "a0" else e.GROW_STOP if arm in e.GROW else e.FORK
            check([h["step"] for h in hist] == list(range(600, stop, 100)), path + "growth")
            check(
                all(
                    h["before"] + h["added"] - h["recycled"] - h["pruned"] == h["after"]
                    for h in hist
                )
                and all(x["after"] == y["before"] for x, y in itertools.pairwise(hist)),
                path + "population",
            )
            records[arm] = rec
            if arm == "prefix":
                prefix = hist
                continue
            if arm in e.CONTRAST:
                parent = records["prefix"]
                check(
                    rec["parent"] == parent["checkpoint"]
                    and rec["prefix_seconds"] == parent["seconds"] < rec["seconds"]
                    and hist[: len(prefix)] == prefix,
                    path + "fork",
                )
                policy = e.Schedule(arm, n)
                for t in range(e.FORK, rec["updates"]):
                    policy.choose(t, order[t])
                check(
                    policy.counts == rec["counts"]
                    and policy.uniform.rows == read(path + "decisions.json"),
                    path + "policy",
                )
                decisions += len(policy.uniform.rows)
            modes = {"native", "clip"} if arm == "a0" else {"native", "clip", "raw_clip"}
            check(set(rec["rows"]) == modes, path + "endpoints")
            for mode, row in rec["rows"].items():
                f = path + mode + "/stats/"
                step = rec["updates"]
                check(
                    read(f + f"metrics_{step}.json") == row
                    and row["training_seconds"] == rec["seconds"]
                    and row["updates"] == step
                    and row["sh_degree"] == 3
                    and row["gaussians"] == hist[-1]["after"],
                    f,
                )
                v = rows(f + f"views_{step}.csv")
                ids = [(r["name"], r["decoded_rgb_sha256"], r["width"], r["height"]) for r in v]
                check(
                    len(v) == row["views"]
                    and [r[0] for r in ids] == split["development"]
                    and (reference is None or ids == reference),
                    f + "views",
                )
                reference = ids
                for k in (*METRICS, "lpips_alex"):
                    check(math.isclose(mean(float(r[k]) for r in v), row[k], abs_tol=1e-8), f + k)
                quality.append(dict(scene=scene, arm=arm, mode=mode, **row))
                views[arm, mode] = v
        for r in score.compare(scene, records):
            arm = r["arm"]
            base = records["a0"]["rows"]
            budget = records["a0"]["seconds"] / 2
            delta = {
                k: r[k] - (min if k == "lpips_vgg" else max)(v[k] for v in base.values())
                for k in METRICS
            }
            win = delta["psnr"] > 0 and delta["ssim"] > 0 and delta["lpips_vgg"] < 0
            fast = r["seconds"] <= budget
            check(
                (win, fast, win and fast) == (r["quality_pass"], r["speed_pass"], r["passed"]),
                scene + arm,
            )
            comparisons.append(r)
            gaps.append(
                dict(
                    scene=scene,
                    arm=arm,
                    budget=budget,
                    seconds=r["seconds"],
                    speedup=r["speedup"],
                    seconds_left=r["seconds_left"],
                    **delta,
                    quality_pass=win,
                    speed_pass=fast,
                    passed=win and fast,
                )
            )
            for idx, v in enumerate(views[arm, "clip"]):
                ref = {
                    label: views[key][idx]
                    for label, key in [
                        ("control", (r["control"], "clip")),
                        ("native", ("a0", "native")),
                        ("clip", ("a0", "clip")),
                    ]
                }
                paired.append(
                    dict(
                        scene=scene,
                        arm=arm,
                        view=v["name"],
                        control=r["control"],
                        **{
                            label + "_" + k: float(v[k]) - float(w[k])
                            for label, w in ref.items()
                            for k in METRICS
                        },
                    )
                )
        print("Verified", scene, job["device"][:8], len(split["development"]))
    check(comparisons == s["results"], "summary comparisons")
    verify_csv("quality.csv", quality)
    verify_csv("comparisons.csv", comparisons)
    agg = []
    for arm, control in e.CONTRAST.items():
        sub = [r for r in comparisons if r["arm"] == arm]
        counts = {k: sum(r[k] for r in sub) for k in ("speed_pass", "quality_pass", "passed")}
        speed = sum(
            r["training_seconds"] for r in quality if r["arm"] == "a0" and r["mode"] == "native"
        ) / sum(r["seconds"] for r in sub)
        agg.append(
            dict(
                arm=arm,
                control=control,
                scenes=len(sub),
                **counts,
                speedup=speed,
                **{
                    k: mean(r[k] for r in sub)
                    for k in sub[0]
                    if k not in {"arm", "scene", "control", "speedup", *counts}
                },
            )
        )
    check(agg == s["aggregate"], "summary aggregates")
    verify_csv("aggregate.csv", agg)
    out.mkdir(exist_ok=True, parents=True)
    for name, table in [
        ("aggregate", agg),
        ("quality", quality),
        ("comparisons", comparisons),
        ("strict_gaps", gaps),
        ("paired_views", paired),
    ]:
        write_csv(out / (name + ".csv"), table)
    result = {
        "archive_sha256": sha256(Path(z.filename)),
        "protocol_sha256": protocol,
        "seed": p["seed"],
        "sources": len(p["sources"]),
        "lanes": {d: [k for k, v in jobs.items() if v["device"] == d] for d in devices},
        "receipts": len(jobs) * len(e.ARMS),
        "decisions": decisions,
        "development_views": nviews,
        "endpoints": len(quality),
        "view_rows": sum(r["views"] for r in quality),
        "passes": sum(r["passed"] for r in gaps),
        "comparisons": len(gaps),
        "limitation": "Checkpoint files and original images are excluded. No tensor rehash or rerender.",
    }
    write_json(out / "audit.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--inputs", type=Path, default=REPO / "results/a07_quality_check/inputs")
    parser.add_argument("--out", type=Path, default=REPO / "results/a07_quality_audit")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        audit(archive, args.inputs, args.out)
