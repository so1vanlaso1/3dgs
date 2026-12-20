"""CPU verification for a Calypso download where A0 symlinks were not copied."""

import argparse
import csv
import hashlib
import struct
from pathlib import Path
from statistics import mean, median

import a07_generalize as a
from recover_a07_generalization import audit_pair

MODES = {"a0": ("native", "clip"), "uniform": ("native", "clip", "peak")}
LABELS = {("uniform", "clip"): "uniform", ("uniform", "peak"): "peak"}
QUALITY = ("psnr", "ssim", "lpips_vgg")


class Pair:
    """Read-only path routing for the frozen score(root, scene) function."""

    def __init__(self, original, matched, scene=None):
        self.original, self.matched, self.scene = original, matched, scene

    def __truediv__(self, key):
        if self.scene is None:
            if key == "protocol.json":
                return self.matched / key
            if key in a.OTHER:
                return Pair(self.original, self.matched, key)
        elif key in MODES:
            return (self.original if key == "a0" else self.matched) / self.scene / key
        raise KeyError(key)


def check(value, context):
    if not value:
        raise ValueError(context)


def verify_protocol(original, matched):
    check(
        a.sha256(original / "protocol.json") == a.sha256(matched / "protocol.json"),
        "protocol mismatch",
    )
    saved = a.read_json(matched / "protocol.json")
    local = a.plan()
    for scene, job in local["jobs"].items():
        for key in ("config", "data"):
            # Remote absolute paths differ. Config and dataset hashes must still agree.
            job[key] = saved["jobs"][scene][key]
    for name, digest in saved["sources"].items():
        if local["sources"][name] != digest:
            raw = Path(__file__).with_name(name).read_bytes()
            check(hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == digest, name)
            print("Verified after CRLF normalization:", name)
            local["sources"][name] = digest
    check(local == saved, "local sources, inputs or protocol differ")


def verify_files(folder, arm):
    rec = a.read_json(folder / "completed.json")
    trained = a.read_json(folder / "trained.json")
    for key in ("identity", "updates", "seconds", "checkpoint", "peak_bytes"):
        check(trained[key] == rec[key], f"{folder}: {key}")
    order = a.read_json(folder / "camera_order.json")
    digest = hashlib.sha256(struct.pack("<30000q", *order)).hexdigest()
    check(digest == rec["identity"]["order"], f"{folder}: order")
    check(set(rec["rows"]) == set(MODES[arm]), f"{folder}: modes")
    growth = a.read_json(folder / "growth.json")
    stop = a.g.FORK if arm == "uniform" else 20001
    check([r["step"] for r in growth] == list(range(600, stop, 100)), f"{folder}: growth")
    check(growth[-1]["after"] == rec["rows"]["native"]["gaussians"], f"{folder}: count")
    if arm == "uniform":
        a.configure(len(a.split_for(rec["identity"]["scene"])["train"]))
        policy = a.g.Policy("uniform")
        for step in range(a.g.FORK, a.g.END):
            policy.choose(step, order[step])
        check(policy.rows == a.read_json(folder / "decisions.json"), f"{folder}: sampling")
    views = {}
    for mode, row in rec["rows"].items():
        stats = folder / mode / "stats"
        step = row["updates"]
        check(step == rec["updates"] and a.read_json(stats / f"metrics_{step}.json") == row, stats)
        rows = a.stage.csv_rows(stats / f"views_{step}.csv")
        check(
            [r["name"] for r in rows] == a.split_for(rec["identity"]["scene"])["development"], stats
        )
        views[mode] = rows
    return views


def audit(original, matched, output):
    verify_protocol(original, matched)
    pair = Pair(original, matched)
    summary, quality, comparisons, paired = {}, [], [], []
    for scene in a.OTHER:
        device = audit_pair(original, scene)
        result = summary[scene] = a.score(pair, scene)
        tables = {}
        for arm, modes in MODES.items():
            folder = pair / scene / arm
            tables[arm] = verify_files(folder, arm)
            if arm == "uniform":
                verify_files(original / scene / arm, arm)
                check(device == a.read_json(folder / "completed.json")["identity"]["device"], scene)
            for mode in modes:
                row = result["metrics"][arm][mode]
                screen = result["results"].get(LABELS.get((arm, mode)), {})
                quality.append(
                    dict(
                        scene=scene,
                        arm=arm,
                        mode=mode,
                        band=result["band"],
                        **row,
                        speedup=screen.get("speedup", ""),
                        passed=screen.get("passed", ""),
                    )
                )
        base = result["metrics"]["a0"]["native"]
        for mode, row in result["metrics"]["uniform"].items():
            screen = a.peak.h.screen(
                row, base, result["metrics"]["a0"]["clip"], base["training_seconds"]
            )
            deltas = []
            for ref, cand in zip(tables["a0"]["native"], tables["uniform"][mode], strict=True):
                delta = {k: float(cand[k]) - float(ref[k]) for k in QUALITY}
                paired.append(dict(scene=scene, mode=mode, view=ref["name"], **delta))
                deltas.append(delta)
            comparisons.append(
                dict(
                    scene=scene,
                    mode=mode,
                    views=len(deltas),
                    speedup=screen["speedup"],
                    spare_seconds_at_2x=base["training_seconds"] / 2 - row["training_seconds"],
                    population_ratio=row["gaussians"] / base["gaussians"],
                    **{
                        f"vs_{ref}_{k}": screen[key][k]
                        for ref, key in (("native", "vs_a0"), ("clip", "vs_clipped_a0"))
                        for k in QUALITY
                    },
                    **{f"median_{k}": median(d[k] for d in deltas) for k in QUALITY},
                    lpips_worse=sum(d["lpips_vgg"] > 0 for d in deltas),
                    passed=screen["native_screen_pass"] if mode != "native" else "diagnostic",
                )
            )
    check(summary == a.read_json(matched / "summary.json"), "summary differs")
    with (matched / "quality.csv").open(newline="", encoding="utf-8") as f:
        check(
            list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in quality],
            "quality.csv differs",
        )
    aggregate = []
    total = sum(x["metrics"]["a0"]["native"]["training_seconds"] for x in summary.values())
    for arm, modes in MODES.items():
        for mode in modes:
            rows = [x["metrics"][arm][mode] for x in summary.values()]
            seconds = sum(r["training_seconds"] for r in rows)
            screens = (
                [x["results"][LABELS[arm, mode]] for x in summary.values()]
                if (arm, mode) in LABELS
                else []
            )
            aggregate.append(
                dict(
                    arm=arm,
                    mode=mode,
                    **{
                        k: mean(r[k] for r in rows)
                        for k in (*QUALITY, "gaussians", "training_seconds")
                    },
                    total_seconds=seconds,
                    speedup=total / seconds,
                    at_least_2x=sum(x["speedup"] >= 2 for x in screens) if screens else "",
                    passed=sum(x["passed"] for x in screens) if screens else "",
                )
            )
    output.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("aggregate", aggregate),
        ("comparisons", comparisons),
        ("paired_views", paired),
    ):
        a.write_csv(output / f"{name}.csv", rows)
    print("Verified downloaded summary and quality table", output)
    for row in aggregate:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("matched", type=Path)
    parser.add_argument("--output", type=Path, default=a.ROOT.with_name("a07_generalization_audit"))
    args = parser.parse_args()
    audit(args.original, args.matched, args.output)
