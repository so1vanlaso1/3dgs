"""Build the small writing supplement from the returned ZIP. Python standard library only."""

import csv
import io
import json
import math
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
FIG = ROOT / "figures"
METRICS = ("psnr", "ssim", "lpips_vgg", "lpips_alex")
METHODS = ("DRGS", "FastGS", "Graphdeco")
INDOOR = {"room", "bonsai", "kitchen", "counter"}


def check(ok, context):
    if not ok:
        raise ValueError(context)


def write(name, records):
    with (DATA / (name + ".csv")).open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def build(z):
    def read(n):
        return json.loads(z.read(n))

    def rows(name):
        return list(
            csv.DictReader(io.StringIO(z.read("benchmark_" + name + ".csv").decode()))
        )

    check(
        sha256(z.read("registration.json")).hexdigest()
        == z.read("registration.sha256").decode().strip(),
        "registration",
    )
    check(
        sha256(z.read("source.zip")).hexdigest() == read("registration.json")["source"],
        "source",
    )
    runs = rows("runs")
    check(
        len(runs) == 33
        and all(r["status"] == "complete" and r["seed"] == "42" for r in runs)
        and {r["task"] for r in runs} == set(read("run_scope.json")["selected"]),
        "scope",
    )
    views, scenes, pairs, meshes = map(
        rows, ("per_view", "per_scene", "paired", "mesh")
    )
    check(
        (len(views), len(scenes), len(pairs), len(meshes)) == (738, 27, 18, 12),
        "row counts",
    )
    names = sorted({r["scene"] for r in scenes})
    check(len(names) == 9, "scene count")
    coverage, observations, clock, splits, mesh_sources = [], [], [], {}, []
    for s in names:
        split = splits[s] = read(f"inputs/{s}/official.json")
        check(not set(split["train"]).intersection(split["test"]), s)
        group = [r for r in scenes if r["scene"] == s]
        check(
            {r["method"] for r in group} == set(METHODS)
            and len({(r["targets"], r["device"], r["dataset"]) for r in group}) == 1,
            s,
        )
        ids = []
        for r in group:
            task = r["task"]
            v = [x for x in views if x["task"] == task]
            check([x["view"] for x in v] == split["test"], task)
            ids.append([(x["view"], x["target"], x["width"], x["height"]) for x in v])
            score = read(f"runs/{task}/score/scores.json")
            selected = next(a for a in score if a["condition"] == r["condition"])
            fit = read(f"runs/{task}/fit/fit.json")
            check(
                selected["checkpoint"]
                == r["checkpoint"]
                == fit["states"][0]["checkpoint"]
                == read(f"runs/{task}/fit/complete.json")["files"][r["file"]][1],
                task,
            )
            check(
                [x["pair_sha256"] for x in v]
                == [x["pair_sha256"] for x in selected["views"]],
                task,
            )
            for k in METRICS:
                check(
                    math.isclose(
                        mean(float(x[k]) for x in v), float(r[k]), abs_tol=1e-10
                    ),
                    task + k,
                )
                check(
                    all(float(x[k]) == y[k] for x, y in zip(v, selected["views"])),
                    task + k,
                )
            if r["method"] != "DRGS":
                continue
            check(read(f"runs/{task}/fit/active_split.json") == split, s)
            nominal = next(a for a in score if a["condition"] == "nominal")
            check(
                nominal["checkpoint"] == r["checkpoint"]
                and [x["target"] for x in nominal["views"]] == [x["target"] for x in v],
                s,
            )
            check(
                len(fit["blocks"]) == 21
                and all(
                    b["gaussians"] == int(r["gaussians"]) for b in fit["blocks"][11:]
                ),
                s,
            )
            check(fit["feature_calls"] == 3500 and fit["clocks"]["shN"] == 16500, s)
            observations.append(
                dict(
                    scene=s,
                    gaussians=r["gaussians"],
                    redistributed=fit["allocation"]["moved"],
                    feature_calls=fit["feature_calls"],
                    conflict=fit["conflict"],
                    nominal=nominal["near"],
                    deployed=selected["near"],
                    **fit["policy"]["decision"],
                    **{
                        "delta_" + k: float(r[k]) - mean(x[k] for x in nominal["views"])
                        for k in METRICS
                    },
                )
            )
            clock.extend(dict(scene=s, **b) for b in fit["blocks"])
        check(ids[0] == ids[1] == ids[2], s)
        p = [r for r in pairs if r["scene"] == s]
        eligible = all(r["isolated"] == "True" for r in group)
        check(
            len(p) == 2
            and all((r["timing_eligible"] == "True") == eligible for r in p),
            s,
        )
        coverage.append(
            {
                "scene": s,
                "group": "indoor" if s in INDOOR else "outdoor",
                "fit": len(split["train"]),
                "test": len(split["test"]),
                "timing": eligible,
                "gpu": group[0]["device"][:8],
            }
        )
    timed = {x["scene"] for x in coverage if x["timing"]}
    print(
        "Fitting views",
        sum(x["fit"] for x in coverage),
        "test",
        sum(x["test"] for x in coverage),
        "timing",
        sorted(timed),
    )
    times = []
    for m in METHODS:
        g = [r for r in scenes if r["method"] == m]
        avg = next(r for r in rows("aggregate") if r["method"] == m)
        check(
            all(
                math.isclose(mean(float(x[k]) for x in g), float(avg[k]), abs_tol=1e-10)
                for k in METRICS
            ),
            m,
        )
        group = [r for r in g if r["scene"] in timed]
        times.append(
            dict(
                method=m,
                n=len(group),
                **{
                    k: mean(float(x[k]) for x in group)
                    for k in ("training_s", "deployment_s", "seconds", "wall_s", "fps")
                },
            )
        )
    for r in times:
        r["relative_to_DRGS"] = r["seconds"] / times[0]["seconds"]
        print(r)
    for r in meshes:
        s = r["scene"]
        base = "runs/" + r["task"] + "/mesh/" + r["folder"] + "/"
        f = read("runs/" + r["parent_task"] + "/fit/fit.json")
        official = next(
            x for x in scenes if x["scene"] == s and x["method"] == r["method"]
        )
        check(f["states"][0]["checkpoint"] == r["checkpoint"], base)
        cam = read(base + "cameras.json")["names"]
        check(len(set(cam)) == 64 and set(cam) <= set(splits[s]["train"]), base)
        a, b = read(base + "create.json"), read(base + "reopen.json")
        check(
            a["passed"]
            and b["passed"]
            and b["outside"] == 0
            and b["modified"] > 0
            and a["indices"] == b["indices"]
            and a["topology_sha256"] == b["topology_sha256"]
            and base + "edited.blend" in z.namelist(),
            base,
        )
        mesh_sources.append(
            {
                "scene": s,
                "method": r["method"],
                "condition": r["condition"],
                "parent": r["parent_task"],
                "region": read(base + "edit.json")["region"],
                "mesh_checkpoint": r["checkpoint"],
                "image_checkpoint": official["checkpoint"],
                "same_checkpoint": official["checkpoint"] == r["checkpoint"],
                "mesh_gaussians": f["states"][0]["count"],
                "image_gaussians": official["gaussians"],
                "path": base,
            }
        )
    for s in {r["scene"] for r in meshes}:
        g = [r for r in meshes if r["scene"] == s]
        check(
            len(g) == 4
            and len({(r["cameras"], r["voxel"], r["grid"], r["truncation"]) for r in g})
            == 1,
            s,
        )
    DATA.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    for name, records in [
        ("official_split", coverage),
        ("timing_five", times),
        ("drgs_diagnostics", observations),
        ("drgs_blocks", clock),
        ("mesh_sources", mesh_sources),
    ]:
        write(name, records)
    for name in (
        "aggregate",
        "per_scene",
        "per_view",
        "paired",
        "statistics",
        "runs",
        "mesh",
        "view_differences",
        "timing",
        "resources",
    ):
        write("benchmark_" + name, rows(name))
    for n in ("run_scope.json", "benchmark_summary.json", "FINAL_BENCHMARK_REPORT.md"):
        (DATA / n).write_bytes(z.read(n))
    for n in z.namelist():
        if n.startswith("figures/") and n.endswith(".png"):
            (FIG / Path(n).name).write_bytes(z.read(n))
    print("Verified 27 endpoints, 738 primary scores and 12 edit conditions.")


if __name__ == "__main__":
    with ZipFile(
        sys.argv[1]
        if len(sys.argv) > 1
        else ROOT.parent.parent / "drgs_final_review.zip"
    ) as archive:
        build(archive)
