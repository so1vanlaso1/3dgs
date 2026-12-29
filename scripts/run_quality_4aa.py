"""4AA. Budgeted full-view continuation and dual-range feature supervision."""

import argparse
import importlib.util
import math
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import quality_4aa_engine as engine
import run_quality_4z as z
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4z import SCENES, a, j, k, m, o, v, x, y

OUT = REPO / "results/a07_4aa"
SCRIPT = Path(__file__).resolve()
PINS = {
    "registration.json": "17ba14170c0b9db60517a29b81276a29f883459cc4293aee77236638e8b0c77b",
    "comparisons.csv": "46ba39696f6101ac47d80e695cbe7d44a53fe63399296ab5d9c4b1195c221ddf",
}


def verify(run):
    for name, digest in PINS.items():
        if sha256(z.OUT / name) != digest:
            raise ValueError(f"Changed 4Z evidence {name}")
    plan, _ = z.verify(run)
    reg = {
        "stage": "4AA",
        "seed": 42,
        "scenes": list(SCENES),
        "primary": engine.PRIMARY,
        "profiles": engine.design(plan["config"]),
        "routes": {name: list(pair) for name, pair in engine.ROUTES.items()},
        "pins": PINS,
        "forks": z.FORKS,
        "runner": sha256(SCRIPT),
        "engine": sha256(Path(engine.__file__)),
        "gate": "Strict A0 quality on both paths and >=2x per scene, development only",
    }
    path = OUT / "registration.json"
    if run and not path.exists():
        write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("Changed 4AA registration")
    return plan, reg


def validate(root, shared, config, reg, budget):
    rec = m.receipt(root)
    common = root.name == "common"
    end = engine.PIVOT if common else config["end"]
    start = engine.START if common else engine.PIVOT
    expected = dict(config, end=end)
    calls = engine.t.calls(expected) if common else engine.calls(config)
    path = root / ("fork.pt" if common else "final.pt")
    if (
        rec["arm"] != root.name
        or rec["start"] != start
        or rec["updates"] != end
        or rec["config"] != config
        or rec["identity"] != shared["identity"]
        or rec["parent"] != shared["checkpoint"]
        or rec["ema_parent"] != shared["ema"]
        or rec["registration"] != sha256(OUT / "registration.json")
        or rec["prefix_seconds"] != shared["seconds"]
        or rec["gaussians"] != shared["gaussians"]
        or rec["clocks"] != engine.t.q.p.expected(expected)
        or rec["feature_calls"] != calls
        or not 0 <= rec["conflict_fraction"] <= 1
        or not all(0 <= rec[key] < math.inf for key in ("prep", "finish"))
        or rec["seconds"] != rec["blocks"][-1]["cumulative"] + rec["finish"]
        or rec["checkpoint"] != sha256(path)
    ):
        raise ValueError(f"Invalid training receipt at {root}")
    y.prior.prior.check_blocks(rec, start, shared["seconds"] + rec["prep"])
    if common:
        prior = read_json(y.OUT / root.parent.name / "gain9/trained.json")["allocation"]
        if (
            rec["ema"] != sha256(root / "ema.pt")
            or rec["schedule"]
            != engine.schedule(rec["blocks"], budget, reg["profiles"])
            or any(
                rec["allocation"][key] != prior[key]
                for key in ("moved", "parent_sha256", "donor_sha256")
            )
        ):
            raise ValueError("Changed 15K branch, split or routing")
    return rec


def worker(scene, arm):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan, reg = verify(False)
    budget = y.baseline(scene)["seconds"] / 2
    parent, shared = z.fork(scene, plan)
    cfg = plan["config"]
    if arm != "common":
        parent = OUT / scene / "common"
        shared = validate(parent, shared, cfg, reg, budget)
        cfg = shared["schedule"]["active"][arm]
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong GPU")
    root = OUT / scene / arm
    root.mkdir(parents=True, exist_ok=True)
    rec = None
    if (root / "trained.sha256").exists():
        rec = validate(root, shared, cfg, reg, budget)
        if arm == "common":
            return
    if (root / "policy/trained.sha256").exists():
        if not rec:
            raise ValueError("Missing suffix receipt")
        z.policy(root, rec)
        if not y.missing(root, rec):
            return
    elif any(root.glob("scores/*/complete.sha256")):
        raise ValueError("Missing policy receipt")
    with TemporaryDirectory(dir=root) as tmp:
        with (OUT / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = a.runner(Path(tmp), job, scene, "uniform")
            band = a.g.probe.fitting_band(r)
            identity = {
                "scene": scene,
                "device": device,
                "torch": str(torch.__version__),
                "band": band,
                "initial": a.s.fingerprint(r.splats),
                "order": r.camera_sha,
                "protocol": j.PROTOCOL,
            }
            if identity != shared["identity"] or read_json(
                Path(tmp) / "development_split.json"
            ) != a.split_for(scene):
                raise ValueError("Unpaired initialization")
            a.s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        try:
            if rec is None:
                r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                cache, _ = o.cache_views(r)
                engine.train(
                    r,
                    parent,
                    root,
                    shared,
                    arm,
                    cfg,
                    sha256(OUT / "registration.json"),
                    cache,
                    budget,
                    reg["profiles"],
                )
                del cache
                rec = validate(root, shared, cfg, reg, budget)
                if arm == "common":
                    print(rec["schedule"], flush=True)
                    return
            for opt in r.optimizers.values():
                opt.state.clear()
            r.strategy_state.clear()
            v.load(r, root, rec)
            folder = root / "policy"
            if not (folder / "trained.sha256").exists():
                folder.mkdir(exist_ok=True)
                m.seal(
                    folder,
                    dict(
                        **x.calibration(r, band),
                        registration=rec["registration"],
                        checkpoint=rec["checkpoint"],
                    ),
                )
            print(z.policy(root, rec)["decision"], flush=True)
            metrics = j.scorer()
            for n in y.missing(root, rec):
                v.u.evaluate(r, root / "scores" / n, y.spec(root, rec, n), metrics)
        finally:
            r.writer.close()


def summary(rows):
    expected = [
        (s, arm, policy)
        for s in SCENES
        for arm in engine.ROUTES
        for policy in ("adaptive", *x.OPTIONS)
    ]
    if [(r["scene"], r["arm"], r["policy"]) for r in rows] != expected:
        raise ValueError("Incomplete or reordered 4AA comparisons")
    result = z.summary(rows, engine.ROUTES)
    result.update(
        stage="4AA",
        primary=engine.PRIMARY,
        primary_passed=engine.PRIMARY in result["strict_all_five"],
        distinct_continuations=len({(r["scene"], r["profile"]) for r in rows}),
    )
    return result


def measurements(root, rec, refs, base, files):
    info = z.policy(root, rec)
    if y.missing(root, rec):
        raise ValueError(f"Incomplete {root}")
    for folder in (root, root / "policy"):
        files.extend([folder / "trained.json", folder / "trained.sha256"])
    options = {}
    for name in x.OPTIONS:
        folder = root / "scores" / name
        options[name] = v.read_scores(folder, refs["clip"])[2]
        files.extend([*k.evidence_files(folder), folder / "complete.sha256"])
    return {
        row["policy"]: row
        for row in y.compare_scene(
            root.parent.name, info, rec["seconds"], base, options, refs
        )
    }


def report(plan, reg):
    files = [
        OUT / "registration.json",
        *[z.OUT / n for n in PINS],
        *[y.OUT / n for n in z.PINS],
        j.OUT / "views.csv",
        y.OUT / "bonsai/a0/replay.json",
    ]
    old = {
        (r["scene"], r["policy"]): r
        for r in a.stage.csv_rows(z.OUT / "comparisons.csv")
        if r["arm"] == "E_budget"
    }
    jrows = a.stage.csv_rows(j.OUT / "views.csv")
    rows = []
    for s in SCENES:
        parent, shared = z.fork(s, plan)
        files.append(y.OUT / s / "gain9/trained.json")
        files.extend([parent / "shared/trained.json", parent / "shared/trained.sha256"])
        if s == "bonsai":
            refs = read_json(y.OUT / "bonsai/a0/replay.json")
            if (y.OUT / "bonsai/a0/complete.sha256").read_text() != k.seal(
                y.OUT / "bonsai/a0"
            ):
                raise ValueError("Changed Bonsai evidence")
        else:
            refs = {
                name: [
                    r
                    for r in jrows
                    if r["scene"] == s and r["arm"] == "a0" and r["plane"] == name
                ]
                for name in j.MODES
            }
        base = y.baseline(s)["seconds"]
        if float(old[s, "adaptive"]["a0_seconds"]) != base:
            raise ValueError("Changed baseline")
        folder = OUT / s / "common"
        common = validate(folder, shared, plan["config"], reg, base / 2)
        files.extend([folder / "trained.json", folder / "trained.sha256"])
        schedule = common["schedule"]
        records, scores = {}, {}
        for name, cfg in schedule["active"].items():
            root = OUT / s / name
            rec = validate(root, common, cfg, reg, base / 2)
            records[name] = rec
            scores[name] = measurements(root, rec, refs, base, files)
        for arm, profile in schedule["routes"].items():
            rec = records[profile]
            for policy in ("adaptive", *x.OPTIONS):
                row = scores[profile][policy]
                result = dict(
                    row,
                    arm=arm,
                    profile=profile,
                    tight=schedule["tight"],
                    nominal=schedule["nominal"],
                    updates=rec["updates"],
                    feature_calls=common["feature_calls"] + rec["feature_calls"],
                    gaussians=rec["gaussians"],
                    peak_bytes=rec["peak_bytes"],
                    seconds_left=base / 2 - row["seconds"],
                )
                for key in (*x.METRICS, "seconds"):
                    result["vs_4z_budget_" + key] = row[key] - float(
                        old[s, policy][key]
                    )
                    result["vs_time_" + key] = row[key] - scores["time"][policy][key]
                rows.append(result)
    answer = summary(rows)
    write_json(OUT / "summary.json", answer)
    write_csv(OUT / "comparisons.csv", rows)
    files.extend([OUT / "summary.json", OUT / "comparisons.csv"])
    tmp = OUT / "review_4aa.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            name = (
                path.relative_to(OUT)
                if path.is_relative_to(OUT)
                else Path("controls") / path.relative_to(REPO / "results")
            )
            if name.as_posix() in archive.NameToInfo or path.suffix not in (
                ".json",
                ".csv",
                ".sha256",
            ):
                raise ValueError(name)
            archive.write(path, name.as_posix())
    tmp.replace(OUT / "review_4aa.zip")

    print(
        "Primary passed",
        answer["primary_passed"],
        "Strict winners",
        answer["strict_all_five"],
        OUT / "review_4aa.zip",
    )


def launch(pair):
    scenes, env = pair

    def run(scene, name):
        print(
            "Starting",
            scene,
            name,
            env["CUDA_VISIBLE_DEVICES"],
            env["OMP_NUM_THREADS"],
            "threads",
            flush=True,
        )
        run_logged(
            [
                sys.executable,
                "-u",
                str(SCRIPT),
                "--run",
                "--worker",
                scene,
                "--arm",
                name,
            ],
            env,
            OUT / f"{scene}_{name}.log",
        )

    for s in scenes:
        run(s, "common")
        schedule = m.receipt(OUT / s / "common")["schedule"]
        for name in schedule["active"]:
            run(s, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", choices=SCENES, help=argparse.SUPPRESS)
    profiles = {name for pair in engine.ROUTES.values() for name in pair}
    parser.add_argument(
        "--arm", choices=sorted(profiles | {"common"}), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    v.u.OUT = OUT
    if args.worker or args.arm:
        if not (args.run and args.worker and args.arm):
            parser.error("Invalid worker")
        with lock(OUT / (args.worker + ".lock")):
            worker(args.worker, args.arm)
        return
    with lock(OUT / ".lock"):
        plan, reg = verify(args.run)
        if args.run:
            cpus = j.quality.cpus()
            args.use_current_python = True
            _, env = j.configure_python(
                args, OUT, sha256(SCRIPT), "a07-4aa", [None], cpus
            )
            env["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache/a07_4t_extensions")
            env["NUM_CHANNELS"] = "3,4"
            os.environ.update(
                {key: v for key, v in env.items() if os.environ.get(key) != v}
            )
            import pycolmap
            import torch

            runtime = {
                "torch": str(torch.__version__),
                "pycolmap": pycolmap.__version__,
                "cpus": cpus,
                "fused_ssim": importlib.util.find_spec("fused_ssim") is not None,
            }
            if runtime != plan["runtime"]:
                raise ValueError(
                    f"Expected original Calypso runtime {plan['runtime']}, got {runtime}"
                )
            devices = {
                str(torch.cuda.get_device_properties(i).uuid)
                for i in range(torch.cuda.device_count())
            }
            j.prepare_scorer()
            pairs = list(
                j.assign({s: plan["jobs"][s] for s in SCENES}, devices, env, cpus)
            )
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(launch, pairs))

        report(plan, reg)


if __name__ == "__main__":
    main()
