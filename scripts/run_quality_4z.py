"""4Z. Paired fitting-only suffix experiments on five seed-42 development scenes."""

import argparse
import hashlib
import importlib.util
import math
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import quality_4z_engine as engine
import run_quality_4y as y
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4y import a, j, k, m, o, v, x

OUT = REPO / "results/a07_4z"
SCRIPT = Path(__file__).resolve()
FORKS = {
    "counter": "954edfa3e7b704102eada8a8893793c5da6849ab1c42c669d4b2624e25ea1710",
    "flowers": "6e3d859fdf81ef4a7314b01beae65651cd6d8da3badc7a6b1bf4ddadae379f99",
    "bonsai": "f8211f119fd06752ab14bf9351b893e9d50a87300369b1a41a0978c154c0c3ce",
    **y.FORKS,
}
SCENES = tuple(FORKS)
PINS = {
    "registration.json": "02c2aeb496e5c065e71567092fd2ff90e05138f6d328b979713392859ef77160",
    "views.csv": "f2d37cb71f55cf71254b3bb602e7ede264085130121b088a8df8717d8aff6841",
    "comparisons.csv": "1d8383c24a098cef9c0431f9d1700002f6112430f9273b5dad938dad4766e5b8",
    "bonsai/a0/completed.json": "bb45dacb2a2a658acd566c8738669ce0c691ff31c3942eb1f4c0513a26285a67",
}


def fork(scene, plan):
    a.stage.A06_ARCHIVE = y.inputs(scene)
    root = y.parent(scene, plan)
    if sha256(root / "shared/trained.json") != FORKS[scene]:
        raise ValueError(f"Changed {scene} fork")
    return root, y.shared_for(scene, plan)


def verify(run):
    digest = hashlib.sha256(
        b"".join((y.OUT / s / "gain9/trained.json").read_bytes() for s in sorted(SCENES))
    )
    if digest.hexdigest() != "de6b54e80097df01f02908fc822ab91f2d85621fdfe4ae507bf7d4bca2a2b4a6":
        raise ValueError("Changed 4Y gain9 controls")
    for name, h in PINS.items():
        if sha256(y.OUT / name) != h:
            raise ValueError(f"Changed 4Y evidence {name}")
    plan = y.verify(run)
    reg = {
        "stage": "4Z",
        "seed": 42,
        "scenes": list(SCENES),
        "primary": engine.PRIMARY,
        "arms": engine.design(plan["config"]),
        "pins": PINS,
        "forks": FORKS,
        "runner": sha256(SCRIPT),
        "engine": sha256(Path(engine.__file__)),
        "gate": "Strict A0 quality on both paths and >=2x per scene, development only",
    }
    path = OUT / "registration.json"
    if run:
        for s in SCENES:
            fork(s, plan)
        if not path.exists():
            write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("Changed 4Z registration")
    return plan, reg


def validate(root, shared, arm, cfg, budget):
    rec = m.receipt(root)
    prior = read_json(y.OUT / root.parent.name / "gain9/trained.json")["allocation"]
    b = rec["blocks"]
    resolved = cfg.copy()
    if cfg["budget"]:
        resolved["end"] = engine.horizon(budget, b[2]["cumulative"], b[2]["seconds"])
    blocks = [dict(row) for row in b]
    blocks[3]["seconds"] += rec["decision_seconds"]
    y.prior.prior.check_blocks(
        dict(rec, blocks=blocks), engine.START, shared["seconds"] + rec["prep"]
    )
    if (
        rec["arm"] != arm
        or rec["config"] != resolved
        or rec["identity"] != shared["identity"]
        or rec["parent"] != shared["checkpoint"]
        or rec["ema_parent"] != shared["ema"]
        or rec["registration"] != sha256(OUT / "registration.json")
        or rec["prefix_seconds"] != shared["seconds"]
        or rec["updates"] != resolved["end"]
        or rec["gaussians"] != shared["gaussians"]
        or any(
            rec["allocation"][key] != prior[key]
            for key in ("moved", "parent_sha256", "donor_sha256")
        )
        or rec["clocks"] != engine.expected(resolved)
        or rec["feature_calls"] != engine.t.calls(resolved)
        or not all(0 <= rec[k] < math.inf for k in ("decision_seconds", "prep", "finish"))
        or rec["seconds"] != b[-1]["cumulative"] + rec["finish"]
        or rec["checkpoint"] != sha256(root / "final.pt")
    ):
        raise ValueError(f"Changed suffix {root}")
    return rec


def policy(root, rec):
    info = m.receipt(root / "policy")
    decision = x.decide(info["scores"])
    if (
        info["guard"] != v.v.groups(len(a.split_for(root.parent.name)["train"]))[1]
        or len(info["scores"]["band"]) != len(info["guard"])
        or info["decision"]["source"] != decision["source"]
        or any(
            not math.isclose(info["decision"][k], decision[k], abs_tol=1e-12, rel_tol=0)
            for k in ("mse_db", "structure_db")
        )
        or info["checkpoint"] != rec["checkpoint"]
        or info["registration"] != rec["registration"]
        or not 0 < info["seconds"] < math.inf
    ):
        raise ValueError("Invalid fitting measurements")
    return info


def worker(scene, arm):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan, reg = verify(False)
    parent, shared = fork(scene, plan)
    cfg = reg["arms"][arm]
    budget = y.baseline(scene)["seconds"] / 2
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong GPU")
    root = OUT / scene / arm
    root.mkdir(parents=True, exist_ok=True)
    rec = None
    if (root / "trained.sha256").exists():
        rec = validate(root, shared, arm, cfg, budget)
    if (root / "policy/trained.sha256").exists():
        if not rec:
            raise ValueError("Missing suffix receipt")
        policy(root, rec)
        if not y.missing(root, rec):
            return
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
                )
                del cache
                rec = validate(root, shared, arm, cfg, budget)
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
            print(policy(root, rec)["decision"], flush=True)
            metrics = j.scorer()
            for n in y.missing(root, rec):
                v.u.evaluate(r, root / "scores" / n, y.spec(root, rec, n), metrics)
        finally:
            r.writer.close()


def summary(rows, arms):
    scores = {}
    for arm in arms:
        group = [r for r in rows if r["arm"] == arm and r["policy"] == "adaptive"]
        if [r["scene"] for r in group] != list(SCENES):
            raise ValueError("Missing or duplicate scene")
        scores[arm] = dict(
            passes=sum(r["passed"] for r in group),
            quality_misses=[r["scene"] for r in group if not r["quality_pass"]],
            speed_misses=[r["scene"] for r in group if r["speedup"] < 2],
            min_speedup=min(r["speedup"] for r in group),
            speedup=mean(r["a0_seconds"] for r in group) / mean(r["seconds"] for r in group),
            **{key: mean(r[key] for r in group) for key in x.METRICS},
        )
    winners = [arm for arm, g in scores.items() if g["passes"] == len(SCENES)]
    return {
        "stage": "4Z",
        "development_only": True,
        "primary": engine.PRIMARY,
        "primary_passed": engine.PRIMARY in winners,
        "strict_all_five": winners,
        "arms": scores,
    }


def report(plan, reg):
    files = [
        OUT / "registration.json",
        *[y.OUT / n for n in PINS],
        j.OUT / "views.csv",
        y.OUT / "bonsai/a0/replay.json",
    ]
    old = a.stage.csv_rows(y.OUT / "comparisons.csv")
    jrows = a.stage.csv_rows(j.OUT / "views.csv")
    rows = []
    for s in SCENES:
        parent, shared = fork(s, plan)
        files.append(y.OUT / s / "gain9/trained.json")
        files.extend([parent / "shared/trained.json", parent / "shared/trained.sha256"])
        if s == "bonsai":
            refs = read_json(y.OUT / "bonsai/a0/replay.json")
            if (y.OUT / "bonsai/a0/complete.sha256").read_text() != k.seal(y.OUT / "bonsai/a0"):
                raise ValueError("Changed Bonsai evidence")
        else:
            refs = {
                n: [z for z in jrows if z["scene"] == s and z["arm"] == "a0" and z["plane"] == n]
                for n in j.MODES
            }
        base = y.baseline(s)["seconds"]
        controls = {z["policy"]: z for z in old if z["scene"] == s}
        if float(controls["adaptive"]["a0_seconds"]) != base:
            raise ValueError("Changed baseline")
        for arm, cfg in reg["arms"].items():
            root = OUT / s / arm
            rec = validate(root, shared, arm, cfg, base / 2)
            info = policy(root, rec)
            if y.missing(root, rec):
                raise ValueError(f"Incomplete {root}")
            for d in (root, root / "policy"):
                files.extend([d / "trained.json", d / "trained.sha256"])
            options = {}
            for n in x.OPTIONS:
                d = root / "scores" / n
                options[n] = v.read_scores(d, refs["clip"])[2]
                files.extend([*k.evidence_files(d), d / "complete.sha256"])
            for row in y.compare_scene(s, info, rec["seconds"], base, options, refs):
                if row["policy"] in ("adaptive", *x.OPTIONS):
                    rows.append(
                        dict(
                            row,
                            arm=arm,
                            control=cfg["control"],
                            updates=rec["updates"],
                            gaussians=rec["gaussians"],
                            peak_bytes=rec["peak_bytes"],
                            seconds_left=base / 2 - row["seconds"],
                            **{
                                "vs_4y_" + key: row[key] - float(controls[row["policy"]][key])
                                for key in (*x.METRICS, "seconds")
                            },
                        )
                    )
    index = {(r["scene"], r["arm"], r["policy"]): r for r in rows}
    for r in rows:
        for key in (*x.METRICS, "seconds"):
            r["vs_control_" + key] = (
                r["vs_4y_" + key]
                if r["control"] == "4Y"
                else r[key] - index[r["scene"], r["control"], r["policy"]][key]
            )
    answer = summary(rows, reg["arms"])
    write_json(OUT / "summary.json", answer)
    write_csv(OUT / "comparisons.csv", rows)
    files.extend([OUT / "summary.json", OUT / "comparisons.csv"])
    tmp = OUT / "review_4z.tmp"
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
    tmp.replace(OUT / "review_4z.zip")

    print(
        "Primary passed",
        answer["primary_passed"],
        "Strict winners",
        answer["strict_all_five"],
        OUT / "review_4z.zip",
    )


def launch(pair):
    scenes, env = pair
    arms = read_json(OUT / "registration.json")["arms"]
    for arm in arms:
        for s in scenes:
            print(
                "Starting",
                s,
                arm,
                env["CUDA_VISIBLE_DEVICES"],
                env["OMP_NUM_THREADS"],
                "threads",
                flush=True,
            )
            run_logged(
                [sys.executable, "-u", str(SCRIPT), "--run", "--worker", s, "--arm", arm],
                env,
                OUT / f"{s}_{arm}.log",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", choices=SCENES, help=argparse.SUPPRESS)
    parser.add_argument("--arm", help=argparse.SUPPRESS)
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
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4z", [None], cpus)
            env["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache/a07_4t_extensions")
            env["NUM_CHANNELS"] = "3,4"
            os.environ.update({key: v for key, v in env.items() if os.environ.get(key) != v})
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
            pairs = list(j.assign({s: plan["jobs"][s] for s in SCENES}, devices, env, cpus))
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(launch, pairs))

        report(plan, reg)


if __name__ == "__main__":
    main()
