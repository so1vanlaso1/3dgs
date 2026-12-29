"""4Y. Seed-42 nine-scene development transfer of the frozen 4X rule."""

import argparse
import hashlib
import importlib.util
import math
import os
import struct
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import run_quality_4o as old
import run_quality_4t as t
import run_quality_4v as v
import run_quality_4x as x
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4o import START, bench
from run_quality_4t import (
    a,
    e,
    engine,
    j,
    k,
    m,
    o,
    prior,
)

OUT = REPO / "results/a07_4y"
SCRIPT = Path(__file__).resolve()
SCENES = j.quality.data.ORDER
INDOOR = x.INDOOR
FRESH = tuple(s for s in SCENES if s not in INDOOR)
FORKS = {
    "bicycle": "fee7fb1499b22ec2e35665bbd971cd306b926a7849086f7f7e9a840c83648dc3",
    "garden": "7c237745343a264451a2b5074d44423d7768728bde663304009e6d92724bf01c",
}
POLICIES = ("adaptive", "band", "three_quarters", "mse_only", "structure_only")


def controls():
    return {
        j.OUT / "views.csv": v.u.J_VIEWS,
        j.OUT / "scenes.csv": "47087ba27261324bdc058eae1e7ca3e18141767faf9094e8b49c0b1767a6fa8d",
        v.OUT / "views.csv": "3a664d4e1c664a92b9aa37de335ca7169feba5228ff63fa4491d91364eedd8ef",
        v.OUT / "scenes.csv": "027b0c50dde1d6952fabfec3dac12b370c31389dcbd54f587ea171e9aaf003fd",
        **{p: h for p, h in x.controls().items() if p.is_relative_to(v.OUT)},
        x.OUT
        / "registration.json": "b7454bfecf95ec361dbbe6895ca5d42c0764201bdaa0d58ac49e001559c23740",
    }


def prepare_bonsai(data):
    if not j.quality.data.locate(data, "bonsai")[0].is_dir():
        if data != (REPO / "data").resolve():
            raise FileNotFoundError(f"Missing Bonsai in {data}")
        data = OUT / "download"
        target = data / "bonsai_factor2"
        if not (target / "dataset_manifest.json").exists():
            print("Fetching official Bonsai factor 2 only", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT.with_name("download-room-small.py")),
                    "--scene",
                    "bonsai",
                    "--image-factor",
                    "2",
                    "--output-dir",
                    str(target),
                ],
                check=True,
            )
    return j.quality.data.prepare(OUT, data, "bonsai")


def inputs(s):
    return (OUT if s == "bonsai" else j.ROOT) / "inputs"


def registration(plan, extra, reuse):
    if (
        set(plan["jobs"]) != set(SCENES) - {"bonsai"}
        or plan["sources"] != j.quality.data.sources()
        or sha256(j.ROOT / "protocol.json") != j.PROTOCOL
    ):
        raise ValueError("Unexpected original quality protocol")
    for p, h in controls().items():
        if sha256(p) != h:
            raise ValueError(f"Changed reference {p}")
    if (
        hashlib.sha256(
            b"".join((j.ROOT / s / "a0/completed.json").read_bytes() for s in sorted(plan["jobs"]))
        ).hexdigest()
        != "9e41e4efec913da5d8f50d021b1b00be32f15f37aee1d32189b2664a181f3de4"
    ):
        raise ValueError("Changed seed-42 controls")
    prior_reg = read_json(x.OUT / "registration.json")
    if (
        sha256(x.SCRIPT) != prior_reg["runner"]
        or sha256(x.w.SCRIPT) != prior_reg["parent"]["runner"]
        or x.w.registration(plan) != prior_reg["parent"]
    ):
        raise ValueError("Changed 4X pipeline")
    if not set(reuse) <= set(FORKS):
        raise ValueError("Invalid prefix selection")
    jobs = {**plan["jobs"], "bonsai": {**extra, "device": plan["jobs"]["garden"]["device"]}}
    for s, job in jobs.items():
        if (
            Path(job["config"]).resolve() != e.CONFIG.resolve()
            or Path(job["data"]).resolve() != (inputs(s) / s).resolve()
            or sha256(inputs(s) / "datasets" / f"{s}.json") != job["manifest"]
        ):
            raise ValueError(f"Changed input manifest {s}")
    return {
        "stage": "4Y",
        "seed": 42,
        "jobs": jobs,
        "runtime": plan["runtime"],
        "reuse": reuse,
        "runner": sha256(SCRIPT),
        "parent": sha256(x.OUT / "registration.json"),
        "protocol": j.PROTOCOL,
        "config": read_json(t.OUT / "registration.json")["arms"]["gain9"],
        "policies": list(POLICIES),
        "primary": "adaptive",
        "split": "development only",
        "gate": "9/9 strict A0 wins including >=2x. Contribution also requires no regressions vs band and at least one joint PSNR gain.",
    }


def verify(run, data=None):
    path = OUT / "registration.json"
    if not path.exists() and run:
        extra = prepare_bonsai(data)
        reuse = [
            s
            for s in FORKS
            if all(
                (old.OUT / s / "shared" / n).is_file()
                for n in ("trained.json", "trained.sha256", "fork.pt", "ema.pt")
            )
        ]
    else:
        saved = read_json(path)
        extra = saved["jobs"]["bonsai"]
        reuse = saved["reuse"]
    reg = registration(read_json(j.ROOT / "protocol.json"), extra, reuse)
    if run:
        for s in FRESH:
            folder = inputs(s) / s
            info = read_json(inputs(s) / "datasets" / f"{s}.json")
            if any(
                sha256(folder / "sparse/0" / n) != h for n, h in info["prepared"].items()
            ) or any(
                sha256(folder / "images" / row["name"]) != row["sha256"] for row in info["views"]
            ):
                raise ValueError(f"Changed prepared data for {s}")
        for s in reuse:
            a.stage.A06_ARCHIVE = inputs(s)
            shared_for(s, reg)
        if not path.exists():
            write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("Changed 4Y registration")
    return reg


def baseline(s):
    return read_json((OUT if s == "bonsai" else j.ROOT) / s / "a0/completed.json")


def parent(s, reg):
    return (old.OUT if s in reg["reuse"] else OUT) / s


def shared_for(s, reg):
    root = parent(s, reg)
    if s in reg["reuse"]:
        if (
            sha256(root / "shared/trained.json") != FORKS[s]
            or sha256(old.OUT / "registration.json")
            != "1b4a41702c62cbeab116f04b87a64efe780a5b9ee4fcdb8930ef9d5fe41ae2bd"
        ):
            raise ValueError("Changed 4O fork")
        return old.check_shared(root)
    return check_shared(root)


def check_shared(root):
    folder = root / "shared"
    rec = m.receipt(folder)
    ident = baseline(root.name)["identity"]
    order = read_json(root / "camera_order.json")
    history = rec["growth"]
    if (
        rec["identity"] != ident
        or rec["updates"] != START
        or rec["resets"] != [3000, 6000]
        or rec["registration"] != sha256(OUT / "registration.json")
        or hashlib.sha256(struct.pack("<30000q", *order)).hexdigest() != ident["order"]
        or read_json(root / "development_split.json") != a.split_for(root.name)
        or rec["checkpoint"] != sha256(folder / "fork.pt")
        or rec["ema"] != sha256(folder / "ema.pt")
        or [x["step"] for x in history] != list(range(600, START, 100))
        or history[-1]["after"] != rec["gaussians"]
        or not 0 <= rec["transfer"] <= rec["setup"] < math.inf
        or [(x["step"], x["camera"]) for x in rec["checks"]] != [(i, order[i]) for i in o.CHECKS]
        or any(
            not 0 <= x[key] <= bench.LIMITS[key]
            for x in rec["checks"]
            for key in ("parameter_abs", "moment_rel")
        )
        or set(rec["clocks"].values()) != {START}
        or set(rec["clocks"]) != set(bench.GROUPS)
        or any(
            x["before"] + x["added"] - x["pruned"] - x["recycled"] != x["after"] for x in history
        )
    ):
        raise ValueError(f"Invalid shared prefix {folder}")
    prior.prior.check_blocks(rec, 0, rec["setup"])
    if rec["seconds"] != rec["blocks"][-1]["cumulative"]:
        raise ValueError("Unexpected prefix clock")
    return rec


def a0_state(root):
    folder = root / "a0"
    if not (folder / "trained.sha256").exists():
        if (folder / "complete.sha256").exists():
            raise ValueError("Lost baseline receipt")
        return None, False
    rec = m.receipt(folder)
    if (
        rec["registration"] != sha256(OUT / "registration.json")
        or rec["updates"] != 30000
        or rec["arm"] != "a0"
        or rec["checkpoint"] != sha256(folder / "final.pt")
        or rec["growth_sha256"] != sha256(folder / "growth.json")
    ):
        raise ValueError("Changed Bonsai baseline")
    return t.previous.completed(folder, rec)


def policy(root, rec):
    info = m.receipt(root / "policy")
    if (
        info["guard"] != v.v.groups(len(a.split_for(root.name)["train"]))[1]
        or len(info["scores"]["band"]) != len(info["guard"])
        or info["decision"] != x.decide(info["scores"])
        or info["checkpoint"] != rec["checkpoint"]
        or info["registration"] != rec["registration"]
        or not 0 < info["seconds"] < math.inf
    ):
        raise ValueError("Invalid fitting measurements")
    return info


def spec(root, rec, name):
    return v.u.spec(root, rec, name, v.v.planes(rec["identity"]["band"])[name], rec["seconds"])


def missing(root, rec):
    return [n for n in x.OPTIONS if not v.u.evaluated(root / "scores" / n, spec(root, rec, n))]


def worker(scene, phase):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    reg = verify(False)
    a.stage.A06_ARCHIVE = inputs(scene)
    job = reg["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong physical GPU")
    root = OUT / scene
    root.mkdir(exist_ok=True, parents=True)
    cfg = reg["config"]
    h = sha256(OUT / "registration.json")
    is_base = phase == "a0"
    if is_base:
        if scene != "bonsai":
            raise ValueError("Only Bonsai needs a fresh A0")
        rec, done = a0_state(root)
        if done:
            return
    else:
        shared = rec = None
        if (parent(scene, reg) / "shared/trained.sha256").exists():
            shared = shared_for(scene, reg)
            rec = v.u.status(root / "gain9", shared, cfg)[0]
        elif (root / "gain9/trained.sha256").exists():
            raise ValueError("Missing shared prefix")
        if (root / "policy/trained.sha256").exists():
            if rec is None:
                raise ValueError("Missing gain9 receipt")
            policy(root, rec)
            if not missing(root, rec):
                return
    with TemporaryDirectory(dir=root) as tmp:
        with (OUT / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = a.runner(Path(tmp), job, scene, "a0" if is_base else "uniform")
            tic = perf_counter()
            band = a.g.probe.fitting_band(r)
            setup = perf_counter() - tic
            identity = {
                "scene": scene,
                "device": device,
                "torch": str(torch.__version__),
                "band": band,
                "initial": a.s.fingerprint(r.splats),
                "order": r.camera_sha,
                "protocol": j.PROTOCOL,
            }
            if (not is_base and identity != baseline(scene)["identity"]) or (
                rec and rec["identity"] != identity
            ):
                raise ValueError("Mismatch with original initialization, cameras, GPU or depth")
            for name in ("development_split.json", "camera_order.json"):
                value = read_json(Path(tmp) / name)
                if not (root / name).exists():
                    write_json(root / name, value)
                if read_json(root / name) != value:
                    raise ValueError("Changed camera metadata")
            a.s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()

        try:
            if is_base:
                folder = root / "a0"
                if rec is None:
                    folder.mkdir(exist_ok=True)
                    r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                    rec = e.train(r, folder, "a0", identity, setup)
                    m.seal(
                        folder,
                        dict(
                            **rec,
                            registration=h,
                            gaussians=len(r.splats["means"]),
                            growth_sha256=sha256(folder / "growth.json"),
                        ),
                    )
                t.previous.evaluate(r, folder, j.scorer())
                a0_state(root)
                return
            if rec is None:
                r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                cache, transfer = o.cache_views(r)
                if shared is None:
                    print("Training 12K prefix", scene, flush=True)
                    o.prefix(r, root, identity, h, setup, cache, transfer)
                    shared = shared_for(scene, reg)
                print("Training gain9", scene, flush=True)
                engine.train(r, parent(scene, reg), root / "gain9", shared, "gain9", cfg, h, cache)
                del cache
                rec = v.u.status(root / "gain9", shared, cfg)[0]
            for opt in r.optimizers.values():
                opt.state.clear()
            r.strategy_state.clear()
            v.load(r, root / "gain9", rec)
            folder = root / "policy"
            if not (folder / "trained.sha256").exists():
                folder.mkdir(exist_ok=True)
                info = x.calibration(r, identity["band"])
                m.seal(folder, dict(**info, registration=h, checkpoint=rec["checkpoint"]))
            print("Frozen decision", policy(root, rec)["decision"], flush=True)
            metrics = j.scorer()
            for n in missing(root, rec):
                v.u.evaluate(r, root / "scores" / n, spec(root, rec, n), metrics)
        finally:
            r.writer.close()


def choices(info):
    d = x.decide(info["scores"])
    return {
        "adaptive": d["source"],
        "band": "band",
        "three_quarters": "three_quarters",
        "mse_only": x.OPTIONS[int(d["mse_db"] > 0)],
        "structure_only": x.OPTIONS[int(d["structure_db"] > 0)],
    }


def compare_scene(s, info, seconds, a0, options, refs):
    if not all(0 < t < math.inf for t in (seconds, a0, info["seconds"])):
        raise ValueError("Invalid time")
    ids = [(z["view"], z["target"]) for z in refs["clip"]]
    if (
        not ids
        or len({name for name, _ in ids}) != len(ids)
        or any(
            [(z["view"], z["target"]) for z in group] != ids
            for group in [*options.values(), *refs.values()]
        )
    ):
        raise ValueError("Unpaired development targets")
    decision = x.decide(info["scores"])
    for arm, source in choices(info).items():
        cost = 0 if arm in x.OPTIONS else info["seconds"]
        rows = options[source]
        result = x.w.compare(rows, {**refs, "gain9": options["band"]}, a0 / (seconds + cost))
        delta = {k: result.pop("vs_gain9_" + k) for k in x.METRICS}
        yield {
            "scene": s,
            "seed": 42,
            "policy": arm,
            "source": source,
            "seconds": seconds + cost,
            "a0_seconds": a0,
            "calibration": cost,
            "mse_db": decision["mse_db"],
            "structure_db": decision["structure_db"],
            **{k: mean(float(z[k]) for z in rows) for k in x.METRICS},
            **result,
            "protected": all(
                d <= 0 if k.endswith("lpips_vgg") else d >= 0 for k, d in delta.items()
            ),
            "improves": v.improves(delta),
            **{"vs_band_" + k: d for k, d in delta.items()},
        }


def summary(rows):
    scores = {}
    for arm in POLICIES:
        group = [r for r in rows if r["policy"] == arm]
        if [r["scene"] for r in group] != list(SCENES):
            raise ValueError("Expected nine ordered scenes per policy")
        misses = [r["scene"] for r in group if not r["passed"]]
        gains = [r["scene"] for r in group if r["improves"]]
        seconds = mean(r["seconds"] for r in group)
        scores[arm] = {
            "passes": 9 - len(misses),
            "misses": misses,
            "mean_seconds": seconds,
            "speedup": mean(r["a0_seconds"] for r in group) / seconds,
            "min_speedup": min(r["speedup"] for r in group),
            "opened": [r["scene"] for r in group if r["source"] == "three_quarters"],
            "improves_band": gains,
            "regressions": [r["scene"] for r in group if not r["protected"]],
            **{k: mean(r[k] for r in group) for k in x.METRICS},
        }
    p = scores["adaptive"]
    return {
        "stage": "4Y",
        "development_only": True,
        "seed": 42,
        "primary": "adaptive",
        "all_nine_pass": not p["misses"],
        "contribution_pass": not p["misses"] and not p["regressions"] and bool(p["improves_band"]),
        "policies": scores,
    }


def report(reg):
    rows = []
    views = []
    files = [
        OUT / "registration.json",
        j.ROOT / "protocol.json",
        *controls(),
        t.OUT / "registration.json",
    ]
    jviews = a.stage.csv_rows(j.OUT / "views.csv")
    indoor = a.stage.csv_rows(v.OUT / "views.csv")
    for s in SCENES:
        root = OUT / s
        a.stage.A06_ARCHIVE = inputs(s)
        base = baseline(s)
        if s == "bonsai":
            if not a0_state(root)[1]:
                raise ValueError("Incomplete Bonsai baseline")
            refs = read_json(root / "a0/replay.json")
            for mode in j.MODES:
                k.check_scores(root / "a0", base, mode, refs[mode])
                k.paired(
                    refs[mode], refs["clip"], a.stage.csv_rows(j.views(root / "a0", mode, 30000))
                )
        else:
            files.append(j.ROOT / s / "a0/completed.json")
            refs = {
                n: [z for z in jviews if z["scene"] == s and z["plane"] == n and z["arm"] == "a0"]
                for n in j.MODES
            }
        if [z["view"] for z in refs["clip"]] != a.split_for(s)["development"]:
            raise ValueError(f"Wrong camera split {s}")
        if s in INDOOR:
            info = read_json(v.OUT / s / "budget/policy/trained.json")
            info["seconds"] = info["select_seconds"]
            options = {
                n: [
                    z
                    for z in indoor
                    if z["scene"] == s and z["track"] == "budget" and z["source"] == n
                ]
                for n in x.OPTIONS
            }
            (rec,) = [
                z
                for z in a.stage.csv_rows(v.OUT / "scenes.csv")
                if z["scene"] == s and z["arm"] == "budget_band"
            ]
        else:
            shared = shared_for(s, reg)
            rec = v.u.status(root / "gain9", shared, reg["config"])[0]
            if not rec or missing(root, rec):
                raise ValueError(f"Incomplete 4Y scene {s}")
            info = policy(root, rec)
            options = {n: v.read_scores(root / "scores" / n, refs["clip"])[2] for n in x.OPTIONS}
            for folder in [root / "gain9", root / "policy", parent(s, reg) / "shared"]:
                files.extend(folder / n for n in ("trained.json", "trained.sha256"))
            for folder in [root / "scores" / n for n in x.OPTIONS] + (
                [root / "a0"] if s == "bonsai" else []
            ):
                files.extend([*k.evidence_files(folder), folder / "complete.sha256"])
            files.extend(root / n for n in ("development_split.json", "camera_order.json"))
        for row in compare_scene(s, info, float(rec["seconds"]), base["seconds"], options, refs):
            rows.append(dict(row, updates=int(rec["updates"]), gaussians=int(rec["gaussians"])))
        for label, group in {**refs, **options}.items():
            views.extend(
                {
                    "scene": s,
                    "source": label,
                    "view": z["view"],
                    "target": z["target"],
                    **{key: z[key] for key in x.METRICS},
                }
                for z in group
            )
    answer = summary(rows)
    write_json(OUT / "summary.json", answer)
    write_csv(OUT / "comparisons.csv", rows)
    write_csv(OUT / "views.csv", views)
    files.extend(OUT / n for n in ("summary.json", "comparisons.csv", "views.csv"))
    tmp = OUT / "review_4y.tmp"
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
    tmp.replace(OUT / "review_4y.zip")
    print(
        answer["policies"]["adaptive"],
        "Contribution",
        answer["contribution_pass"],
        OUT / "review_4y.zip",
        flush=True,
    )


def launch(pair):
    scenes, env = pair
    print(scenes, env["CUDA_VISIBLE_DEVICES"], env["OMP_NUM_THREADS"], "threads", flush=True)
    for s in scenes:
        for phase in ("a0", "candidate") if s == "bonsai" else ("candidate",):
            print("Starting", s, phase, flush=True)
            run_logged(
                [sys.executable, "-u", str(SCRIPT), "--run", "--worker", s, "--phase", phase],
                env,
                OUT / f"{s}_{phase}.log",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument(
        "--data", type=Path, default=REPO / "data", help="Root containing bonsai or bonsai_factor2"
    )
    parser.add_argument("--worker", choices=FRESH, help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=("a0", "candidate"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    v.u.OUT = t.previous.OUT = OUT
    if args.worker or args.phase:
        if not (args.run and args.worker and args.phase):
            parser.error("Invalid worker")
        with lock(OUT / (args.worker + ".lock")):
            worker(args.worker, args.phase)
        return
    with lock(OUT / ".lock"):
        plan = verify(args.run, args.data.resolve())
        print("Reusing Room, Kitchen and prefixes", plan["reuse"], flush=True)
        if args.run:
            cpus = j.quality.cpus()
            args.use_current_python = True
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4y", [None], cpus)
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
            pairs = list(j.assign({s: plan["jobs"][s] for s in FRESH}, devices, env, cpus))
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(launch, pairs))

        report(plan)


if __name__ == "__main__":
    main()
