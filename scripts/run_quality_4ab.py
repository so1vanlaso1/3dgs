"""4AB. Measure quality versus time for two prespecified D_dual_rms horizons."""

import argparse
import hashlib
import importlib.util
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import quality_4ab_engine as engine
import run_quality_4aa as aa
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

OUT = REPO / "results/a07_4ab"
SCRIPT = Path(__file__).resolve()
PINS = {
    "registration.json": "a260cd2a4ffd40874a5c1b895948ff2f15fe7d10200e722cc8041c5c2929a822",
    "comparisons.csv": "015fc3428a9579afb6693977e15aaaa66267d4b0a6e19b93b693f70712d6208f",
}
COMMON = "1d67d517637bba981895bf90cc4bab53f941fb0cb0af5a55b8729f9e6b35b703"
MODES = ("adaptive", *x.OPTIONS)


def common(scene, plan):
    _, shared = z.fork(scene, plan)
    parent = aa.OUT / scene / "common"
    return parent, aa.validate(
        parent,
        shared,
        plan["config"],
        read_json(aa.OUT / "registration.json"),
        y.baseline(scene)["seconds"] / 2,
    )


def verify(run):
    for name, digest in PINS.items():
        if sha256(aa.OUT / name) != digest:
            raise ValueError(f"Changed 4AA evidence {name}")
    digest = hashlib.sha256(
        b"".join((aa.OUT / s / "common/trained.json").read_bytes() for s in SCENES)
    )
    if digest.hexdigest() != COMMON:
        raise ValueError("Changed 4AA common checkpoints")
    plan, parent = aa.verify(run)
    reg = {
        "stage": "4AB",
        "seed": 42,
        "scenes": list(SCENES),
        "primary": engine.PRIMARY,
        "fork": engine.FORK,
        "configs": engine.design(parent["profiles"]["dual_rms"]),
        "pins": PINS,
        "common": COMMON,
        "runner": sha256(SCRIPT),
        "engine": sha256(Path(engine.__file__)),
        "gate": "Strict quality on all five. Report 2x separately and preserve the historical joint gate.",
    }
    path = OUT / "registration.json"
    if run:
        for scene in SCENES:
            common(scene, plan)
        if not path.exists():
            write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("Changed 4AB registration")
    return plan, reg


def worker(scene, arm):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan, reg = verify(False)
    parent, shared = common(scene, plan)
    registration = sha256(OUT / "registration.json")
    if arm != "shared":
        parent = OUT / scene / "shared"
        shared = engine.validate(parent, shared, reg["configs"]["shared"], registration)
    cfg = reg["configs"][arm]
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong GPU")
    root = OUT / scene / arm
    root.mkdir(parents=True, exist_ok=True)
    rec = None
    if (root / "trained.sha256").exists():
        rec = engine.validate(root, shared, cfg, registration)
        if arm == "shared":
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
                engine.train(r, parent, root, shared, cfg, registration, cache)
                del cache
                rec = engine.validate(root, shared, cfg, registration)
                if arm == "shared":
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


def quality_misses(row):
    """Explain the same nine strict comparisons used by 4W, without rounding."""
    misses = []
    for label, path in (("native", "original"), ("clip", "original"), ("clip", "png")):
        for metric in j.TOL:
            key = f"vs_{label}_{path}_{metric}"
            delta = row[key]
            if not (delta < 0 if metric == "lpips_vgg" else delta > 0):
                misses.append(key)
    if row["quality_pass"] != (not misses):
        raise ValueError("Inconsistent quality gate")
    return misses


def summary(rows):
    expected = [
        (s, arm, policy) for s in SCENES for arm in engine.ENDS for policy in MODES
    ]
    if [(r["scene"], r["arm"], r["policy"]) for r in rows] != expected:
        raise ValueError("Missing or reordered 4AB results")
    policies = {}
    for arm in engine.ENDS:
        policies[arm] = {}
        for mode in MODES:
            group = [r for r in rows if r["arm"] == arm and r["policy"] == mode]
            misses = [r["scene"] for r in group if not r["quality_pass"]]
            gains = [r["scene"] for r in group if r["improves"]]
            regressions = [r["scene"] for r in group if not r["protected"]]
            policies[arm][mode] = dict(
                quality_misses=misses,
                quality_passes=len(group) - len(misses),
                speed_misses=[r["scene"] for r in group if r["speedup"] < 2],
                joint_passes=sum(r["passed"] for r in group),
                speedup=mean(r["a0_seconds"] for r in group)
                / mean(r["seconds"] for r in group),
                min_speedup=min(r["speedup"] for r in group),
                improves_band=gains,
                regressions=regressions,
                contribution_pass=mode == "adaptive"
                and not misses
                and not regressions
                and bool(gains),
                **{k: mean(r[k] for r in group) for k in x.METRICS},
            )
    winners = [
        arm for arm in engine.ENDS if not policies[arm]["adaptive"]["quality_misses"]
    ]
    return {
        "stage": "4AB",
        "development_only": True,
        "primary": engine.PRIMARY,
        "primary_quality_pass": engine.PRIMARY in winners,
        "quality_winners": winners,
        "joint_winners": [
            arm for arm in winners if not policies[arm]["adaptive"]["speed_misses"]
        ],
        "policies": policies,
    }


def report(plan, reg):
    files = [
        OUT / "registration.json",
        *[aa.OUT / n for n in PINS],
        *[y.OUT / n for n in z.PINS],
        j.OUT / "views.csv",
        y.OUT / "bonsai/a0/replay.json",
    ]
    old = {
        (r["scene"], r["policy"]): r
        for r in a.stage.csv_rows(aa.OUT / "comparisons.csv")
        if r["arm"] == "D_dual_rms"
    }
    jrows = a.stage.csv_rows(j.OUT / "views.csv")
    rows = []
    registration = sha256(OUT / "registration.json")
    for s in SCENES:
        parent, shared = common(s, plan)
        root = OUT / s
        base = y.baseline(s)["seconds"]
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
            files.append(j.ROOT / s / "a0/completed.json")
        if any(float(old[s, mode]["a0_seconds"]) != base for mode in MODES):
            raise ValueError("Changed A0 clock")
        files.extend(
            [
                y.parent(s, plan) / "development_split.json",
                y.OUT / s / "gain9/trained.json",
            ]
        )
        for folder in (y.parent(s, plan) / "shared", parent, root / "shared"):
            files.extend([folder / "trained.json", folder / "trained.sha256"])
        trunk = engine.validate(
            root / "shared", shared, reg["configs"]["shared"], registration
        )
        scores = {}
        for arm in engine.ENDS:
            folder = root / arm
            rec = engine.validate(folder, trunk, reg["configs"][arm], registration)
            scores[arm] = aa.measurements(folder, rec, refs, base, files)
            for mode in MODES:
                row = scores[arm][mode]
                result = dict(
                    row,
                    quality_misses=" ".join(quality_misses(row)),
                    arm=arm,
                    updates=rec["updates"],
                    gaussians=rec["gaussians"],
                    peak_bytes=rec["peak_bytes"],
                    seconds_left=base / 2 - row["seconds"],
                    speed_target_met=row["speedup"] >= 2,
                    feature_calls=sum(q["feature_calls"] for q in (shared, trunk, rec)),
                    max_tail_processes=max(
                        (
                            int(v["compute_processes"])
                            for q in (trunk, rec)
                            for v in q["telemetry"]
                            if str(v.get("compute_processes", "")).isdigit()
                        ),
                        default=None,
                    ),
                )
                for key in (*x.METRICS, "seconds"):
                    result["vs_4aa_D_" + key] = row[key] - float(old[s, mode][key])
                    result["vs_short_" + key] = (
                        row[key] - scores[engine.PRIMARY][mode][key]
                    )
                rows.append(result)
    answer = summary(rows)
    write_json(OUT / "summary.json", answer)
    write_csv(OUT / "comparisons.csv", rows)
    files.extend([OUT / "summary.json", OUT / "comparisons.csv"])
    tmp = OUT / "review_4ab.tmp"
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
    tmp.replace(OUT / "review_4ab.zip")
    for row in rows:
        if row["policy"] == "adaptive":
            print(
                row["scene"],
                row["updates"],
                f"{row['speedup']:.3f}x",
                row["quality_misses"] or "quality passed",
            )
    for arm, results in answer["policies"].items():
        q = results["adaptive"]
        print(
            arm,
            "quality",
            q["quality_passes"],
            "/5, misses",
            q["quality_misses"],
            "aggregate speed",
            round(q["speedup"], 3),
            "x, joint wins",
            q["joint_passes"],
        )
    print(
        "Quality winners",
        answer["quality_winners"],
        "Quality plus 2x winners",
        answer["joint_winners"],
        OUT / "review_4ab.zip",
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
        for arm in ("shared", *engine.ENDS):
            run(s, arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", choices=SCENES, help=argparse.SUPPRESS)
    profiles = set(engine.ENDS)
    parser.add_argument(
        "--arm", choices=sorted(profiles | {"shared"}), help=argparse.SUPPRESS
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
                args, OUT, sha256(SCRIPT), "a07-4ab", [None], cpus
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
