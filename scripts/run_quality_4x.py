"""4X. Guard the 75% cutoff using only cached fitting cameras. No training."""

import argparse
import importlib.util
import math
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import run_quality_4t as t
import run_quality_4v as v
import run_quality_4w as w
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4t import A0, SEEDS, a, j, previous

OUT = REPO / "results/a07_4x"
SCRIPT = Path(__file__).resolve()

PAIRS = w.PAIRS
OPTIONS = ("band", "three_quarters")
INDOOR = ("room", "kitchen")
METRICS = tuple(p + m for p in ("original_", "png_") for m in j.TOL)


def controls():
    return {
        v.OUT
        / "comparisons.csv": "551bdc751f36abd06e4ee2bc421ed0675be2fc466ea8fbb15edd7cb666430976",
        v.OUT
        / "room/budget/policy/trained.json": "d2934d29dbcb18dee9420635676754276549d39b6c3ff654a035641e88630570",
        v.OUT
        / "kitchen/budget/policy/trained.json": "019cde19bbf70f12e83908f23dfe980308ab46a2eed693930eee91c24e305a26",
        w.OUT
        / "registration.json": "ca3c5f8c3c729d8fa0a55bc229dc4c54d6bf5e8934a7a84df1de82585ac547a6",
        w.OUT / "views.csv": "5c09478df69690472f535815cc8c847d63458a96670a22f8c22917b5d8ae2c6a",
    }


def registration(plan):
    if sha256(w.SCRIPT) != read_json(w.OUT / "registration.json")["runner"]:
        raise ValueError("Changed 4W runner")
    for path, h in controls().items():
        if sha256(path) != h:
            raise ValueError(f"Changed development evidence {path}")
    counts = {}
    for s in A0:
        if sha256(j.ROOT / "inputs/datasets" / f"{s}.json") != plan["jobs"][s]["manifest"]:
            raise ValueError(f"Changed manifest {s}")
        counts[s] = len(a.split_for(s)["train"])
    return {
        "stage": "4X",
        "runner": sha256(SCRIPT),
        "parent": w.registration(plan),
        "evidence": {p.relative_to(REPO).as_posix(): h for p, h in controls().items()},
        "counts": counts,
        "rule": "Require positive worst leave-one-out dB on both MSE and local structure",
        "gate": "All eight strict A0 wins at >=2x including calibration, no quality regression vs band on either path, at least one strict PSNR gain on both paths",
    }


def verify(run):
    plan = w.verify(run)
    expected = registration(plan)
    path = OUT / "registration.json"
    if run and not path.exists():
        write_json(path, expected)
    if read_json(path) != expected:
        raise ValueError("Changed 4X registration")
    return plan


def decide(scores):
    base, trial = (scores[k] for k in OPTIONS)
    if (
        len(base) < 2
        or len(base) != len(trial)
        or any(len(row) != 2 or not all(0 <= x < math.inf for x in row) for row in [*base, *trial])
    ):
        raise ValueError("Invalid fitting measurements")

    def robust(k):
        gains = [
            10 * (math.log10(max(x[k], 1e-12)) - math.log10(max(y[k], 1e-12)))
            for x, y in zip(base, trial, strict=True)
        ]
        return (math.fsum(gains) - max(gains)) / (len(gains) - 1)

    mse, structure = robust(0), robust(1)
    return {
        "source": OPTIONS[int(min(mse, structure) > 0)],
        "mse_db": mse,
        "structure_db": structure,
    }


def calibration(r, band):
    import torch
    from quality_color_refit import errors

    r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
    cache, _ = v.o.cache_views(r)
    with torch.no_grad():
        torch.cuda.synchronize()
        start = perf_counter()
        guard = v.v.groups(len(cache))[1]
        scores = {}
        for key in OPTIONS:
            near = v.v.planes(band)[key]
            values = []
            for i in guard:
                rgb, target, _ = v.v.phase(r, cache[i], i, near)
                values.append(errors(rgb, target))
            scores[key] = torch.stack(values).cpu().tolist()
        decision = decide(scores)
        torch.cuda.synchronize()
        return {
            "guard": guard,
            "scores": scores,
            "decision": decision,
            "seconds": perf_counter() - start,
        }


def receipt(s, i):
    info = v.m.receipt(OUT / s / str(i))
    count = read_json(OUT / "registration.json")["counts"][s]
    if (
        info["registration"] != sha256(OUT / "registration.json")
        or info["checkpoint"] != read_json(w.parent(s, i) / "trained.json")["checkpoint"]
        or info["guard"] != v.v.groups(count)[1]
        or len(info["scores"]["band"]) != len(info["guard"])
        or info["decision"] != decide(info["scores"])
        or not 0 < info["seconds"] < math.inf
    ):
        raise ValueError("Unmatched guard receipt")
    return info


def worker(scene, seed):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = w.verify(False)
    if sha256(j.ROOT / "protocol.json") != j.PROTOCOL or registration(plan) != read_json(
        OUT / "registration.json"
    ):
        raise ValueError("Worker protocol changed")
    job = plan["jobs"][scene]
    folder = OUT / scene / str(seed)
    if (folder / "trained.sha256").exists():
        receipt(scene, seed)
        print("Reusing", scene, seed, flush=True)
        return
    rec = w.validate_model(scene, seed)
    identity = rec["identity"]
    if (
        str(torch.cuda.get_device_properties(0).uuid) != identity["device"]
        or job["device"] != identity["device"]
    ):
        raise ValueError("Wrong physical GPU")
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        with (OUT / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = previous.engine.runner(Path(tmp), job, scene, "uniform", seed)
            from gsplat.cuda._backend import _C

            if _C is None:
                raise RuntimeError("CUDA extension unavailable")
        try:
            if (
                identity["initial"] != a.s.fingerprint(r.splats)
                or identity["order"] != r.camera_sha
                or identity["band"] != a.g.probe.fitting_band(r)
                or identity["torch"] != str(torch.__version__)
            ):
                raise ValueError("Unmatched initialization, order, near plane or runtime")
            v.load(r, w.parent(scene, seed), rec)

            info = calibration(r, identity["band"])
            v.m.seal(
                folder,
                dict(
                    **info,
                    registration=sha256(OUT / "registration.json"),
                    checkpoint=rec["checkpoint"],
                ),
            )
            print(scene, seed, receipt(scene, seed)["decision"], flush=True)
        finally:
            r.writer.close()


def result(scene, seed, decision, cost, seconds, speed, quality, deltas):
    if (
        not all(math.isfinite(x) and x > 0 for x in (cost, seconds, speed))
        or set(deltas) != set(METRICS)
        or not all(map(math.isfinite, deltas.values()))
    ):
        raise ValueError("Invalid scores or timing")
    charged = speed * seconds / (seconds + cost)
    protected = all(d <= 0 if k.endswith("lpips_vgg") else d >= 0 for k, d in deltas.items())
    return dict(
        scene=scene,
        seed=seed,
        **decision,
        calibration_seconds=cost,
        seconds=seconds + cost,
        speedup=charged,
        quality_pass=quality,
        passed=quality and charged >= 2,
        protected=protected,
        improves=v.improves(deltas),
        **{"vs_band_" + k: d for k, d in deltas.items()},
    )


def indoor():
    rows = a.stage.csv_rows(v.OUT / "comparisons.csv")
    for s in INDOOR:
        info = read_json(v.OUT / s / "budget/policy/trained.json")
        decision = decide(info["scores"])
        (x,) = [x for x in rows if x["scene"] == s and x["arm"] == "budget_" + decision["source"]]
        yield result(
            s,
            42,
            decision,
            info["select_seconds"],
            float(x["seconds"]),
            float(x["speedup"]),
            x["quality_pass"] == x["png_win"] == "True",
            {k: float(x["vs_budget_" + k]) for k in METRICS},
        )


def outdoor():
    raw = a.stage.csv_rows(t.OUT / "views.csv")
    opened = a.stage.csv_rows(w.OUT / "views.csv")
    clocks = a.stage.csv_rows(t.OUT / "scenes.csv")
    for s, i in PAIRS:
        info = receipt(s, i)

        def matched(x, s=s, i=i):
            return x["scene"] == s and int(x["seed"]) == i

        refs = {
            name: [x for x in raw if matched(x) and x["arm"] == arm and x["plane"] == plane]
            for name, arm, plane in (
                ("clip", "a0", "clip"),
                ("native", "a0", "native"),
                ("gain9", "gain9", "clip"),
            )
        }
        rows = (
            refs["gain9"]
            if info["decision"]["source"] == "band"
            else [x for x in opened if matched(x)]
        )
        for ref in refs.values():
            if [(x["view"], x["target"]) for x in ref] != [(x["view"], x["target"]) for x in rows]:
                raise ValueError("Unpaired views")
        (a0,) = [
            float(x["seconds"])
            for x in clocks
            if matched(x) and x["arm"] == "a0" and x["plane"] == "clip"
        ]
        seconds = read_json(w.parent(s, i) / "trained.json")["seconds"]
        comparison = w.compare(rows, refs, a0 / seconds)
        yield result(
            s,
            i,
            info["decision"],
            info["seconds"],
            seconds,
            a0 / seconds,
            comparison["quality_pass"],
            {k: comparison["vs_gain9_" + k] for k in METRICS},
        )


def summary(rows):
    if [(x["scene"], x["seed"]) for x in rows] != [(s, 42) for s in INDOOR] + list(PAIRS):
        raise ValueError("Incomplete or reordered pairs")
    passed = all(x["passed"] for x in rows)
    return {
        "stage": "4X",
        "development_only": True,
        "new_training_steps": 0,
        "passes": sum(x["passed"] for x in rows),
        "all_eight_pass": passed,
        "contribution_pass": passed
        and all(x["protected"] for x in rows)
        and any(x["improves"] for x in rows),
        "misses": [[x["scene"], x["seed"]] for x in rows if not x["passed"]],
        "opened": [[x["scene"], x["seed"]] for x in rows if x["source"] != "band"],
        "minimum_speedup": min(x["speedup"] for x in rows),
    }


def report():
    rows = [*indoor(), *outdoor()]
    answer = summary(rows)
    write_json(OUT / "summary.json", answer)
    write_csv(OUT / "comparisons.csv", rows)
    files = [
        *controls(),
        *(t.OUT / n for n in w.CONTROL),
        j.ROOT / "protocol.json",
        *(OUT / n for n in ("registration.json", "summary.json", "comparisons.csv")),
    ]
    for s, i in PAIRS:
        files.append(w.parent(s, i) / "trained.json")
        files.extend(OUT / s / str(i) / n for n in ("trained.json", "trained.sha256"))
    tmp = OUT / "review_4x.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            name = (
                path.relative_to(OUT)
                if path.is_relative_to(OUT)
                else Path("controls") / path.relative_to(REPO / "results")
            )
            archive.write(path, name.as_posix())
    tmp.replace(OUT / "review_4x.zip")
    print(answer, OUT / "review_4x.zip", flush=True)


def launch(pair):
    (scene,), env = pair
    print(
        "Starting",
        scene,
        env["CUDA_VISIBLE_DEVICES"],
        env["OMP_NUM_THREADS"],
        "threads",
        flush=True,
    )
    for seed in SEEDS:
        print("Starting", scene, seed, flush=True)
        run_logged(
            [sys.executable, "-u", str(SCRIPT), "--run", "--seed", str(seed), "--worker", scene],
            env,
            OUT / (scene + ".log"),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", choices=A0, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, choices=SEEDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if bool(args.worker) != bool(args.seed):
        parser.error("Internal worker requires scene and seed")
    a.stage.A06_ARCHIVE = j.ROOT / "inputs"
    if args.worker:
        if not args.run:
            parser.error("A worker requires --run")
        with lock(OUT / (args.worker + ".lock")):
            worker(args.worker, args.seed)
        return
    with lock(OUT / ".lock"):
        plan = verify(args.run)
        if args.run:
            cpus = j.quality.cpus()
            args.use_current_python = True
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4x", [None], cpus)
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
            pairs = list(j.assign({s: plan["jobs"][s] for s in A0}, devices, env, cpus))
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(launch, pairs))
        report()


if __name__ == "__main__":
    main()
