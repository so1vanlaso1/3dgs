"""Stage 4W. Evaluate the fixed 75% cutoff on six saved 4T gain9 models. Never trains."""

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

import run_quality_4t as t
import run_quality_4v as v
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4t import A0, SEEDS, a, j, k, previous

OUT = REPO / "results/a07_4w"
SCRIPT = Path(__file__).resolve()
CONTROL = {
    "registration.json": "a2e32bcd1103968e32f1af24e011ff127cb179712b1ac4be907654529ff570fb",
    "views.csv": "71cd3b256398b25b8922bbc1891cd209c0dd99bcaad164cf18ee7c529bb5dc74",
    "scenes.csv": "e6a3a9336f4df7ce4cc30b7336ce6d023914a46519520b94b96e98e0e602dd33",
}
RECEIPTS = "8aad38515f24d758529666e48c697112a592d20a105b8f067602b546cc66bd4d"
SOURCES = "d74f3bb375af7ee97ab0215e0d4559a730242cd2bbf63aa5f6e4509a2f2028e4"
PAIRS = tuple((s, i) for s in A0 for i in SEEDS)


def parent(s, i):
    return t.OUT / s / str(i) / "gain9"


def registration(plan):
    files = sorted(
        [
            *SCRIPT.parent.glob("quality_4[k-v]_*.py"),
            *SCRIPT.parent.glob("run_quality_4[j-v].py"),
            SCRIPT.with_name("quality_color_refit.py"),
            SCRIPT.with_name("score_a06_png.py"),
        ]
    )
    if (
        hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)).hexdigest()
        != SOURCES
    ):
        raise ValueError("Changed 4T–4V evaluation sources")
    for name, digest in CONTROL.items():
        if sha256(t.OUT / name) != digest:
            raise ValueError(f"Changed 4T reference {name}")
    if (
        hashlib.sha256(
            b"".join((parent(*p) / "trained.json").read_bytes() for p in PAIRS)
        ).hexdigest()
        != RECEIPTS
    ):
        raise ValueError("Expected all six original 4T gain9 receipts")
    return {
        "stage": "4W",
        "protocol": j.PROTOCOL,
        "controls": CONTROL,
        "receipts": RECEIPTS,
        "sources": SOURCES,
        "runner": sha256(SCRIPT),
        "runtime": plan["runtime"],
        "scale": 0.75,
        "seeds": list(SEEDS),
        "devices": {s: plan["jobs"][s]["device"] for s in A0},
        "gate": "All six pairs beat both A0 trainer planes and clipped A0 PNG on all metrics at inherited speed >=2x",
        "timing": "4T training seconds including prefix. No new optimization. Evaluation excluded.",
    }


def spec(s, i):
    rec = read_json(parent(s, i) / "trained.json")
    ident = rec["identity"]
    if (ident["scene"], ident["seed"]) != (s, i) or not rec["allocation"]["moved"]:
        raise ValueError("Wrong 4T pair or inactive split")
    return {
        **{k: rec[k] for k in ("checkpoint", "updates", "prefix_seconds", "seconds", "gaussians")},
        "arm": "budget_three_quarters",
        "identity": dict(ident, band=0.75 * ident["band"]),
        "training_band": ident["band"],
        "registration": sha256(OUT / "registration.json"),
    }


def validate_model(s, i):
    folder = parent(s, i)
    rec = read_json(folder / "trained.json")
    if sha256(folder / "final.pt") != rec["checkpoint"]:
        raise ValueError(f"Changed 4T model at {folder}")
    return rec


def verify(run):
    path = j.ROOT / "protocol.json"
    plan = read_json(path)
    if sha256(path) != j.PROTOCOL or plan["sources"] != j.quality.data.sources():
        raise ValueError("Changed quality inputs or protocol")
    reg = registration(plan)
    if run:
        for pair in PAIRS:
            validate_model(*pair)
        for scene in A0:
            job = plan["jobs"][scene]
            data = Path(job["data"])
            inputs = read_json(j.ROOT / "inputs/datasets" / f"{scene}.json")
            if (
                Path(job["config"]).resolve() != t.e.CONFIG.resolve()
                or any(sha256(data / "sparse/0" / n) != h for n, h in inputs["prepared"].items())
                or any(sha256(data / "images" / x["name"]) != x["sha256"] for x in inputs["views"])
            ):
                raise ValueError(f"Changed dataset for {scene}")
    path = OUT / "registration.json"
    if run and not path.exists():
        write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("Changed 4W registration")
    return plan


def worker(scene, seed):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = read_json(j.ROOT / "protocol.json")
    if sha256(j.ROOT / "protocol.json") != j.PROTOCOL or registration(plan) != read_json(
        OUT / "registration.json"
    ):
        raise ValueError("Worker protocol changed")
    job = plan["jobs"][scene]
    folder = OUT / scene / str(seed)
    expected = spec(scene, seed)
    if v.u.evaluated(folder, expected):
        print("Reusing", scene, seed, flush=True)
        return
    rec = validate_model(scene, seed)
    identity = rec["identity"]
    if (
        str(torch.cuda.get_device_properties(0).uuid) != identity["device"]
        or job["device"] != identity["device"]
    ):
        raise ValueError("Wrong physical GPU")
    folder.mkdir(parents=True, exist_ok=True)
    v.u.OUT = OUT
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
            v.load(r, parent(scene, seed), rec)
            print("Evaluating", scene, seed, expected["identity"]["band"], flush=True)
            v.u.evaluate(r, folder, expected, j.scorer())
        finally:
            r.writer.close()


def compare(rows, refs, speed):
    if set(refs) != {"native", "clip", "gain9"} or not rows or not 0 < speed < math.inf:
        raise ValueError("Incomplete controls, views or timing")
    differences = {}
    margins = []
    for label, ref in refs.items():
        for path in ("original_", "png_"):
            for metric in j.TOL:
                key = path + metric
                d = [float(x[key]) - float(y[key]) for x, y in zip(rows, ref, strict=True)]
                if not all(map(math.isfinite, d)):
                    raise ValueError("Nonfinite paired metric")
                differences["vs_" + label + "_" + key] = mean(d)
                if label == "gain9" or (label == "native" and path == "png_"):
                    continue
                margins.append([-v if metric == "lpips_vgg" else v for v in d])
    quality = all(mean(seq) > 0 for seq in margins)
    loo = sum(all(math.fsum(seq) - seq[i] > 0 for seq in margins) for i in range(len(rows)))
    return {
        "passed": quality and speed >= 2,
        "quality_pass": quality,
        "speedup": speed,
        "loo_quality_passes": loo,
        "views": len(rows),
        **differences,
    }


def summary(rows):
    if [(x["scene"], x["seed"]) for x in rows] != list(PAIRS):
        raise ValueError("Incomplete or reordered pairs")
    return {
        "stage": "4W",
        "development_only": True,
        "new_training_steps": 0,
        "passes": sum(r["passed"] for r in rows),
        "all_six_pass": all(r["passed"] for r in rows),
        "misses": [[r["scene"], r["seed"]] for r in rows if not r["passed"]],
        "mean_change_vs_gain9": {
            k: mean(r[k] for r in rows) for k in rows[0] if k.startswith("vs_gain9_")
        },
    }


def report():
    raw = a.stage.csv_rows(t.OUT / "views.csv")
    clocks = {
        (x["scene"], int(x["seed"])): float(x["seconds"])
        for x in a.stage.csv_rows(t.OUT / "scenes.csv")
        if x["arm"] == "a0" and x["plane"] == "clip"
    }
    comparisons = []
    effects = []
    files = [OUT / "registration.json", j.ROOT / "protocol.json", *(t.OUT / n for n in CONTROL)]
    for s, i in PAIRS:
        folder = OUT / s / str(i)
        expected = spec(s, i)
        if not v.u.evaluated(folder, expected):
            raise ValueError(f"Missing evaluation at {folder}")
        refs = {
            name: [
                r
                for r in raw
                if (r["scene"], r["seed"], r["arm"], r["plane"]) == (s, str(i), arm, plane)
            ]
            for name, arm, plane in (
                ("native", "a0", "native"),
                ("clip", "a0", "clip"),
                ("gain9", "gain9", "clip"),
            )
        }
        rec, scores, views = v.read_scores(folder, refs["clip"])
        for ref in refs.values():
            if [(x["view"], x["target"]) for x in ref] != [(x["view"], x["target"]) for x in views]:
                raise ValueError("Unpaired development views")
        result = compare(views, refs, clocks[s, i] / rec["seconds"])
        comparisons.append(
            {
                "scene": s,
                "seed": i,
                "near": rec["identity"]["band"],
                "training_seconds": rec["seconds"],
                "a0_seconds": clocks[s, i],
                "gaussians": rec["gaussians"],
                **scores,
                **result,
            }
        )
        for x, y in zip(views, refs["gain9"], strict=True):
            effects.append(
                {
                    "scene": s,
                    "seed": i,
                    **x,
                    **{
                        "vs_gain9_" + p + m: x[p + m] - float(y[p + m])
                        for p in ("original_", "png_")
                        for m in j.TOL
                    },
                }
            )
        files.extend(
            [parent(s, i) / "trained.json", *k.evidence_files(folder), folder / "complete.sha256"]
        )
    answer = summary(comparisons)
    write_json(OUT / "summary.json", answer)
    write_csv(OUT / "comparisons.csv", comparisons)
    write_csv(OUT / "views.csv", effects)
    files.extend(OUT / name for name in ("summary.json", "comparisons.csv", "views.csv"))
    tmp = OUT / "review_4w.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            name = (
                "controls/4t/" + p.relative_to(t.OUT).as_posix()
                if p.is_relative_to(t.OUT)
                else p.relative_to(OUT).as_posix()
                if p.is_relative_to(OUT)
                else "protocol.json"
            )
            if name in z.NameToInfo or p.suffix not in (".csv", ".json", ".sha256"):
                raise ValueError(name)
            z.write(p, name)
    tmp.replace(OUT / "review_4w.zip")
    print(answer, OUT / "review_4w.zip", flush=True)
    return answer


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
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4w", [None], cpus)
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
            j.prepare_scorer()
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(launch, pairs))
        report()


if __name__ == "__main__":
    main()
