"""Stage 4T. Test gain and cadence on the six 4S forks. Only --run trains."""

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

import quality_4t_engine as engine
import run_quality_4s as previous
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4s import (
    A0,
    SEEDS,
    a,
    check_allocation,
    e,
    j,
    k,
    l,
    leave_one_out,
    m,
    o,
    prior,
)

OUT = REPO / "results/a07_4t"
SCRIPT = Path(__file__).resolve()
OLD = {
    "registration.json": "e86d082a468f10b074a9f1d36f544af2c41034e052c55d761b91ab5f81711f83",
    "summary.json": "b1ed9b117783b4f6a45f20cb376a992fcee276d29b778d8f4f8c92a9e31baf29",
    "views.csv": "496615e48c5e2821167ac45da1d1e66b89529b7b2628d5dae0d2be0dcf9929ec",
    "comparisons.csv": "7fbaa6b39a9e0dc35b0a0ac58dfcccce5b95667f4603d70827842d1c4e2c800c",
}
RECEIPTS = "6d400f9f753b67b154a3f64bb20168d55f8147e85164009b6666e5549e53d95d"


def parents():
    return [previous.OUT / s / str(i) for s in A0 for i in SEEDS]


def receipt_digest():
    files = sorted(
        root / path
        for root in parents()
        for path in (
            "shared/trained.json",
            "a0/complete.sha256",
            "strong_swap/trained.json",
            "random_swap/trained.json",
        )
    )
    return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()


def registration(plan):
    if receipt_digest() != RECEIPTS:
        raise ValueError("Unexpected 4S fork, reference or allocation evidence")
    arms = engine.design(read_json(previous.OUT / "registration.json")["arms"])
    return {
        "stage": "4T",
        "protocol": j.PROTOCOL,
        "previous": OLD,
        "receipts": RECEIPTS,
        "sources": {p.name: sha256(p) for p in (SCRIPT, Path(engine.__file__))},
        "devices": {s: plan["jobs"][s]["device"] for s in A0},
        "runtime": plan["runtime"],
        "seeds": list(SEEDS),
        "schedule": {
            s: {str(seed): previous.schedule(s, seed, arms)["tails"] for seed in SEEDS} for s in A0
        },
        "arms": arms,
        "primary": engine.PRIMARY,
        "weights": j.WEIGHTS,
        "strict": "Same arm beats both matched 4S 30K A0 planes on all three trainer metrics at >=2x in all six pairs",
        "png": "Also beat clipped 4S A0 on all three PNG metrics in all six pairs",
    }


def check_parent(parent):
    shared = previous.check_shared(parent)
    base, done = previous.baseline_status(parent)
    if not done or base["identity"] != shared["identity"]:
        raise ValueError(f"Missing paired 4S reference at {parent}")
    return shared


def verify(run):
    for name, h in OLD.items():
        if sha256(previous.OUT / name) != h:
            raise ValueError(f"Changed 4S evidence at {name}")
    plan = previous.verify(False)
    reg = registration(plan)
    for parent in parents():
        check_parent(parent)
    if run:
        for scene in A0:
            job = plan["jobs"][scene]
            data = Path(job["data"])
            inputs = read_json(j.ROOT / "inputs/datasets" / f"{scene}.json")
            if (
                Path(job["config"]).resolve() != e.CONFIG.resolve()
                or any(sha256(data / "sparse/0" / n) != h for n, h in inputs["prepared"].items())
                or any(sha256(data / "images" / v["name"]) != v["sha256"] for v in inputs["views"])
            ):
                raise ValueError(f"Changed inputs for {scene}")
    path = OUT / "registration.json"
    if run and not path.exists():
        write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("4T registration changed. Preserve previous results.")
    return plan


def status(folder, shared, cfg):
    seal = folder / "complete.sha256"
    if not (folder / "trained.sha256").exists():
        if seal.exists():
            raise ValueError("Missing training receipt")
        return None, False
    rec = m.receipt(folder)
    calls = engine.calls(cfg)
    conflict = rec["conflict_fraction"]
    if (
        rec["registration"] != sha256(OUT / "registration.json")
        or rec["arm"] != folder.name
        or rec["config"] != cfg
        or rec["start"] != engine.START
        or rec["updates"] != cfg["end"]
        or rec["checkpoint"] != sha256(folder / "final.pt")
        or rec["identity"] != shared["identity"]
        or rec["gaussians"] != shared["gaussians"]
        or rec["parent"] != shared["checkpoint"]
        or rec["ema_parent"] != shared["ema"]
        or rec["prefix_seconds"] != shared["seconds"]
        or rec["feature_calls"] != calls
        or (calls and not 0 <= conflict <= 1)
        or (not calls and conflict is not None)
        or rec["clocks"] != engine.q.p.expected(cfg)
        or not 0 <= rec["prep"] < math.inf
        or not 0 <= rec["finish"] < math.inf
        or not math.isclose(rec["seconds"], rec["blocks"][-1]["cumulative"] + rec["finish"])
    ):
        raise ValueError(f"Invalid training receipt at {folder}")
    prior.prior.check_blocks(rec, engine.START, shared["seconds"] + rec["prep"])
    check_allocation(rec, cfg)
    return previous.completed(folder, rec)


def worker(scene, seed):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = read_json(j.ROOT / "protocol.json")
    reg = read_json(OUT / "registration.json")
    if reg != registration(plan) or sha256(j.ROOT / "protocol.json") != j.PROTOCOL:
        raise ValueError("Worker registration changed")
    job = plan["jobs"][scene]
    if str(torch.cuda.get_device_properties(0).uuid) != job["device"]:
        raise ValueError("Wrong physical GPU")
    parent = previous.OUT / scene / str(seed)
    shared = check_parent(parent)
    root = OUT / scene / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    arms = reg["arms"]
    order = reg["schedule"][scene][str(seed)]
    order = [name for name in order if not status(root / name, shared, arms[name])[1]]
    if not order:
        return

    with TemporaryDirectory(dir=root) as tmp:
        with (OUT / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = previous.engine.runner(Path(tmp), job, scene, "uniform", seed)
            identity = shared["identity"]
            if (
                identity["initial"] != a.s.fingerprint(r.splats)
                or identity["order"] != r.camera_sha
                or identity["band"] != a.g.probe.fitting_band(r)
                or identity["torch"] != str(torch.__version__)
            ):
                raise ValueError("Unmatched initialization, camera schedule, band or runtime")
            a.s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        try:
            h = sha256(OUT / "registration.json")
            cache = None
            for arm in order:
                if status(root / arm, shared, arms[arm])[0] is None:
                    if cache is None:
                        r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                        cache, _ = o.cache_views(r)
                    print("Training", scene, seed, arm, flush=True)
                    engine.train(r, parent, root / arm, shared, arm, arms[arm], h, cache)
            del cache
            metrics = j.scorer()
            for arm in order:
                if not status(root / arm, shared, arms[arm])[1]:
                    print("Evaluating", scene, seed, arm, flush=True)
                    previous.evaluate(r, root / arm, metrics)
        finally:
            r.writer.close()


def check_edits(records, parent, arms):
    for arm, cfg in arms.items():
        if cfg["swap_bp"] == 40:
            ref = "random_swap" if cfg.get("random_parent") else "strong_swap"
            old = read_json(parent / ref / "trained.json")["allocation"]
            current = records[arm][0]["allocation"]
            if any(
                old[k] != current[k]
                for k in ("moved", "donor_sha256", "parent_sha256", "donors", "parents")
            ):
                raise ValueError(f"Wrong 4S split for {arm}")


def summarize(rows, arms):
    result = previous.summarize(rows, arms)
    del result["primary_replicated"]
    result.update(
        primary=engine.PRIMARY,
        fresh_a0=False,
        baseline="4S paired A0",
        primary_passed=engine.PRIMARY in result["strict_all_pairs"],
        primary_png_confirmed=engine.PRIMARY in result["strict_and_png_all_pairs"],
    )
    for arm, counts in result["counts"].items():
        group = [x for x in rows if x["arm"] == arm]
        counts["worst_seconds_left"] = min(x["seconds_left"] for x in group)
        counts["alex_wins"] = sum(x["alex_vs_clip_a0"] < 0 for x in group)
        counts["worst_margin"] = {
            key: min(x[key] * (-1 if key.endswith("lpips_vgg") else 1) for x in group)
            for key in group[0]
            if key.startswith(("vs_native_a0_", "vs_clip_a0_", "png_vs_clip_a0_"))
        }
    return result


def collect(s, seed, arms, views, tables, files):
    root = OUT / s / str(seed)
    parent = previous.OUT / s / str(seed)
    shared = check_parent(parent)
    files.extend(
        [
            parent / "camera_order.json",
            parent / "development_split.json",
            parent / "shared/trained.json",
            parent / "shared/trained.sha256",
        ]
    )
    for name in ("blocks", "telemetry"):
        tables[name].extend(dict(scene=s, seed=seed, arm="shared", **x) for x in shared[name])
    records = {}
    for arm, cfg in {"a0": None, **arms}.items():
        folder = parent / arm if arm == "a0" else root / arm
        _, done = previous.baseline_status(parent) if arm == "a0" else status(folder, shared, cfg)
        if not done:
            raise ValueError(f"Missing scores for {folder}")
        rec = read_json(folder / "completed.json")
        files.extend(
            [*k.evidence_files(folder), folder / "trained.sha256", folder / "complete.sha256"]
        )
        replay = read_json(folder / "replay.json")
        for mode in j.MODES if arm == "a0" else (*j.MODES, "raw_clip"):
            k.check_scores(folder, rec, mode, views)
            if rec["rows"][mode]["gaussians"] != rec["gaussians"]:
                raise ValueError("Wrong population")
            raw = a.stage.csv_rows(j.views(folder, mode, rec["updates"]))
            if not math.isclose(
                mean(float(x["lpips_alex"]) for x in raw),
                rec["rows"][mode]["lpips_alex"],
                abs_tol=1e-7,
            ):
                raise ValueError("AlexNet diagnostic changed")
            if mode == "raw_clip":
                continue
            key = {"scene": s, "seed": seed, "arm": arm, "updates": rec["updates"], "plane": mode}
            scores = k.paired(replay[mode], views, raw)
            tables["views"].extend(dict(**key, **x) for x in replay[mode])
            tables["scenes"].append(
                dict(
                    **key,
                    seconds=rec["seconds"],
                    gaussians=rec["gaussians"],
                    device=rec["identity"]["device"],
                    checkpoint=rec["checkpoint"],
                    peak_bytes=rec["peak_bytes"],
                    views=len(raw),
                    **scores,
                )
            )
            if mode == "clip":
                records[arm] = rec, scores, replay[mode]
        for name in ("blocks", "telemetry"):
            tables[name].extend(dict(scene=s, seed=seed, arm=arm, **x) for x in rec.get(name, []))

    check_edits(records, parent, arms)
    baseline, reference, a0views = records["a0"]
    for arm, cfg in arms.items():
        rec, scores, per_view = records[arm]
        control = cfg["control"]
        ref_rec, _, ref_views = records[control]
        clip = rec["rows"]["clip"]
        ref_clip = ref_rec["rows"]["clip"]
        row = l.compare(s, rec, scores, reference, baseline)
        row = {key: val for key, val in row.items() if not key.startswith("vs_4k_")}
        allocation = rec["allocation"]
        row["active"] = not allocation or allocation["moved"] > 0
        row["passed"] = row["passed"] and row["active"]
        png = {
            "png_vs_clip_a0_" + key: scores["png_" + key] - reference["png_" + key] for key in j.TOL
        }
        row["png_win"] = all(v * (-1 if k.endswith("lpips_vgg") else 1) > 0 for k, v in png.items())
        row["loo_clip_wins"] = leave_one_out(per_view, a0views)
        tables["comparisons"].append(
            dict(
                seed=seed,
                arm=arm,
                **row,
                **png,
                **allocation,
                views=len(per_view),
                control=control,
                feature_calls=rec["feature_calls"],
                gain=cfg["gain"],
                cadence=cfg["cadence"],
                failures=" ".join(
                    key
                    for key, value in {**row, **png}.items()
                    if key.startswith(("vs_native_a0_", "vs_clip_a0_", "png_vs_clip_a0_"))
                    and value * (-1 if key.endswith("lpips_vgg") else 1) <= 0
                )
                + (" speed" if not row["speed_pass"] else "")
                + (" inactive" if not row["active"] else ""),
                conflict_fraction=rec["conflict_fraction"],
                vs_control_seconds=rec["seconds"] - ref_rec["seconds"],
                alex_vs_clip_a0=clip["lpips_alex"] - baseline["rows"]["clip"]["lpips_alex"],
                alex_vs_control=clip["lpips_alex"] - ref_clip["lpips_alex"],
                **{"vs_control_" + key: clip[key] - ref_clip[key] for key in j.TOL},
                **{
                    "ema_minus_raw_" + key: clip[key] - rec["rows"]["raw_clip"][key]
                    for key in j.TOL
                },
            )
        )
        for x, y, b in zip(per_view, ref_views, a0views, strict=True):
            tables["effects"].append(
                dict(
                    scene=s,
                    seed=seed,
                    arm=arm,
                    control=control,
                    view=x["view"],
                    **{
                        target + p + key: x[p + key] - r[p + key]
                        for target, r in (("vs_control_", y), ("vs_clip_a0_", b))
                        for p in ("original_", "png_")
                        for key in j.TOL
                    },
                )
            )
        print(
            s,
            seed,
            arm,
            round(row["speedup"], 3),
            "strict",
            row["passed"],
            "PNG",
            row["png_win"],
            flush=True,
        )


def report():
    arms = read_json(OUT / "registration.json")["arms"]
    tables = {
        key: [] for key in ("comparisons", "scenes", "views", "blocks", "telemetry", "effects")
    }
    files = []
    old = a.stage.csv_rows(previous.OUT / "views.csv")
    for s in A0:
        views = [
            v
            for v in old
            if v["scene"] == s
            and v["arm"] == "strong_swap"
            and v["seed"] == str(SEEDS[0])
            and v["plane"] == "clip"
        ]
        if [v["view"] for v in views] != a.split_for(s)["development"]:
            raise ValueError("Wrong development views")
        for seed in SEEDS:
            collect(s, seed, arms, views, tables, files)
    result = summarize(tables["comparisons"], arms)
    for name, rows in tables.items():
        write_csv(OUT / (name + ".csv"), rows)
    write_json(OUT / "summary.json", result)
    tmp = OUT / "review_4t.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("registration.json", "summary.json", *(n + ".csv" for n in tables)):
            z.write(OUT / name, name)
        for p in files:
            z.write(p, p.relative_to(OUT if p.is_relative_to(OUT) else previous.OUT))
        z.write(j.ROOT / "protocol.json", "protocol.json")
        for name in OLD:
            z.write(previous.OUT / name, "controls/4s/" + name)
        for parent in parents():
            for arm in ("strong_swap", "random_swap"):
                path = parent / arm / "trained.json"
                z.write(path, "controls/4s/" + path.relative_to(previous.OUT).as_posix())
    tmp.replace(OUT / "review_4t.zip")
    print(result, OUT / "review_4t.zip", flush=True)
    return result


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
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4t", [None], cpus)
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
