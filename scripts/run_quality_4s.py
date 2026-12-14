"""4S. Fresh A0 and 4R replication on three paired seeds. Only --run trains."""

import argparse
import importlib.util
import math
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import quality_4s_engine as engine
import run_quality_4r as previous
from quality_4o_engine import bench, e
from quality_4s_engine import SEEDS, START, a, m, o
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4r import A0, check_allocation, j, k, l, prior

OUT = REPO / "results/a07_4s"
SCRIPT = Path(__file__).resolve()
OLD = {
    "registration.json": "b8274de6ffac2e97e45d18815d72ea9e1c03fdb24ddaa40729c71d0d6f4b14c3",
    "summary.json": "1e71b6cc2a7a45a26bce272300e563d39f23e7b3d7a218f6379ddd90069a49be",
    "views.csv": "671c3282718df86124901ba1c1916be8264d5cb096ab14f1ff6c0f641b9b880d",
    "comparisons.csv": "5cb1bf42a208a046ebfdfbbc553a7b2e27d7110f93d7d4a8d6f27cc6b86b14af",
}


def schedule(scene, seed, arms):
    i = SEEDS.index(seed)
    names = list(arms)
    offset = (3 * i) % len(names)
    names = names[offset:] + names[:offset]
    reverse = (scene == "garden") != bool(i % 2)
    return {
        "phases": ["tails", "a0"] if reverse else ["a0", "tails"],
        "tails": names[::-1] if reverse else names,
    }


def registration(plan):
    prior_arms = read_json(previous.OUT / "registration.json")["arms"]
    arms = engine.design(prior_arms["bicycle"])
    if arms != engine.design(prior_arms["garden"]):
        raise ValueError("Use the same policy on both scenes")
    return {
        "stage": "4S",
        "protocol": j.PROTOCOL,
        "previous": OLD,
        "sources": {p.name: sha256(p) for p in (SCRIPT, Path(engine.__file__))},
        "devices": {s: plan["jobs"][s]["device"] for s in A0},
        "runtime": plan["runtime"],
        "seeds": list(SEEDS),
        "schedule": {s: {str(seed): schedule(s, seed, arms) for seed in SEEDS} for s in A0},
        "arms": arms,
        "primary": "strong",
        "weights": j.WEIGHTS,
        "strict": "Same arm beats both fresh 30K A0 planes on all three trainer metrics at >=2x in all six pairs",
        "png": "Also beat clipped fresh A0 on all three PNG metrics in all six pairs",
    }


def verify(run):
    for name, h in OLD.items():
        if sha256(previous.OUT / name) != h:
            raise ValueError(f"Changed 4R evidence at {name}")
    # Recheck prior source and data provenance, never load a seed-42 model.
    plan = previous.verify(False)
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
    reg = registration(plan)
    path = OUT / "registration.json"
    if run and not path.exists():
        write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("4S registration changed. Preserve previous results.")
    return plan


def check_identity(root, ident):
    scene = ident["scene"]
    seed = ident["seed"]
    reg = read_json(OUT / "registration.json")
    split = a.split_for(scene)
    order = engine.order_for(seed, len(split["train"]))
    if (
        root != OUT / scene / str(seed)
        or ident["protocol"] != j.PROTOCOL
        or ident["device"] != reg["devices"][scene]
        or ident["torch"] != reg["runtime"]["torch"]
        or not 0 < ident["band"] < math.inf
        or len(bytes.fromhex(ident["initial"])) != 32
        or read_json(root / "development_split.json") != split
        or read_json(root / "camera_order.json") != order
        or ident["order"] != engine.order_hash(order)
    ):
        raise ValueError(f"Wrong seed, device or camera metadata at {root}")
    return order


def check_shared(root):
    folder = root / "shared"
    rec = m.receipt(folder)
    order = check_identity(root, rec["identity"])
    history = rec["growth"]
    if (
        rec["updates"] != START
        or rec["resets"] != [3000, 6000]
        or rec["registration"] != sha256(OUT / "registration.json")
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
    if rec["blocks"][-1]["cumulative"] != rec["seconds"]:
        raise ValueError("Unexpected prefix time")
    prior.prior.check_blocks(rec, 0, rec["setup"])
    return rec


def baseline_status(root):
    folder = root / "a0"
    seal = folder / "complete.sha256"
    if not (folder / "trained.sha256").exists():
        if seal.exists():
            raise ValueError("Missing A0 training receipt")
        return None, False
    rec = m.receipt(folder)
    check_identity(root, rec["identity"])
    growth = read_json(folder / "growth.json")
    if (
        rec["registration"] != sha256(OUT / "registration.json")
        or rec["arm"] != "a0"
        or rec["updates"] != 30000
        or rec["checkpoint"] != sha256(folder / "final.pt")
        or rec["parent"] is not None
        or rec["prefix_seconds"] != 0
        or not 0 < rec["seconds"] < math.inf
        or [row["step"] for row in growth] != list(range(600, 20001, 100))
        or growth[-1]["after"] != rec["gaussians"]
        or sha256(folder / "growth.json") != rec["growth_sha256"]
    ):
        raise ValueError(f"Wrong fresh baseline at {folder}")
    return completed(folder, rec)


def completed(folder, rec):
    seal = folder / "complete.sha256"
    if seal.exists():
        complete = read_json(folder / "completed.json")
        if seal.read_text() != k.seal(folder) or not complete.pop("rows", None) or complete != rec:
            raise ValueError(f"Changed scores at {folder}")
    return rec, seal.exists()


def status(folder, shared, cfg):
    seal = folder / "complete.sha256"
    if not (folder / "trained.sha256").exists():
        if seal.exists():
            raise ValueError("Missing training receipt")
        return None, False
    rec = m.receipt(folder)
    calls = (cfg["end"] - previous.engine.FEATURE_START) // 2 if cfg["features"] != "off" else 0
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
    return completed(folder, rec)


def evaluate(r, folder, metrics):
    import torch

    rec = m.receipt(folder)
    rec["rows"] = e.evaluate(r, folder, rec)
    model = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    expected = 0.01 if rec["arm"] == "a0" else rec["identity"]["band"]
    if (
        model["step"] != rec["updates"] - 1
        or model["near_plane"] != expected
        or len(model["splats"]["means"]) != rec["gaussians"]
    ):
        raise ValueError("Unexpected endpoint")
    for name, p in r.splats.items():
        p.data = model["splats"][name].to(r.device)
    del model
    replay = {}
    for mode in j.MODES:
        with TemporaryDirectory(dir=OUT) as tmp:
            replay[mode] = j.replay(r, folder, rec, mode, Path(tmp), metrics)
    write_json(folder / "replay.json", replay)
    write_json(folder / "completed.json", rec)
    (folder / "complete.sha256").write_text(k.seal(folder))


def assert_pair(root, identity):
    for path in (root / "a0", root / "shared"):
        if (path / "trained.sha256").exists() and m.receipt(path)["identity"] != identity:
            raise ValueError(f"Unpaired seed, initialization, camera sequence or device at {root}")


def worker(scene, seed, phase):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = read_json(j.ROOT / "protocol.json")
    reg = read_json(OUT / "registration.json")
    if reg != registration(plan) or sha256(j.ROOT / "protocol.json") != j.PROTOCOL:
        raise ValueError("Worker registration changed")
    root = OUT / scene / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong physical GPU")
    arms = reg["arms"]
    order = reg["schedule"][scene][str(seed)]["tails"]
    baseline = phase == "a0"
    if baseline:
        rec, done = baseline_status(root)
        if done:
            assert_pair(root, rec["identity"])
            return
    else:
        shared = None
        if (root / "shared/trained.sha256").exists():
            shared = check_shared(root)
            assert_pair(root, shared["identity"])
            order = [name for name in order if not status(root / name, shared, arms[name])[1]]
            if not order:
                return
        elif any(
            (root / name / seal).exists()
            for name in order
            for seal in ("trained.sha256", "complete.sha256")
        ):
            raise ValueError("Missing shared prefix")

    with TemporaryDirectory(dir=root) as tmp:
        with (OUT / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = engine.runner(Path(tmp), job, scene, "a0" if baseline else "uniform", seed)
            tic = perf_counter()
            band = a.g.probe.fitting_band(r)
            setup = perf_counter() - tic
            identity = {
                "scene": scene,
                "seed": seed,
                "device": device,
                "torch": str(torch.__version__),
                "band": band,
                "initial": a.s.fingerprint(r.splats),
                "order": r.camera_sha,
                "protocol": j.PROTOCOL,
            }
            assert_pair(root, identity)
            for name in ("development_split.json", "camera_order.json"):
                value = read_json(Path(tmp) / name)
                if not (root / name).exists():
                    write_json(root / name, value)
                if read_json(root / name) != value:
                    raise ValueError(f"Changed camera metadata {root / name}")
            check_identity(root, identity)
            a.s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        try:
            h = sha256(OUT / "registration.json")
            if baseline:
                folder = root / "a0"
                if rec is None:
                    folder.mkdir(exist_ok=True)
                    print("Fresh A0", scene, seed, flush=True)
                    r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                    samples = []
                    with o.l.monitor(device, samples):
                        rec = e.train(r, folder, "a0", identity, setup)
                    m.seal(
                        folder,
                        dict(
                            **rec,
                            registration=h,
                            gaussians=len(r.splats["means"]),
                            telemetry=samples,
                            growth_sha256=sha256(folder / "growth.json"),
                        ),
                    )
                baseline_status(root)
                evaluate(r, folder, j.scorer())
                baseline_status(root)
                return

            cache = None
            if shared is None:
                print("Fresh prefix", scene, seed, flush=True)
                r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                cache, transfer = o.cache_views(r)
                o.prefix(r, root, identity, h, setup, cache, transfer)
                shared = check_shared(root)
            for arm in order:
                if status(root / arm, shared, arms[arm])[0] is None:
                    if cache is None:
                        r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                        cache, _ = o.cache_views(r)
                    print("Training", scene, seed, arm, flush=True)
                    engine.train(r, root, root / arm, shared, arm, arms[arm], h, cache)
            del cache
            metrics = j.scorer()
            for arm in order:
                if not status(root / arm, shared, arms[arm])[1]:
                    print("Evaluating", scene, seed, arm, flush=True)
                    evaluate(r, root / arm, metrics)
        finally:
            r.writer.close()


def check_edits(records):
    # All equal-budget arms must use the same donors. Randomize only the parents.
    for plain, strong, random in (
        ("small_swap", "strong_small", "random_small"),
        ("swap", "strong_swap", "random_swap"),
    ):
        x, y, z = [records[name][0]["allocation"] for name in (plain, strong, random)]
        common = ("parents", "donors", "moved", "donor_sha256", "cap")
        if x["parent_sha256"] != y["parent_sha256"] or any(
            x[k] != y[k] or x[k] != z[k] for k in common
        ):
            raise ValueError("Unmatched edits or donors")


def leave_one_out(rows, base):
    diffs = [
        [
            (x["original_" + key] - y["original_" + key]) * (-1 if key == "lpips_vgg" else 1)
            for x, y in zip(rows, base, strict=True)
        ]
        for key in j.TOL
    ]
    return sum(all(sum(v) - v[i] > 0 for v in diffs) for i in range(len(rows)))


def summarize(rows, arms):
    pairs = {(s, seed) for s in A0 for seed in SEEDS}
    if len(rows) != len(pairs) * len(arms) or {(x["arm"], x["scene"], x["seed"]) for x in rows} != {
        (arm, s, i) for s, i in pairs for arm in arms
    }:
        raise ValueError("Missing or duplicate pair")
    out = {
        "development_only": True,
        "fresh_a0": True,
        "seeds": list(SEEDS),
        "primary": "strong",
        "pairs_per_arm": len(pairs),
        "strict_all_pairs": [],
        "strict_and_png_all_pairs": [],
        "counts": {},
    }
    for name in arms:
        group = [x for x in rows if x["arm"] == name]
        counts = {
            k: sum(x[k] for x in group) for k in ("speed_pass", "quality_pass", "passed", "png_win")
        }
        counts["strict_and_png"] = sum(x["passed"] and x["png_win"] for x in group)
        counts["seeds_passing_both_scenes"] = [
            seed for seed in SEEDS if all(x["passed"] for x in group if x["seed"] == seed)
        ]
        out["counts"][name] = counts
        if counts["passed"] == len(pairs):
            out["strict_all_pairs"].append(name)
        if counts["strict_and_png"] == len(pairs):
            out["strict_and_png_all_pairs"].append(name)
    out["primary_replicated"] = "strong" in out["strict_all_pairs"]
    out["primary_png_confirmed"] = "strong" in out["strict_and_png_all_pairs"]
    return out


def collect(s, seed, arms, views, tables, files):
    root = OUT / s / str(seed)
    shared = check_shared(root)
    assert_pair(root, shared["identity"])
    files.extend(
        [
            root / "camera_order.json",
            root / "development_split.json",
            root / "shared/trained.json",
            root / "shared/trained.sha256",
        ]
    )
    for name in ("blocks", "telemetry"):
        tables[name].extend(dict(scene=s, seed=seed, arm="shared", **x) for x in shared[name])
    records = {}
    for arm, cfg in {"a0": None, **arms}.items():
        folder = root / arm
        _, done = baseline_status(root) if arm == "a0" else status(folder, shared, cfg)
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

    check_edits(records)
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
            v for v in old if v["scene"] == s and v["arm"] == "strong" and v["plane"] == "clip"
        ]
        if [v["view"] for v in views] != a.split_for(s)["development"]:
            raise ValueError("Wrong development views")
        for seed in SEEDS:
            collect(s, seed, arms, views, tables, files)
    result = summarize(tables["comparisons"], arms)
    for name, rows in tables.items():
        write_csv(OUT / (name + ".csv"), rows)
    write_json(OUT / "summary.json", result)
    tmp = OUT / "review_4s.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("registration.json", "summary.json", *(n + ".csv" for n in tables)):
            z.write(OUT / name, name)
        for p in files:
            z.write(p, p.relative_to(OUT))
        z.write(j.ROOT / "protocol.json", "protocol.json")
        for name in OLD:
            z.write(previous.OUT / name, "controls/4r/" + name)
    tmp.replace(OUT / "review_4s.zip")
    print(result, OUT / "review_4s.zip", flush=True)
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
        record = read_json(OUT / "registration.json")["schedule"][scene][str(seed)]
        for phase in record["phases"]:
            print("Starting", scene, seed, phase, flush=True)
            run_logged(
                [
                    sys.executable,
                    "-u",
                    str(SCRIPT),
                    "--run",
                    "--seed",
                    str(seed),
                    "--phase",
                    phase,
                    "--worker",
                    scene,
                ],
                env,
                OUT / (scene + ".log"),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", choices=A0, help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=("a0", "tails"), help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, choices=SEEDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if any((args.worker, args.phase, args.seed)) and not all((args.worker, args.phase, args.seed)):
        parser.error("Internal worker requires scene, phase and seed")
    a.stage.A06_ARCHIVE = j.ROOT / "inputs"
    if args.worker:
        if not args.run:
            parser.error("A worker requires --run")
        with lock(OUT / (args.worker + ".lock")):
            worker(args.worker, args.seed, args.phase)
        return
    with lock(OUT / ".lock"):
        plan = verify(args.run)
        if args.run:
            cpus = j.quality.cpus()
            args.use_current_python = True
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4s", [None], cpus)
            env["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache/a07_4s_extensions")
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
