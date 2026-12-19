"""4U. One fixed indoor 4T transfer per GPU, with two checkpoint-only interventions."""

import argparse
import hashlib
import importlib.util
import math
import os
import struct
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import run_quality_4t as t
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
    check_allocation,
    e,
    engine,
    j,
    k,
    l,
    m,
    o,
    prior,
)

OUT = REPO / "results/a07_4u"
SCRIPT = Path(__file__).resolve()
A0 = {
    "room": "db1bb9cb0cbfddddfc404f036e78b17463d71117fac4424d1ce872d4c129329c",
    "kitchen": "ee68dcc93a5cd40b33d32913daebbc15e071275c6475af515accf7ba95920891",
}
T_REG = "a2e32bcd1103968e32f1af24e011ff127cb179712b1ac4be907654529ff570fb"
T_RESULT = "1f259c5389594725bb74407194defa97789eb56f7a6d9eaa323693d8467ef1cd"
J_VIEWS = "af34a3532d12d6f1c80947910626ca75576a99405807bb6ad8ad6326615d2e67"
ARMS = ("gain9", "depth", "refit")


def baseline(s):
    path = j.ROOT / s / "a0/completed.json"
    if sha256(path) != A0[s]:
        raise ValueError(f"Changed seed-42 A0 for {s}")
    return read_json(path)


def registration(plan):
    if (
        sha256(t.OUT / "registration.json") != T_REG
        or sha256(t.OUT / "summary.json") != T_RESULT
        or sha256(j.OUT / "views.csv") != J_VIEWS
    ):
        raise ValueError("Expected original 4T registration/summary and 4J views")
    old = read_json(t.OUT / "registration.json")
    files = [
        SCRIPT,
        SCRIPT.with_name("quality_color_refit.py"),
        *SCRIPT.parent.glob("quality_4[k-u]_*.py"),
        *SCRIPT.parent.glob("run_quality_4[a-t].py"),
        SCRIPT.with_name("score_a06_png.py"),
    ]
    sources = {p.name: sha256(p) for p in sorted(files)}
    if any(sources[name] != h for name, h in old["sources"].items()):
        raise ValueError("Frozen 4T code changed")
    return {
        "stage": "4U",
        "seed": 42,
        "protocol": j.PROTOCOL,
        "baseline": A0,
        "views": J_VIEWS,
        "transfer": T_REG,
        "results": T_RESULT,
        "config": old["arms"]["gain9"],
        "sources": sources,
        "devices": {s: plan["jobs"][s]["device"] for s in A0},
        "runtime": plan["runtime"],
        "arms": list(ARMS),
        "primary": "refit",
        "weights": j.WEIGHTS,
        "gate": "Both scenes individually beat both A0 planes on trainer metrics at >=2x and clipped A0 on all PNG metrics",
        "contribution": "Also improve PSNR over fixed gain9 on trainer and PNG without SSIM or VGG regression on either path, with an active intervention on each scene",
    }


def verify(run):
    path = j.ROOT / "protocol.json"
    plan = read_json(path)
    if sha256(path) != j.PROTOCOL or plan["sources"] != j.quality.data.sources():
        raise ValueError("Changed original quality protocol or sources")
    for s in A0:
        base = baseline(s)
        job = plan["jobs"][s]
        manifest = j.ROOT / "inputs/datasets" / f"{s}.json"
        if sha256(manifest) != job["manifest"] or base["identity"]["device"] != job["device"]:
            raise ValueError(f"Changed manifest or device for {s}")
        if run:
            data = Path(job["data"])
            inputs = read_json(manifest)
            if (
                Path(job["config"]).resolve() != e.CONFIG.resolve()
                or any(sha256(data / "sparse/0" / n) != h for n, h in inputs["prepared"].items())
                or any(sha256(data / "images" / v["name"]) != v["sha256"] for v in inputs["views"])
            ):
                raise ValueError(f"Changed inputs for {s}")
    reg = registration(plan)
    path = OUT / "registration.json"
    if run and not path.exists():
        write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("4U registration changed. Preserve previous results.")
    return plan


def check_shared(root):
    folder = root / "shared"
    rec = m.receipt(folder)
    ident = read_json(j.ROOT / root.name / "a0/completed.json")["identity"]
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
    return rec, seal.exists()


def variants(rec, policy):
    band = rec["identity"]["band"]
    d, c = policy["depth"], policy["color"]
    depth = "depth" if d["near"] != band else "gain9"
    final = "refit" if c["accepted_scale"] else depth
    sec = rec["seconds"]
    return {
        "gain9": ("gain9", band, sec),
        "depth": (depth, d["near"], sec + d["seconds"]),
        "refit": (final, d["near"], sec + d["seconds"] + c["seconds"]),
    }


def read_policy(root, rec):
    import quality_4u_engine as u

    folder = root / "policy"
    policy = m.receipt(folder)
    if (
        policy["checkpoint"] != rec["checkpoint"]
        or policy["registration"] != rec["registration"]
        or policy["sh0"] != sha256(folder / "sh0.pt")
    ):
        raise ValueError("Changed color correction or parent")
    u.validate(policy, len(a.split_for(root.name)["train"]), rec["identity"]["band"])
    return policy


def load_model(r, root, rec):
    import torch

    model = torch.load(root / "gain9/final.pt", map_location="cpu", weights_only=True)
    if (
        model["step"] != rec["updates"] - 1
        or model["near_plane"] != rec["identity"]["band"]
        or len(model["splats"]["means"]) != rec["gaussians"]
    ):
        raise ValueError("Unexpected gain9 endpoint")
    r.cfg.near_plane = model["near_plane"]
    r.cfg.strategy.absgrad = False
    for name, p in r.splats.items():
        p.data = model["splats"][name].to(r.device)
        if not torch.isfinite(p).all():
            raise FloatingPointError(name)


def fit(r, root, rec):
    import quality_4u_engine as u
    import torch

    folder = root / "policy"
    folder.mkdir(exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    depth = u.calibrate(r, o.render)
    r.cfg.near_plane = depth["near"]
    dc, color = u.color.refit(r, o.render)
    torch.save(dc.cpu(), folder / "sh0.pt")
    m.seal(
        folder,
        {
            "checkpoint": rec["checkpoint"],
            "registration": rec["registration"],
            "depth": depth,
            "color": color,
            "sh0": sha256(folder / "sh0.pt"),
            "peak_bytes": torch.cuda.max_memory_allocated(),
        },
    )


def spec(root, rec, name, near, seconds):
    # replay() expects the deployed plane in identity.band for its "clip" path.
    # Keep the original fitting band in the sealed parent, independently of deployment.
    return {
        "arm": name,
        "identity": dict(rec["identity"], band=near),
        "updates": rec["updates"],
        "prefix_seconds": rec["prefix_seconds"],
        "seconds": seconds,
        "checkpoint": rec["checkpoint"],
        "policy": sha256(root / "policy/trained.json"),
        "gaussians": rec["gaussians"],
    }


def evaluated(folder, expected):
    seal = folder / "complete.sha256"
    if not seal.exists():
        return False
    rec = read_json(folder / "completed.json")
    if seal.read_text() != k.seal(folder) or not rec.pop("rows", None) or rec != expected:
        raise ValueError(f"Changed evaluation at {folder}")
    return True


def evaluate(r, folder, rec, metrics):
    import torch

    with torch.no_grad():
        row = a.evaluate(r, folder, "clip", rec["identity"]["band"], rec["updates"], rec["seconds"])
        with TemporaryDirectory(dir=OUT) as tmp:
            rows = j.replay(r, folder, rec, "clip", Path(tmp), metrics)
    write_json(folder / "replay.json", rows)
    write_json(folder / "completed.json", dict(rec, rows={"clip": row}))
    (folder / "complete.sha256").write_text(k.seal(folder))


def missing(root, rec, policy):
    for arm, (source, near, sec) in variants(rec, policy).items():
        if arm != source:
            continue
        expected = spec(root, rec, arm, near, sec)
        if not evaluated(root / "scores" / arm, expected):
            yield arm, expected


def state(root, cfg):
    seals = [(root / path / "trained.sha256").exists() for path in ("shared", "gain9", "policy")]
    if seals != sorted(seals, reverse=True) or (
        not seals[-1] and any(root.glob("scores/*/complete.sha256"))
    ):
        raise ValueError("Missing parent receipt")
    shared = check_shared(root) if seals[0] else None
    rec = status(root / "gain9", shared, cfg)[0] if seals[1] else None
    return shared, rec, read_policy(root, rec) if seals[2] else None


def worker(scene):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = read_json(j.ROOT / "protocol.json")
    reg = read_json(OUT / "registration.json")
    if reg != registration(plan) or sha256(j.ROOT / "protocol.json") != j.PROTOCOL:
        raise ValueError("Worker registration changed")
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong physical GPU")
    root = OUT / scene
    root.mkdir(parents=True, exist_ok=True)
    cfg = reg["config"]
    shared, rec, policy = state(root, cfg)
    if policy and not list(missing(root, rec, policy)):
        return
    with TemporaryDirectory(dir=root) as tmp:
        with (OUT / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = a.runner(Path(tmp), job, scene, "uniform")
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
            if identity != baseline(scene)["identity"]:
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
            h = sha256(OUT / "registration.json")
            if policy is None:
                r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
            if rec is None:
                cache, transfer = o.cache_views(r)
                if shared is None:
                    print("Training shared 12K prefix", scene, flush=True)
                    o.prefix(r, root, identity, h, setup, cache, transfer)
                    shared = check_shared(root)
                print("Training frozen gain9", scene, flush=True)
                engine.train(r, root, root / "gain9", shared, "gain9", cfg, h, cache)
                del cache
                rec = status(root / "gain9", shared, cfg)[0]
            for opt in r.optimizers.values():
                opt.state.clear()
            r.strategy_state.clear()
            load_model(r, root, rec)
            if policy is None:
                print("Fitting depth and color", scene, flush=True)
                fit(r, root, rec)
                policy = read_policy(root, rec)
            metrics = j.scorer()
            for arm, expected in missing(root, rec, policy):
                print("Evaluating", scene, arm, flush=True)
                if arm == "refit":
                    dc = torch.load(
                        root / "policy/sh0.pt", map_location=r.device, weights_only=True
                    )
                    with torch.no_grad():
                        r.splats["sh0"].copy_(dc)
                evaluate(r, root / "scores" / arm, expected, metrics)
        finally:
            r.writer.close()


def compare(s, arm, source, rec, scores, base, reference, fixed, parent):
    row = l.compare(s, rec, scores, reference, base)
    row = {key: value for key, value in row.items() if not key.startswith("vs_4k_")}
    png = {"png_vs_clip_a0_" + key: scores["png_" + key] - reference["png_" + key] for key in j.TOL}

    def signed(key, x):
        return -x if key.endswith("lpips_vgg") else x

    gain = {
        "vs_gain9_" + p + key: scores[p + key] - fixed[p + key]
        for p in ("original_", "png_")
        for key in j.TOL
    }
    active = parent["allocation"]["moved"] > 0
    row["passed"] = row["passed"] and active
    row["png_win"] = all(signed(k, x) > 0 for k, x in png.items())
    confirmed = row["passed"] and row["png_win"]
    improvement = source != "gain9" and all(
        signed(k, x) > 0 if k.endswith("psnr") else signed(k, x) >= 0 for k, x in gain.items()
    )
    return dict(
        arm=arm,
        source=source,
        **row,
        **png,
        **gain,
        confirmed=confirmed,
        improves_fixed=improvement,
        active_split=active,
        near=rec["identity"]["band"],
        alex_vs_clip_a0=rec["rows"]["clip"]["lpips_alex"] - base["rows"]["clip"]["lpips_alex"],
        extra_seconds=rec["seconds"] - parent["seconds"],
    )


def summarize(rows):
    if [(x["scene"], x["arm"]) for x in rows] != [(s, n) for s in A0 for n in ARMS]:
        raise ValueError("Incomplete indoor transfer")

    def both(arm, key):
        return all(x[key] for x in rows if x["arm"] == arm)

    return {
        "development_only": True,
        "seed": 42,
        "primary": "refit",
        "fresh_a0": False,
        "strict_both": [n for n in ARMS if both(n, "passed")],
        "strict_and_png_both": [n for n in ARMS if both(n, "confirmed")],
        "primary_confirmed": both("refit", "confirmed"),
        "contribution_pass": both("refit", "confirmed") and both("refit", "improves_fixed"),
        "color_used_both": all(x["source"] == "refit" for x in rows if x["arm"] == "refit"),
    }


def references(s):
    rows = [
        v
        for v in a.stage.csv_rows(j.OUT / "views.csv")
        if v["scene"] == s and v["arm"] == "a0" and v["plane"] == "clip"
    ]
    if [v["view"] for v in rows] != a.split_for(s)["development"]:
        raise ValueError("Changed development views")
    return rows, {
        p + key: mean(float(v[p + key]) for v in rows)
        for p in ("png_", "trainer_")
        for key in j.TOL
    }


def report():
    cfg = read_json(OUT / "registration.json")["config"]
    tables = {key: [] for key in ("comparisons", "views", "scenes", "effects")}
    files = [OUT / "registration.json"]
    for s in A0:
        root = OUT / s
        _, parent, policy = state(root, cfg)
        if policy is None or list(missing(root, parent, policy)):
            raise ValueError(f"Missing 4U output for {s}")
        base = baseline(s)
        refs, reference = references(s)
        files.extend(root / n for n in ("camera_order.json", "development_split.json"))
        for name in ("shared", "gain9", "policy"):
            files.extend([root / name / "trained.json", root / name / "trained.sha256"])
        results = {}
        for arm, (source, near, sec) in variants(parent, policy).items():
            folder = root / "scores" / source
            rec = read_json(folder / "completed.json")
            k.check_scores(folder, rec, "clip", refs)
            raw = a.stage.csv_rows(j.views(folder, "clip", rec["updates"]))
            clip = rec["rows"]["clip"]
            if clip["gaussians"] != parent["gaussians"] or not math.isclose(
                mean(float(x["lpips_alex"]) for x in raw), clip["lpips_alex"], abs_tol=1e-7
            ):
                raise ValueError("Changed population or AlexNet metric")
            replay = read_json(folder / "replay.json")
            scores = k.paired(replay, refs, raw)
            if arm == source:
                files.extend([*k.evidence_files(folder), folder / "complete.sha256"])
            # Rejected proposals use identical pixels. Still charge all decision work.
            rec = dict(rec, seconds=sec, rows={"clip": dict(clip, training_seconds=sec)})
            results[arm] = scores, replay
            key = {"scene": s, "arm": arm, "source": source, "near": near}
            tables["scenes"].append(
                dict(
                    **key,
                    seconds=sec,
                    gaussians=parent["gaussians"],
                    views=len(raw),
                    alex=clip["lpips_alex"],
                    **scores,
                )
            )
            tables["views"].extend(dict(**key, **v) for v in replay)
            row = compare(s, arm, source, rec, scores, base, reference, results["gain9"][0], parent)
            tables["comparisons"].append(row)
            print(
                s,
                arm,
                "source",
                source,
                "speedup",
                round(row["speedup"], 3),
                "confirmed",
                row["confirmed"],
                flush=True,
            )
            control = {"gain9": "a0", "depth": "gain9", "refit": "depth"}[arm]
            other = refs if control == "a0" else results[control][1]
            for x, y in zip(replay, other, strict=True):
                tables["effects"].append(
                    dict(
                        **key,
                        control=control,
                        view=x["view"],
                        **{
                            p + n: x[p + n] - float(y[p + n])
                            for p in ("original_", "png_")
                            for n in j.TOL
                        },
                    )
                )
    result = summarize(tables["comparisons"])
    for name, rows in tables.items():
        path = OUT / (name + ".csv")
        write_csv(path, rows)
        files.append(path)
    write_json(OUT / "summary.json", result)
    tmp = OUT / "review_4u.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for path in [*files, OUT / "summary.json"]:
            z.write(path, path.relative_to(OUT))
        for s in A0:
            z.write(j.ROOT / s / "a0/completed.json", f"controls/{s}/a0/completed.json")
        z.write(j.ROOT / "protocol.json", "protocol.json")
        z.write(j.OUT / "views.csv", "controls/4j/views.csv")
        for name in ("registration.json", "summary.json"):
            z.write(t.OUT / name, "controls/4t/" + name)
    tmp.replace(OUT / "review_4u.zip")
    print(result, OUT / "review_4u.zip", flush=True)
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
    run_logged(
        [sys.executable, "-u", str(SCRIPT), "--run", "--worker", scene], env, OUT / (scene + ".log")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--worker", choices=A0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    a.stage.A06_ARCHIVE = j.ROOT / "inputs"
    if args.worker:
        if not args.run:
            parser.error("A worker requires --run")
        with lock(OUT / (args.worker + ".lock")):
            worker(args.worker)
        return
    with lock(OUT / ".lock"):
        plan = verify(args.run)
        if args.run:
            cpus = j.quality.cpus()
            args.use_current_python = True
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4u", [None], cpus)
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
