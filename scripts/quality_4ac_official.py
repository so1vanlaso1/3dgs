"""Frozen full-fitting split. No development checkpoints or per-scene selection."""

import hashlib
import math
import random
import struct
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import quality_4ac_engine as ac
from run_a05_mip360 import read_json, sha256, write_csv, write_json
from run_quality_4ab import a, aa, engine, j, k, m, o, v, x, y

PAPER = {
    "FastGS": (27.56, 0.797, 0.261, 1.93),
    "FastGS-Big": (27.93, 0.820, 0.216, 3.58),
}
HORIZONS = {ac.REFERENCE: "short", ac.LONG: "long"}


def partition(names):
    if len(set(names)) != len(names) or len(names) < 9:
        raise ValueError("Invalid camera manifest")
    return {"train": [n for i, n in enumerate(names) if i % 8], "test": names[::8]}


def sequence(n):
    if n < 1:
        raise ValueError("Empty fitting set")
    epoch = list(range(n))
    rng = random.Random(42 + 104729)
    order = []
    while len(order) < 30000:
        rng.shuffle(epoch)
        order.extend(epoch)
    return order[:30000]


def full_split(r, split):
    # The original runner checks its development manifest at construction.
    # Replace the indices before the first pixel access and rebuild the schedule.
    import numpy as np

    names = list(r.parser.image_names)
    if (
        partition(names) != split
        or r.cfg.seed != 42
        or r.cfg.test_every != 8
        or r.trainset.images is not None
        or r.valset.images is not None
    ):
        raise ValueError("Expected the uncached Mip-NeRF 360 cameras")
    ids = np.arange(len(names))
    r.trainset.indices = ids[ids % 8 != 0]
    r.valset.indices = ids[::8]
    n = len(r.trainset)
    a.configure(n)
    r.order = sequence(n)
    r.camera_sha = order_hash(r.order)
    r.phases = a.s.schedule(r.arm, r.order)[: a.g.FORK]
    r.probe_cameras = (n // 3, 2 * n // 3)
    write_json(r.output / "camera_order.json", r.order)


def order_hash(order):
    return hashlib.sha256(struct.pack("<30000q", *order)).hexdigest()


def manifest(s):
    return partition(
        [v["name"] for v in read_json(y.inputs(s) / "datasets" / f"{s}.json")["views"]]
    )


def chain(winner):
    return [
        "shared",
        "common",
        *(["trunk", HORIZONS[winner]] if winner in HORIZONS else [winner]),
    ]


def validate(folder, parent, identity, reg, h):
    name = folder.name
    rec = m.receipt(folder)
    if rec["identity"] != identity or rec["registration"] != h:
        raise ValueError("Different official initialization or freeze")
    if name == "shared" and parent is None:
        if (
            rec["updates"] != 12000
            or rec["resets"] != [3000, 6000]
            or set(rec["clocks"].values()) != {12000}
            or rec["seconds"] != rec["blocks"][-1]["cumulative"]
            or [r["step"] for r in rec["growth"]] != list(range(600, 12000, 100))
            or rec["growth"][-1]["after"] != rec["gaussians"]
        ):
            raise ValueError("Invalid official prefix")
        y.prior.prior.check_blocks(rec, 0, rec["setup"])
    elif name == "common":
        if (
            rec["config"] != reg["common"]
            or rec["updates"] != 15000
            or rec["start"] != 12000
            or rec["parent"] != parent["checkpoint"]
            or rec["ema_parent"] != parent["ema"]
            or rec["prefix_seconds"] != parent["seconds"]
            or rec["gaussians"] != parent["gaussians"]
            or rec["seconds"] != rec["blocks"][-1]["cumulative"] + rec["finish"]
            or rec["clocks"] != engine.t.q.p.expected(dict(reg["common"], end=15000))
        ):
            raise ValueError("Invalid official common state")
        y.prior.prior.check_blocks(rec, 12000, parent["seconds"] + rec["prep"])
    elif name in reg["variants"]:
        return ac.validate(folder, parent, reg["variants"][name], h)
    else:
        return engine.validate(folder, parent, reg["configs"][name], h)
    if rec["checkpoint"] != sha256(folder / "fork.pt") or rec["ema"] != sha256(
        folder / "ema.pt"
    ):
        raise ValueError("Corrupted official state")
    return rec


def deployment(folder, rec, split):
    info = m.receipt(folder / "policy")
    guard = v.v.groups(len(split["train"]))[1]
    if (
        info["guard"] != guard
        or len(info["scores"]["band"]) != len(guard)
        or info["decision"] != x.decide(info["scores"])
        or info["checkpoint"] != rec["checkpoint"]
        or info["registration"] != rec["registration"]
        or not 0 < info["seconds"] < math.inf
    ):
        raise ValueError("Invalid fitting-only calibration")
    source = info["decision"]["source"]
    return v.u.spec(
        folder,
        rec,
        source,
        v.v.planes(rec["identity"]["band"])[source],
        rec["seconds"] + info["seconds"],
    )


def worker(out, s, job, reg):
    import fcntl

    import torch

    frozen = read_json(out / "freeze.json")
    winner = frozen["winner"]
    if (
        not winner
        or winner not in frozen["arms"]
        or frozen["registration"] != sha256(out / "registration.json")
        or frozen["comparisons"] != sha256(out / "comparisons.csv")
    ):
        raise ValueError("No frozen candidate")
    h = sha256(out / "freeze.json")
    a.stage.A06_ARCHIVE = y.inputs(s)
    root = out / "official" / s
    root.mkdir(exist_ok=True, parents=True)
    split = manifest(s)
    with TemporaryDirectory(dir=root) as tmp:
        with (out / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = a.runner(Path(tmp), job, s, "uniform")
            full_split(r, split)
            tick = perf_counter()
            band = a.g.probe.fitting_band(r)
            setup = perf_counter() - tick
            ident = {
                "scene": s,
                "seed": 42,
                "device": job["device"],
                "order": r.camera_sha,
                "torch": str(torch.__version__),
                "initial": a.s.fingerprint(r.splats),
                "band": band,
                "protocol": "official_1_in_8",
            }
            for name, val in (("split", split), ("identity", ident)):
                p = root / (name + ".json")
                if not p.exists():
                    write_json(p, val)
                if read_json(p) != val:
                    raise ValueError("Changed official setup")
            a.s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        try:
            cache = None
            parent = rec = None
            phases = chain(winner)
            destinations = [
                root / "tail" / "shared" if name == "trunk" else root / name
                for name in phases
            ]
            for idx, (name, folder) in enumerate(
                zip(phases, destinations, strict=True)
            ):
                folder.mkdir(exist_ok=True, parents=True)
                if not (folder / "trained.sha256").exists():
                    if (
                        any(
                            (f / "trained.sha256").exists()
                            for f in destinations[idx + 1 :]
                        )
                        or (root / "score/complete.sha256").exists()
                    ):
                        raise ValueError("Missing official parent")
                    if cache is None:
                        r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                        cache, transfer = o.cache_views(r)
                    if name == "shared":
                        o.prefix(r, root, ident, h, setup, cache, transfer)
                    elif name == "common":
                        # The diagnostic route in 4AA is unused. It cannot change the recipe.
                        aa.engine.train(
                            r,
                            root,
                            folder,
                            rec,
                            "common",
                            reg["common"],
                            h,
                            cache,
                            rec["seconds"] * 2,
                            reg["profiles"],
                        )
                    elif name in reg["variants"]:
                        ac.train(
                            r, parent, folder, rec, reg["variants"][name], h, cache
                        )
                    else:
                        engine.train(
                            r,
                            parent,
                            folder,
                            rec,
                            reg["configs"][folder.name],
                            h,
                            cache,
                        )
                rec = validate(folder, rec, ident, reg, h)
                parent = folder
            del cache
            for opt in r.optimizers.values():
                opt.state.clear()
            r.strategy_state.clear()
            v.load(r, parent, rec)
            policy = parent / "policy"
            if not (policy / "trained.sha256").exists():
                if (root / "score/complete.sha256").exists():
                    raise ValueError("Missing official calibration")
                policy.mkdir(exist_ok=True)
                m.seal(
                    policy,
                    dict(
                        **x.calibration(r, band),
                        registration=h,
                        checkpoint=rec["checkpoint"],
                    ),
                )
            spec = deployment(parent, rec, split)
            if not v.u.evaluated(root / "score", spec):
                v.u.evaluate(r, root / "score", spec, j.scorer())
        finally:
            r.writer.close()


def benchmark(rows):
    if [r["scene"] for r in rows] != list(y.SCENES):
        raise ValueError("Incomplete benchmark")
    metrics = ["png_psnr", "png_ssim", "png_lpips_vgg"]
    avg = {
        key: mean(r[key] for r in rows)
        for key in (*metrics, "seconds", "gaussians", "fps_1080p", "peak_bytes")
    }
    if not all(math.isfinite(v) for v in avg.values()):
        raise ValueError("Nonfinite benchmark")
    result = {}
    for method, ref in PAPER.items():
        delta = {k: avg[k] - v for k, v in zip(metrics, ref[:3], strict=True)}
        result[method] = {
            "delta": delta,
            "quality_dominates": delta["png_psnr"] >= 0
            and delta["png_ssim"] >= 0
            and delta["png_lpips_vgg"] <= 0
            and any(delta.values()),
            "published_4090_minutes": ref[3],
        }
    return {
        "split": "official_test",
        "mean": avg,
        "indoor_mean": {
            k: mean(
                r[k]
                for r in rows
                if r["scene"] in ("room", "kitchen", "counter", "bonsai")
            )
            for k in metrics
        },
        "quality_targets": {
            name: avg["png_psnr"] >= p
            and avg["png_ssim"] >= s
            and avg["png_lpips_vgg"] <= l
            for name, p, s, l in (
                ("initial", 27.65, 0.820, 0.218),
                ("competitive", 27.90, 0.825, 0.210),
                ("stretch", 28.0, 0.830, 0.200),
            )
        },
        "published": result,
        "matched_speed_comparison": False,
    }


def report(out, frozen, reg, files):
    rows = []
    root = out / "official"
    for s in y.SCENES:
        p = root / s
        ident = read_json(p / "identity.json")
        split = manifest(s)
        if (
            read_json(p / "split.json") != split
            or ident["scene"] != s
            or ident["seed"] != 42
            or ident["device"] != reg["devices"][s]
            or ident["protocol"] != "official_1_in_8"
            or ident["order"] != order_hash(sequence(len(split["train"])))
        ):
            raise ValueError("Wrong official training split")
        files.extend([p / "identity.json", p / "split.json"])
        rec = None
        for name in chain(frozen["winner"]):
            parent = p / "tail/shared" if name == "trunk" else p / name
            rec = validate(parent, rec, ident, reg, sha256(out / "freeze.json"))
            files.extend([parent / "trained.json", parent / "trained.sha256"])
        files.extend([parent / "policy/trained.json", parent / "policy/trained.sha256"])
        spec = deployment(parent, rec, split)
        score = p / "score"
        if not v.u.evaluated(score, spec):
            raise ValueError("Missing official evaluation")
        refs = read_json(score / "replay.json")
        if [r["view"] for r in refs] != split["test"]:
            raise ValueError("Wrong test cameras")
        data, metrics, _ = v.read_scores(score, refs)
        files.extend([*k.evidence_files(score), score / "complete.sha256"])
        rows.append(
            dict(
                scene=s,
                arm=frozen["winner"],
                seconds=spec["seconds"],
                gaussians=rec["gaussians"],
                peak_bytes=rec["peak_bytes"],
                fps_1080p=data["rows"]["clip"]["render_fps_1080p"],
                cutoff=spec["arm"],
                views=len(refs),
                **metrics,
            )
        )
    result = benchmark(rows)
    write_csv(root / "scenes.csv", rows)
    write_json(root / "summary.json", result)
    files.extend([root / "scenes.csv", root / "summary.json"])
    return result
