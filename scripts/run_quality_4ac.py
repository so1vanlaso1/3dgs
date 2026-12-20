"""A07 one-command paired search, confirmation and frozen benchmark."""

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
from threading import Lock

import quality_4ac_engine as ac
import quality_4ac_official as official
import run_quality_4ab as ab
import run_quality_4s as seeds
import run_quality_4t as gain
from quality_4ac_engine import LONG, REFERENCE
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4ab import MODES, a, aa, engine, j, k, m, o, v, x, y, z

OUT = REPO / "results/a07_4ac"
SCRIPT = Path(__file__).resolve()
TRANSFER = [(s, 42) for s in ("room", "kitchen", "treehill", "stump")]
REPEATS = [(s, i) for i in (43, 44, 45) for s in ("bicycle", "garden")]
NEW = TRANSFER + REPEATS
NINE = [(s, 42) for s in y.SCENES]
PINS = {
    "registration.json": "24326ed9712862d9db59e1c38aaf64e683b7560e2d3894a7f6eceb16bca097b0",
    "comparisons.csv": "539b074c23502ac549ee6a43669cfef5453ba225b36fc517147e4a8cc74eb32f",
    "summary.json": "0cec366b97173fb6e6cfc2b3f8592132b033b0db149ade1fd9f866471eb135cb",
}
HISTORY = "6aeb39ad38376841067c37d735cf281e1aac753c9103689aafda57cd9f83c82b"


def paths(s, seed):
    if seed != 42:
        return seeds.OUT / s / str(seed), gain.OUT / s / str(seed)
    root = (v.u.OUT if s in y.INDOOR else y.OUT) / s
    return root, root


def evidence():
    for s, i in NEW:
        parent, old = paths(s, i)
        yield parent / "shared/trained.json"
        yield old / "gain9/trained.json"
        if i != 42:
            yield parent / "a0/complete.sha256"


def prefix(s, seed, plan):
    a.stage.A06_ARCHIVE = y.inputs(s)
    parent, old = paths(s, seed)
    if seed != 42:
        rec = seeds.check_shared(parent)
    else:
        rec = (v.u.check_shared if s in y.INDOOR else y.check_shared)(parent)
    previous = read_json(old / "gain9/trained.json")
    if (
        rec["identity"]["device"] != plan["jobs"][s]["device"]
        or rec["identity"].get("seed", 42) != seed
        or rec["identity"]["scene"] != s
        or previous["identity"] != rec["identity"]
        or previous["parent"] != rec["checkpoint"]
        or previous["ema_parent"] != rec["ema"]
        or previous["config"] != plan["config"]
    ):
        raise ValueError(f"Unpaired prefix {s}/{seed}")
    return parent, rec


def baseline(s, seed, files):
    a.stage.A06_ARCHIVE = y.inputs(s)
    if seed != 42 or s == "bonsai":
        root = seeds.OUT / s / str(seed) if seed != 42 else y.OUT / s
        folder = root / "a0"
        base = read_json(folder / "completed.json")
        if (folder / "complete.sha256").read_text() != k.seal(folder):
            raise ValueError(f"Changed A0 {folder}")
        refs = read_json(folder / "replay.json")
        for mode in j.MODES:
            k.check_scores(folder, base, mode, refs[mode])
            k.paired(
                refs[mode], refs["clip"], a.stage.csv_rows(j.views(folder, mode, 30000))
            )
        files.extend([*k.evidence_files(folder), folder / "complete.sha256"])
    else:
        base = y.baseline(s)
        files.append(j.ROOT / s / "a0/completed.json")
        control = a.stage.csv_rows(j.OUT / "views.csv")
        refs = {
            mode: [
                r
                for r in control
                if r["scene"] == s and r["arm"] == "a0" and r["plane"] == mode
            ]
            for mode in j.MODES
        }
    if (
        base["updates"] != 30000
        or base["identity"].get("seed", 42) != seed
        or base["identity"]["scene"] != s
        or any(
            [v["view"] for v in refs[n]] != a.split_for(s)["development"]
            for n in j.MODES
        )
    ):
        raise ValueError(f"Wrong A0 or split {s}/{seed}")
    return base, refs


SCREEN = [("bonsai", 42), ("bicycle", 42)]
CHECK = [("garden", 42), ("flowers", 42)]
OLD = {"short": REFERENCE, "long": LONG}
ARM = {v: k for k, v in OLD.items()}


def verify(run):
    for name, h in PINS.items():
        if sha256(ab.OUT / name) != h:
            raise ValueError(f"Changed 4AB {name}")
    if (
        hashlib.sha256(b"".join(p.read_bytes() for p in evidence())).hexdigest()
        != HISTORY
    ):
        raise ValueError("Changed 4S/4T/4U/4Y training or scoring evidence")
    plan, prev = ab.verify(False)
    reg = {
        "stage": "4AC",
        "primary": REFERENCE,
        "pairs": [list(p) for p in NEW],
        "reuse": list(ab.SCENES),
        "pins": PINS,
        "history": HISTORY,
        "configs": prev["configs"],
        "variants": ac.design(prev["configs"]["short"]),
        "sources": {
            Path(m.__file__).name: sha256(Path(m.__file__))
            for m in (ac, official, engine, aa.engine, seeds.engine)
        },
        "common": plan["config"],
        "profiles": read_json(aa.OUT / "registration.json")["profiles"],
        "runner": sha256(SCRIPT),
        "devices": {s: plan["jobs"][s]["device"] for s in y.SCENES},
        "gate": "Adaptive 21K on all nine seed 42 and six paired repeats. Strict quality, 2x advisory. 23K separate.",
        "screen": [list(p) for p in SCREEN],
        "check": [list(p) for p in CHECK],
        "limit": 2,
    }
    path = OUT / "registration.json"
    if run:
        for s in y.SCENES:
            data = y.inputs(s) / s
            info = read_json(y.inputs(s) / "datasets" / f"{s}.json")
            if any(
                sha256(data / "sparse/0" / n) != h for n, h in info["prepared"].items()
            ) or any(
                sha256(data / "images" / row["name"]) != row["sha256"]
                for row in info["views"]
            ):
                raise ValueError(f"Changed prepared inputs for {s}")
        for s, i in NEW:
            _, rec = prefix(s, i, plan)
            if rec["identity"] != baseline(s, i, [])[0]["identity"]:
                raise ValueError(f"Mismatch with baseline {s}/{i}")
        for s in ab.SCENES:
            ab.common(s, plan)
            historical(s, [])
        if not path.exists():
            write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("Changed 4AC registration")
    return plan, reg


def validate_common(folder, parent, reg, budget):
    rec = m.receipt(folder)
    cfg = reg["common"]
    expected = dict(cfg, end=15000)
    prior = read_json(
        paths(folder.parent.name, parent["identity"].get("seed", 42))[1]
        / "gain9/trained.json"
    )
    if (
        rec["arm"] != "common"
        or rec["config"] != cfg
        or rec["identity"] != parent["identity"]
        or rec["start"] != parent["updates"]
        or rec["start"] != 12000
        or rec["updates"] != 15000
        or rec["registration"] != sha256(OUT / "registration.json")
        or rec["parent"] != parent["checkpoint"]
        or rec["ema_parent"] != parent["ema"]
        or rec["prefix_seconds"] != parent["seconds"]
        or rec["gaussians"] != parent["gaussians"]
        or rec["checkpoint"] != sha256(folder / "fork.pt")
        or rec["ema"] != sha256(folder / "ema.pt")
        or rec["clocks"] != engine.t.q.p.expected(expected)
        or rec["feature_calls"] != engine.t.calls(expected)
        or not 0 <= rec["conflict_fraction"] <= 1
        or not all(0 <= rec[n] < math.inf for n in ("prep", "finish"))
        or rec["seconds"] != rec["blocks"][-1]["cumulative"] + rec["finish"]
        or rec["schedule"] != aa.engine.schedule(rec["blocks"], budget, reg["profiles"])
        or any(
            rec["allocation"][key] != prior["allocation"][key]
            for key in ("moved", "parent_sha256", "donor_sha256")
        )
    ):
        raise ValueError(f"Invalid 15K fork {folder}")
    seeds.check_allocation(rec, cfg)
    y.prior.prior.check_blocks(rec, 12000, parent["seconds"] + rec["prep"])
    return rec


def root_for(s, i):
    return OUT / "development" / str(i) / s


def common(s, i, plan, reg):
    if i == 42 and s in ab.SCENES:
        return ab.common(s, plan)
    _, shared = prefix(s, i, plan)
    folder = root_for(s, i) / "common"
    return folder, validate_common(
        folder, shared, reg, baseline(s, i, [])[0]["seconds"] / 2
    )


def worker(s, i, arm):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan, reg = verify(False)
    job = plan["jobs"][s]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong GPU")
    if arm == "official":
        return official.worker(OUT, s, job, reg)
    h = sha256(OUT / "registration.json")
    base, _ = baseline(s, i, [])
    budget = base["seconds"] / 2
    root = root_for(s, i)
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=True)
    if arm == "common":
        parent, shared = prefix(s, i, plan)
    else:
        parent, shared = common(s, i, plan, reg)
    if arm in engine.ENDS:
        parent = root / "shared"
        shared = engine.validate(parent, shared, reg["configs"]["shared"], h)
    if shared["identity"] != base["identity"]:
        raise ValueError("Unpaired A0")

    def validate():
        if arm == "common":
            return validate_common(folder, shared, reg, budget)
        if arm in reg["variants"]:
            return ac.validate(folder, shared, reg["variants"][arm], h)
        return engine.validate(folder, shared, reg["configs"][arm], h)

    rec = validate() if (folder / "trained.sha256").exists() else None
    if rec and arm in ("common", "shared"):
        return
    if (folder / "policy/trained.sha256").exists():
        if not rec:
            raise ValueError("Missing trained parent")
        z.policy(folder, rec)
        if not y.missing(folder, rec):
            return
    elif any(folder.glob("scores/*/complete.sha256")):
        raise ValueError("Missing deployment measurements")
    with TemporaryDirectory(dir=folder) as tmp:
        with (OUT / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = (
                a.runner(Path(tmp), job, s, "uniform")
                if i == 42
                else seeds.engine.runner(Path(tmp), job, s, "uniform", i)
            )
            band = a.g.probe.fitting_band(r)
            identity = {
                "scene": s,
                "device": device,
                "torch": str(torch.__version__),
                "band": band,
                "initial": a.s.fingerprint(r.splats),
                "order": r.camera_sha,
                "protocol": j.PROTOCOL,
            }
            if i != 42:
                identity["seed"] = i
            if identity != shared["identity"] or read_json(
                Path(tmp) / "development_split.json"
            ) != a.split_for(s):
                raise ValueError("Changed initialization, camera order or split")
            a.s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        try:
            if rec is None:
                r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                cache, _ = o.cache_views(r)
                if arm == "common":
                    aa.engine.train(
                        r,
                        parent,
                        folder,
                        shared,
                        arm,
                        reg["common"],
                        h,
                        cache,
                        budget,
                        reg["profiles"],
                    )
                elif arm in reg["variants"]:
                    ac.train(r, parent, folder, shared, reg["variants"][arm], h, cache)
                else:
                    engine.train(
                        r, parent, folder, shared, reg["configs"][arm], h, cache
                    )
                del cache
                rec = validate()
                if arm in ("common", "shared"):
                    return
            for opt in r.optimizers.values():
                opt.state.clear()
            r.strategy_state.clear()
            v.load(r, folder, rec)
            policy = folder / "policy"
            if not (policy / "trained.sha256").exists():
                policy.mkdir(exist_ok=True)
                m.seal(
                    policy,
                    dict(
                        **x.calibration(r, band),
                        registration=h,
                        checkpoint=rec["checkpoint"],
                    ),
                )
            print(z.policy(folder, rec)["decision"], flush=True)
            metrics = j.scorer()
            for n in y.missing(folder, rec):
                v.u.evaluate(r, folder / "scores" / n, y.spec(folder, rec, n), metrics)
        finally:
            r.writer.close()


def collect(folder, rec, base, refs, files, prior_calls, prior, arm):
    if base["identity"] != rec["identity"]:
        raise ValueError("Unmatched control")
    results = aa.measurements(folder, rec, refs, base["seconds"], files)
    rows = []
    for mode in MODES:
        row = results[mode]
        rows.append(
            dict(
                row,
                arm=arm,
                seed=rec["identity"].get("seed", 42),
                updates=rec["updates"],
                gaussians=rec["gaussians"],
                peak_bytes=rec["peak_bytes"],
                feature_calls=prior_calls + rec["feature_calls"],
                crop_updates=rec.get("crop_updates", 0),
                edits=sum(rec.get("edits", [])),
                feature_gpu_ms=(rec.get("router") or {}).get("feature_ms"),
                randomized_pairs=(rec.get("router") or {}).get("randomized"),
                **{
                    f"sample_{key}_ms": val
                    for key, val in rec.get("profile_ms", {}).items()
                },
                conflict=rec["conflict_fraction"],
                quality_misses=" ".join(ab.quality_misses(row)),
                speed_target_met=row["speedup"] >= 2,
                max_tail_processes=max(
                    (
                        int(v["compute_processes"])
                        for b in [prior, rec]
                        for v in b["telemetry"]
                        if str(v.get("compute_processes", "")).isdigit()
                    ),
                    default=None,
                ),
            )
        )
    return rows


def historical(s, files):
    base, refs = baseline(s, 42, files)
    pinned = {
        (r["arm"], r["policy"]): r
        for r in a.stage.csv_rows(ab.OUT / "comparisons.csv")
        if r["scene"] == s
    }
    common_folder = aa.OUT / s / "common"
    trunk = ab.OUT / s / "shared"
    for p in (common_folder, trunk):
        files.extend([p / "trained.json", p / "trained.sha256"])
    source = m.receipt(trunk)
    calls = m.receipt(common_folder)["feature_calls"] + source["feature_calls"]
    rows = []
    for arm, key in OLD.items():
        folder = ab.OUT / s / arm
        rec = m.receipt(folder)
        if (
            rec["parent"] != source["checkpoint"]
            or rec["registration"] != PINS["registration.json"]
        ):
            raise ValueError("Unmatched historical arm")
        for row in collect(folder, rec, base, refs, files, calls, source, key):
            saved = pinned[arm, row["policy"]]
            for field, val in row.items():
                if field == "arm" or field not in saved:
                    continue
                old = saved[field]
                if isinstance(val, float):
                    if not math.isclose(float(old), val, abs_tol=1e-12, rel_tol=0):
                        raise ValueError(f"Changed 4AB {s} {field}")
                elif str(val) != old:
                    raise ValueError(f"Changed 4AB {s} {field}")
            rows.append(row)
    return rows


def endpoint(s, i, arm, plan, reg, files):
    base, refs = baseline(s, i, files)
    root = root_for(s, i)
    folder = root / arm
    parent, shared = common(s, i, plan, reg)
    h = sha256(OUT / "registration.json")
    calls = shared["feature_calls"]
    files.extend([parent / "trained.json", parent / "trained.sha256"])
    if arm in engine.ENDS:
        shared = engine.validate(root / "shared", shared, reg["configs"]["shared"], h)
        files.extend([root / "shared/trained.json", root / "shared/trained.sha256"])
        calls += shared["feature_calls"]
        rec = engine.validate(folder, shared, reg["configs"][arm], h)
    else:
        rec = ac.validate(folder, shared, reg["variants"][arm], h)
    return collect(folder, rec, base, refs, files, calls, shared, OLD.get(arm, arm))


def group(rows, arm, pairs):
    out = [
        r
        for r in rows
        if r["arm"] == arm
        and r["policy"] == "adaptive"
        and (r["scene"], r["seed"]) in pairs
    ]
    if sorted((r["scene"], r["seed"]) for r in out) != sorted(pairs):
        raise ValueError(f"Missing or repeated paired evidence for {arm}")
    return sorted(out, key=lambda r: (r["scene"], r["seed"]))


def compare(rows, arm, pairs, reference=REFERENCE):
    data = group(rows, arm, pairs)
    ctrl = group(rows, reference, pairs)
    keys = (*x.METRICS, "seconds")
    changes = {
        k: mean(r[k] - b[k] for r, b in zip(data, ctrl, strict=True)) for k in keys
    }
    ratio = sum(r["seconds"] for r in data) / sum(r["seconds"] for r in ctrl)
    valid = all(r["quality_pass"] for r in data)
    # Comparisons against A0 are strict. Small practical tolerances below
    # apply only to incremental gains over the 21K candidate.
    protected = all(
        changes[p + "psnr"] >= -0.02
        and changes[p + "ssim"] >= -0.0003
        and changes[p + "lpips_vgg"] <= 0.0005
        for p in ("original_", "png_")
    )
    quality = changes["png_psnr"] >= 0.10 or changes["png_lpips_vgg"] <= -0.003
    busy = any((r.get("max_tail_processes") or 0) > 1 for r in data + ctrl)
    return dict(
        arm=arm,
        reference=reference,
        count=len(data),
        all_pass=valid,
        misses=[
            f"{r['scene']}/{r['seed']} {r['quality_misses']}"
            for r in data
            if not r["quality_pass"]
        ],
        joint_wins=sum(r["passed"] for r in data),
        speedup=sum(r["a0_seconds"] for r in data) / sum(r["seconds"] for r in data),
        protected=protected,
        sampled_contention=busy,
        time_ratio=ratio,
        changes=changes,
        breakthrough=valid
        and not busy
        and protected
        and (ratio <= 0.9 or (quality and ratio <= 1.01)),
        **{k: mean(r[k] for r in data) for k in keys},
    )


def shortlist(rows, names, pairs, limit):
    rank = [compare(rows, n, pairs) for n in names]

    # One quality lane and one efficiency lane. Preserve the global recipe.
    def utility(r):
        d = r["changes"]
        return d["png_psnr"] / 0.10 + d["png_ssim"] / 0.002 - d["png_lpips_vgg"] / 0.003

    eligible = [r for r in rank if r["all_pass"]]
    picks = []
    for key in (
        lambda r: (r["breakthrough"], utility(r), -r["time_ratio"]),
        lambda r: (r["breakthrough"], r["protected"], -r["time_ratio"], utility(r)),
    ):
        if not eligible or len(picks) >= limit:
            break
        best = max(eligible, key=key)
        picks.append(best["arm"])
        eligible.remove(best)
    return picks, rank


def choose(rows, candidates):
    # Nine scenes receive equal weight. Seed checks are a separate veto.
    eligible = []
    for arm in candidates:
        main = compare(rows, arm, NINE)
        replicated = compare(rows, arm, REPEATS)
        if main["all_pass"] and replicated["all_pass"]:
            eligible.append((arm, main, replicated))
    if not eligible:
        return None
    for arm, main, repeat in eligible:
        if main["breakthrough"] and repeat["protected"]:
            return arm
    if any(n == REFERENCE for n, _, _ in eligible):
        return REFERENCE
    return eligible[0][0]


def contrasts(rows):
    """Prespecified alternatives for each mechanism on the same screening pair."""
    controls = {
        "C1_dual": "C0_standard",
        "C2_standard_rms": "C0_standard",
        REFERENCE: "C1_dual",
        "C4_rgb": REFERENCE,
        "C5_sparse": REFERENCE,
        "random": "C5_sparse",
        "error": "random",
        "structure": "random",
        "progress": "error",
        "uplift": "progress",
        "cost": "uplift",
        "conflict": "cost",
        "recovery": "conflict",
        "budget": "recovery",
        "grow": REFERENCE,
        "grow_gated": "grow",
        "grow_recovery": "grow_gated",
        "detail": REFERENCE,
        "crop": REFERENCE,
        "sh4": REFERENCE,
        "combined": "recovery",
    }
    return [compare(rows, arm, SCREEN, ctrl) for arm, ctrl in controls.items()]


def save_once(path, value, run):
    if run and not path.exists():
        write_json(path, value)
    if read_json(path) != value:
        raise ValueError(f"Decision changed at {path}")
    return value


def package(files):
    tmp = OUT / "review_4ac.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(set(files)):
            name = (
                p.relative_to(OUT)
                if p.is_relative_to(OUT)
                else Path("controls") / p.relative_to(REPO / "results")
            )
            if (
                p.suffix not in (".json", ".csv", ".sha256")
                or name.as_posix() in archive.NameToInfo
            ):
                raise ValueError(name)
            archive.write(p, name.as_posix())
    tmp.replace(OUT / "review_4ac.zip")


def campaign(plan, reg, lanes, run, include_official):
    files = [
        OUT / "registration.json",
        j.OUT / "views.csv",
        *[ab.OUT / n for n in PINS],
        *evidence(),
    ]
    for s, i in NEW:
        p, _ = paths(s, i)
        files.extend([p / "development_split.json", p / "shared/trained.sha256"])
    rows = [r for s in ab.SCENES for r in historical(s, files)]
    mutex = Lock()
    order = []

    def launch(s, i, arm):
        print(f"Starting {s}/{i}/{arm}", flush=True)
        run_logged(
            [
                sys.executable,
                "-u",
                str(SCRIPT),
                "--run",
                "--worker",
                s,
                "--seed",
                str(i),
                "--arm",
                arm,
            ],
            lanes[s],
            OUT / f"{s}_{i}_{arm}.log",
        )

    def task(job):
        s, i, arm = job
        root = root_for(s, i)
        if run and (
            not (root / arm / "policy/trained.sha256").exists()
            or any(
                not (root / arm / "scores" / n / "complete.sha256").exists()
                for n in x.OPTIONS
            )
        ):
            launch(s, i, arm)
        with mutex:
            batch = endpoint(s, i, arm, plan, reg, files)
            rows.extend(batch)
            write_csv(OUT / "progress.csv", rows)
            r = batch[0]
            print(
                f"{s}/{i}/{arm}  {r['png_psnr']:.4f} dB  SSIM {r['png_ssim']:.5f}  LPIPS {r['png_lpips_vgg']:.5f}  {r['speedup']:.3f}x",
                r["quality_misses"] or "quality passed",
                flush=True,
            )

    def execute(jobs, final=False):
        if not jobs:
            return
        if not final:
            if len(set(order + jobs)) != len(order) + len(jobs):
                raise ValueError("Repeated endpoint")
            order.extend(jobs)

        def lane(queue):
            for s, i, arm in queue:
                if final:
                    if run:
                        launch(s, i, "official")
                    continue
                if run and arm == "short":
                    for step in ("common", "shared"):
                        folder = root_for(s, i)
                        if not (folder / step / "trained.sha256").exists():
                            if (
                                folder
                                / ("shared" if step == "common" else "short")
                                / "trained.sha256"
                            ).exists():
                                raise ValueError(f"Lost {step} receipt")
                            launch(s, i, step)
                task((s, i, arm))

        queues = {}
        for job in jobs:
            queues.setdefault(reg["devices"][job[0]], []).append(job)
        if not run:
            lane(jobs)
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lane, queues.values()))

    def decision(name, value):
        path = OUT / (name + ".json")
        files.append(path)
        return save_once(path, value, run)

    variants = list(reg["variants"])
    # Screen on both devices. Reverse execution order to limit thermal/order bias.
    jobs = [(*p, "short") for p in TRANSFER] + [(*p, "long") for p in TRANSFER]
    jobs.extend(
        (*p, n)
        for k, p in enumerate(SCREEN)
        for n in (variants if k == 0 else reversed(variants))
    )
    jobs.extend((*p, n) for p in CHECK for n in ac.SIMPLE if n != REFERENCE)
    jobs.extend((*p, "short") for p in REPEATS)
    execute(jobs)
    selected, rank = shortlist(rows, variants, SCREEN, reg["limit"])
    decision("screen", {"advance": selected, "metrics": rank})
    execute([(*p, n) for n in selected if n not in ac.SIMPLE for p in CHECK])
    eligible, confirmation = shortlist(rows, selected, SCREEN + CHECK, reg["limit"])
    decision("confirmation", {"advance": eligible, "metrics": confirmation})
    execute([(*p, n) for n in eligible for p in NINE if p not in SCREEN + CHECK])
    complete = [REFERENCE, *eligible, LONG]
    primary_ok = (
        compare(rows, REFERENCE, NINE)["all_pass"]
        and compare(rows, REFERENCE, REPEATS)["all_pass"]
    )
    repeats = [
        n
        for n in eligible
        if compare(rows, n, NINE)["breakthrough" if primary_ok else "all_pass"]
    ]
    # Pay for 23K repeat tails only if needed as a fallback.
    if compare(rows, LONG, NINE)["all_pass"] and not primary_ok:
        repeats.append(LONG)
    execute([(*p, ARM.get(n, n)) for n in repeats for p in REPEATS])
    confirmed = [REFERENCE, *repeats]
    winner = choose(rows, confirmed)
    rows.sort(key=lambda r: (r["arm"], r["scene"], r["seed"], r["policy"]))
    write_csv(OUT / "comparisons.csv", rows)
    files.append(OUT / "comparisons.csv")
    frozen = decision(
        "freeze",
        {
            "winner": winner,
            "registration": sha256(OUT / "registration.json"),
            "comparisons": sha256(OUT / "comparisons.csv"),
            "arms": confirmed,
        },
    )
    answer = {
        "stage": "4AC",
        "winner": winner,
        "nine": [compare(rows, n, NINE) for n in complete],
        "repeats": [compare(rows, n, REPEATS) for n in confirmed],
        "development_endpoints": len(rows) // len(MODES),
        "new_endpoints": len(order),
        "new_updates": 70000
        + sum(
            2000 if arm == "short" else 4000 if arm == "long" else 6000
            for _, _, arm in order
        ),
        "mechanism": [compare(rows, n, SCREEN + CHECK) for n in ac.SIMPLE],
        "contrasts": contrasts(rows),
        "screen": rank,
        "confirmation": confirmation,
        "official": None,
        "adaptive_vs_sparse": [
            compare(rows, n, SCREEN, "C5_sparse") for n in ac.POLICIES
        ],
    }

    def publish():
        leaderboard = []
        for scope in (
            "screen",
            "confirmation",
            "nine",
            "repeats",
            "mechanism",
            "contrasts",
            "adaptive_vs_sparse",
        ):
            for metrics in answer[scope]:
                flat = dict(metrics)
                flat.update({"delta_" + k: v for k, v in flat.pop("changes").items()})
                flat["misses"] = " | ".join(flat["misses"])
                leaderboard.append(dict(scope=scope, **flat))
        write_csv(OUT / "leaderboard.csv", leaderboard)
        write_json(OUT / "summary.json", answer)
        package(
            [
                *files,
                OUT / "leaderboard.csv",
                OUT / "summary.json",
                OUT / "screen.json",
                OUT / "confirmation.json",
            ]
        )

    publish()
    print("Frozen choice", winner, flush=True)
    if winner and (
        (run and include_official) or (OUT / "official/summary.json").exists()
    ):
        if run and include_official:
            execute([(*p, "official") for p in NINE], True)
        answer["official"] = official.report(OUT, frozen, reg, files)
        print("Official nine-scene means", answer["official"]["mean"], flush=True)
        print(
            "Published quality comparisons", answer["official"]["published"], flush=True
        )
        publish()
    print(OUT / "review_4ac.zip", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument(
        "--development-only",
        action="store_true",
        help="Stop before the frozen official run",
    )
    parser.add_argument("--worker", choices=y.SCENES, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42, help=argparse.SUPPRESS)
    parser.add_argument("--arm", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker or args.arm:
        if not (args.run and args.worker and args.arm):
            parser.error("Invalid worker")
        with lock(OUT / (args.worker + ".lock")):
            worker(args.worker, args.seed, args.arm)
        return
    lanes = {}
    with lock(OUT / ".lock"):
        plan, reg = verify(args.run)
        if args.run:
            cpus = j.quality.cpus()
            args.use_current_python = True
            _, env = j.configure_python(
                args, OUT, sha256(SCRIPT), "a07-4ac", [None], cpus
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

            for scenes, lane in j.assign(plan["jobs"], devices, env, cpus):
                lanes.update(dict.fromkeys(scenes, lane))
        campaign(plan, reg, lanes, args.run, not args.development_only)


if __name__ == "__main__":
    main()
