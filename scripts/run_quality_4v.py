"""4V. Compare compute caps and foreground recovery on the original indoor 4U forks."""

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

import quality_4v_engine as v
import run_quality_4u as u
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4u import A0, a, engine, j, k, m, o

OUT = REPO / "results/a07_4v"
SCRIPT = Path(__file__).resolve()
RECEIPTS = "6a0600b8cf1d4041cb744dd564a014d9cd1458b62670a273eef5162e86c7ef66"
ARMS = tuple(f"{t}_{p}" for t in v.TRACKS for p in v.POLICIES)


def prior_files():
    return sorted(
        [u.OUT / "registration.json", u.OUT / "summary.json"]
        + [
            u.OUT / s / n
            for s in A0
            for n in ("shared/trained.json", "gain9/trained.json", "scores/gain9/complete.sha256")
        ]
    )


def receipt_digest():
    return hashlib.sha256(b"".join(path.read_bytes() for path in prior_files())).hexdigest()


def registration(plan):
    if receipt_digest() != RECEIPTS:
        raise ValueError("Expected the reviewed 4U models, scores and clocks")
    prev = read_json(u.OUT / "registration.json")
    if prev != u.registration(plan):
        raise ValueError("Changed 4U protocol")
    schedules = {}
    for s in A0:
        old = m.receipt(u.OUT / s / "gain9")
        limit = v.schedule(old, u.baseline(s)["seconds"] / 2)
        schedules[s] = {**limit, "config": dict(prev["config"], end=limit["end"])}
    return {
        "stage": "4V",
        "seed": 42,
        "protocol": j.PROTOCOL,
        "receipts": RECEIPTS,
        "runtime": plan["runtime"],
        "devices": prev["devices"],
        "sources": {p.name: sha256(p) for p in (SCRIPT, Path(v.__file__))},
        "schedule": schedules,
        "arms": list(ARMS),
        "primary": v.PRIMARY,
        "gate": prev["gate"],
        "contribution": "Also improve trainer and PNG PSNR without SSIM or VGG loss on either path against budget_band on both scenes",
        "filter": "Compare filter vs half on the same EMA, separately from selection and from the 2x gate",
        "shortlist": "Exploratory only. Rank joint passes by weakest PSNR margin, then minimum speedup.",
    }


def history(s):
    parent = u.OUT / s
    shared = u.check_shared(parent)
    old = u.status(parent / "gain9", shared, read_json(u.OUT / "registration.json")["config"])[0]
    if old is None or not u.evaluated(
        parent / "scores/gain9",
        u.spec(parent, old, "gain9", shared["identity"]["band"], old["seconds"]),
    ):
        raise ValueError(f"Missing sealed 4U endpoint for {s}")
    return shared, old


def verify(run):
    if receipt_digest() != RECEIPTS:
        raise ValueError("Keep the original results/a07_4u directory")
    plan = u.verify(run)
    reg = registration(plan)
    for s in A0:
        history(s)
    path = OUT / "registration.json"
    if run and not path.exists():
        write_json(path, reg)
    if read_json(path) != reg:
        raise ValueError("4V registration changed")
    return plan


def endpoint(s, track, schedule):
    if track == "budget" and schedule["reuse"]:
        return u.OUT / s / "gain9"
    return OUT / s / track


def trained(s, track, shared, old, schedule):
    folder = endpoint(s, track, schedule)
    if folder == u.OUT / s / "gain9":
        return old
    if not (folder / "trained.sha256").exists():
        return None
    rec = m.receipt(folder)
    cfg = schedule["config"]
    expected = v.training_parent(shared, track)
    if (
        rec["arm"] != track
        or rec["config"] != cfg
        or rec["registration"] != sha256(OUT / "registration.json")
        or rec["identity"] != expected["identity"]
        or rec["updates"] != cfg["end"]
        or rec["start"] != engine.START
        or rec["checkpoint"] != sha256(folder / "final.pt")
        or rec["parent"] != shared["checkpoint"]
        or rec["ema_parent"] != shared["ema"]
        or rec["prefix_seconds"] != shared["seconds"]
        or rec["gaussians"] != shared["gaussians"]
        or rec["feature_calls"] != engine.calls(cfg)
        or not 0 <= rec["conflict_fraction"] <= 1
        or rec["clocks"] != engine.q.p.expected(cfg)
        or any(not 0 <= rec[x] < math.inf for x in ("prep", "finish"))
        or not math.isclose(rec["seconds"], rec["blocks"][-1]["cumulative"] + rec["finish"])
        or any(
            rec["allocation"][key] != old["allocation"][key]
            for key in ("cap", "parents", "donors", "moved", "parent_sha256", "donor_sha256")
        )
        or not rec["allocation"]["moved"]
    ):
        raise ValueError(f"Changed suffix, split, model or clock at {folder}")
    u.prior.prior.check_blocks(rec, engine.START, shared["seconds"] + rec["prep"])
    u.check_allocation(rec, cfg)
    return rec


def policy_folder(s, track):
    return OUT / s / track / "policy"


def policy(s, track, rec, shared):
    folder = policy_folder(s, track)
    if not (folder / "trained.sha256").exists():
        return None
    info = m.receipt(folder)
    if (
        rec is None
        or info["checkpoint"] != rec["checkpoint"]
        or info["track"] != track
        or info["registration"] != sha256(OUT / "registration.json")
        or info["opacity"] != sha256(folder / "opacity.pt")
    ):
        raise ValueError(f"Invalid policy receipt at {folder}")
    v.validate(info, len(a.split_for(s)["train"]), shared["identity"]["band"], rec["gaussians"])
    return info


def score_folder(s, track, source, schedule):
    if track == "budget" and schedule["reuse"] and source == "band":
        return u.OUT / s / "scores/gain9"
    return OUT / s / track / "scores" / source


def spec(s, track, rec, info, source):
    return {
        "arm": f"{track}_{source}",
        "identity": dict(rec["identity"], band=info["planes"][source]),
        "updates": rec["updates"],
        "prefix_seconds": rec["prefix_seconds"],
        "seconds": rec["seconds"] + v.variants(info)[source][1],
        "checkpoint": rec["checkpoint"],
        "policy": sha256(policy_folder(s, track) / "trained.json"),
        "gaussians": rec["gaussians"],
    }


def sources(info):
    return v.RENDERS if info["changed"] else v.FIXED


def missing(s, track, rec, info, schedule):
    for source in sources(info):
        folder = score_folder(s, track, source, schedule)
        if folder == u.OUT / s / "scores/gain9":
            continue  # history() checks this sealed score.
        item = spec(s, track, rec, info, source)
        if not u.evaluated(folder, item):
            yield source, folder, item


def state(s, schedule, shared, old):
    result = {}
    for track in v.TRACKS:
        rec = trained(s, track, shared, old, schedule)
        info = policy(s, track, rec, shared)
        if info is None and any((OUT / s / track / "scores").glob("*/complete.sha256")):
            raise ValueError("Missing parent of a sealed evaluation")
        result[track] = (rec, info)
    return result


def load(r, folder, rec):
    import torch

    model = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    if (
        model["step"] != rec["updates"] - 1
        or model["near_plane"] != rec["identity"]["band"]
        or set(model["splats"]) != set(r.splats)
    ):
        raise ValueError("Unexpected model")
    r.cfg.near_plane = model["near_plane"]
    r.cfg.strategy.absgrad = False
    with torch.no_grad():
        for name, p in r.splats.items():
            src = model["splats"][name]
            if (
                len(src) != rec["gaussians"]
                or src.shape[1:] != p.shape[1:]
                or src.dtype != p.dtype
                or not torch.isfinite(src).all()
            ):
                raise ValueError(f"Invalid {name}")
            p.data = src.to(r.device)


def fit(r, s, track, rec, shared, cache):
    import torch

    folder = policy_folder(s, track)
    folder.mkdir(exist_ok=True, parents=True)
    torch.cuda.reset_peak_memory_stats()
    corrected, info = v.calibrate(r, cache, shared["identity"]["band"])
    torch.save(corrected.cpu(), folder / "opacity.pt")
    m.seal(
        folder,
        dict(
            **info,
            registration=sha256(OUT / "registration.json"),
            track=track,
            checkpoint=rec["checkpoint"],
            opacity=sha256(folder / "opacity.pt"),
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    return policy(s, track, rec, shared)


def process(r, s, schedule, shared, old, records):
    import torch

    cache = None
    if any(info is None for rec, info in records.values()):
        r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
        # The shared prefix already paid for the exact same cache and its transfer.
        cache, _ = o.cache_views(r)
    for track, (rec, info) in records.items():
        if rec is None:
            print("Continuing from 12K", s, track, "to", schedule["end"], flush=True)
            engine.train(
                r,
                u.OUT / s,
                endpoint(s, track, schedule),
                v.training_parent(shared, track),
                track,
                schedule["config"],
                sha256(OUT / "registration.json"),
                cache,
            )
            records[track] = (trained(s, track, shared, old, schedule), info)
    for opt in r.optimizers.values():
        opt.state.clear()
    r.strategy_state.clear()
    for track, (rec, info) in records.items():
        if info is None:
            print("Fitting visibility", s, track, flush=True)
            load(r, endpoint(s, track, schedule), rec)
            records[track] = (rec, fit(r, s, track, rec, shared, cache))
    del cache
    # Freeze both policies before loading any development scores for this run.
    metrics = j.scorer()
    for track, (rec, info) in records.items():
        todo = list(missing(s, track, rec, info, schedule))
        if not todo:
            continue
        load(r, endpoint(s, track, schedule), rec)
        for source, folder, item in todo:
            print("Evaluating", s, track, source, flush=True)
            if source == "filter":
                # The filter is always last. Restore even if evaluation throws.
                p = r.splats["opacities"]
                new = torch.load(
                    policy_folder(s, track) / "opacity.pt", map_location=r.device, weights_only=True
                )
                if new.shape != p.shape or not torch.isfinite(new).all() or (new > p).any():
                    raise ValueError("Invalid filtered opacity")
                original = p.detach().clone()
                with torch.no_grad():
                    p.copy_(new)
                try:
                    u.evaluate(r, folder, item, metrics)
                finally:
                    with torch.no_grad():
                        p.copy_(original)
            else:
                u.evaluate(r, folder, item, metrics)


def worker(scene):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan = read_json(j.ROOT / "protocol.json")
    reg = read_json(OUT / "registration.json")
    if sha256(j.ROOT / "protocol.json") != j.PROTOCOL or reg != registration(plan):
        raise ValueError("Worker protocol changed")
    job = plan["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong physical GPU")
    root = OUT / scene
    root.mkdir(exist_ok=True, parents=True)
    schedule = reg["schedule"][scene]
    shared, old = history(scene)
    records = state(scene, schedule, shared, old)
    if all(
        info and not list(missing(scene, t, rec, info, schedule))
        for t, (rec, info) in records.items()
    ):
        return
    with TemporaryDirectory(dir=root) as tmp:
        with (OUT / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = a.runner(Path(tmp), job, scene, "uniform")
            identity = {
                "scene": scene,
                "device": device,
                "torch": str(torch.__version__),
                "band": a.g.probe.fitting_band(r),
                "initial": a.s.fingerprint(r.splats),
                "order": r.camera_sha,
                "protocol": j.PROTOCOL,
            }
            if identity != shared["identity"]:
                raise ValueError("Changed GPU, initialization, camera order or depth")
            for name in ("development_split.json", "camera_order.json"):
                if read_json(Path(tmp) / name) != read_json(u.OUT / scene / name):
                    raise ValueError("Changed fitting order or split")
            a.s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        try:
            process(r, scene, schedule, shared, old, records)
        finally:
            r.writer.close()


def read_scores(folder, refs):
    rec = read_json(folder / "completed.json")
    k.check_scores(folder, rec, "clip", refs)
    raw = a.stage.csv_rows(j.views(folder, "clip", rec["updates"]))
    clip = rec["rows"]["clip"]
    if clip["gaussians"] != rec["gaussians"] or not math.isclose(
        mean(float(x["lpips_alex"]) for x in raw), clip["lpips_alex"], abs_tol=1e-7
    ):
        raise ValueError("Changed population or AlexNet score")
    replay = read_json(folder / "replay.json")
    return rec, k.paired(replay, refs, raw), replay


def deltas(scores, control):
    return {p + k: scores[p + k] - control[p + k] for p in ("original_", "png_") for k in j.TOL}


def improves(diff):
    return all(
        x > 0 if k.endswith("psnr") else (x <= 0 if k.endswith("lpips_vgg") else x >= 0)
        for k, x in diff.items()
    )


def shortlist(rows):
    """Select a future replication candidate without giving the primary credit for a search."""
    eligible = []
    for name in ARMS:
        pair = [row for row in rows if row["arm"] == name]
        if all(x["confirmed"] for x in pair):
            eligible.append(
                {
                    "arm": name,
                    "min_db": min(
                        x[k]
                        for x in pair
                        for k in ("vs_native_a0_psnr", "vs_clip_a0_psnr", "png_vs_clip_a0_psnr")
                    ),
                    "min_speedup": min(x["speedup"] for x in pair),
                }
            )
    return sorted(eligible, key=lambda x: (x["min_db"], x["min_speedup"]), reverse=True)


def summarize(rows):
    if [(x["scene"], x["arm"]) for x in rows] != [(s, n) for s in A0 for n in ARMS]:
        raise ValueError("Missing or duplicated indoor trial")

    def both(name, *keys):
        return all(all(x[k] for k in keys) for x in rows if x["arm"] == name)

    return {
        "development_only": True,
        "seed": 42,
        "primary": v.PRIMARY,
        "fresh_a0": False,
        "strict_both": [n for n in ARMS if both(n, "passed")],
        "strict_and_png_both": [n for n in ARMS if both(n, "confirmed")],
        "primary_confirmed": both(v.PRIMARY, "confirmed"),
        "contribution_pass": both(v.PRIMARY, "confirmed", "improves_budget"),
        "exploratory_shortlist": shortlist(rows),
        "filter_beats_half_both": [
            t for t in v.TRACKS if both(t + "_filter", "confirmed", "improves_control")
        ],
        "adaptive_beats_select_both": [
            t for t in v.TRACKS if both(t + "_adaptive", "confirmed", "improves_control")
        ],
        "counts": {
            n: {
                k: sum(x[k] for x in rows if x["arm"] == n)
                for k in ("quality_pass", "speed_pass", "png_win", "confirmed")
            }
            for n in ARMS
        },
    }


def report_scene(s, reg, tables, files):
    schedule = reg["schedule"][s]
    shared, old = history(s)
    records = state(s, schedule, shared, old)
    refs, reference = u.references(s)
    native = [
        x
        for x in a.stage.csv_rows(j.OUT / "views.csv")
        if x["scene"] == s and x["arm"] == "a0" and x["plane"] == "native"
    ]
    if [(x["view"], x["target"]) for x in native] != [(x["view"], x["target"]) for x in refs]:
        raise ValueError("Wrong native A0 correspondence")
    base = u.baseline(s)
    prior = u.OUT / s
    control_folder = prior / "scores/gain9"
    _, fixed, old_views = read_scores(control_folder, refs)
    results = {"gain9": (fixed, old_views)}
    for name in ("camera_order.json", "development_split.json", "policy/trained.json"):
        files.add(prior / name)
    files.update(k.evidence_files(control_folder))
    files.add(j.ROOT / s / "a0/completed.json")
    for track, (rec, info) in records.items():
        if info is None or list(missing(s, track, rec, info, schedule)):
            raise ValueError(f"Incomplete run at {s}/{track}")
        folder = endpoint(s, track, schedule)
        for path in (prior / "shared", prior / "gain9", folder, policy_folder(s, track)):
            files.update([path / "trained.json", path / "trained.sha256"])
        for table in ("blocks", "telemetry"):
            tables[table].extend(dict(scene=s, track=track, **x) for x in rec[table])
        rendered = {}
        for source in sources(info):
            folder = score_folder(s, track, source, schedule)
            files.update([*k.evidence_files(folder), folder / "complete.sha256"])
            rendered[source] = read_scores(folder, refs)
            tables["views"].extend(
                dict(scene=s, track=track, source=source, **x) for x in rendered[source][2]
            )
        for policy_name, (source, extra) in v.variants(info).items():
            arm = track + "_" + policy_name
            item, scores, replay = rendered[source]
            seconds = rec["seconds"] + extra
            clip = dict(item["rows"]["clip"], training_seconds=seconds)
            charged = dict(item, seconds=seconds, rows={"clip": clip})
            key = {
                "scene": s,
                "arm": arm,
                "track": track,
                "source": source,
                "near": item["identity"]["band"],
            }
            tables["scenes"].append(
                dict(
                    **key,
                    seconds=seconds,
                    gaussians=rec["gaussians"],
                    updates=rec["updates"],
                    views=len(replay),
                    alex=clip["lpips_alex"],
                    peak_bytes_upper_bound=max(
                        rec["peak_bytes"], info["peak_bytes"] if extra else 0
                    ),
                    **scores,
                )
            )
            results[arm] = (scores, replay)
            row = u.compare(s, arm, source, charged, scores, base, reference, fixed, rec)
            row.pop("improves_fixed")
            control = {
                "filter": track + "_half",
                "adaptive": track + "_select",
                "select": track + "_band",
            }.get(
                policy_name,
                "budget_" + policy_name
                if track == "recover"
                else ("gain9" if policy_name == "band" else "budget_band"),
            )
            ctrl, other = results[control]
            delta = deltas(scores, ctrl)
            against = deltas(scores, results["budget_band"][0])
            row.update(
                track=track,
                control=control,
                improves_control=improves(delta),
                improves_budget=improves(against),
                train_near=rec["identity"]["band"],
                changed_opacities=info["changed"] if source == "filter" else 0,
                vs_gain9_seconds=seconds - old["seconds"],
                loo_native_psnr_min=min_loo(replay, native),
                **{"vs_control_" + k: x for k, x in delta.items()},
                **{"vs_budget_" + k: x for k, x in against.items()},
                **{
                    "png_vs_native_a0_" + k: scores["png_" + k]
                    - mean(float(x["png_" + k]) for x in native)
                    for k in j.TOL
                },
            )
            tables["comparisons"].append(row)
            for x, y, z in zip(replay, other, native, strict=True):
                tables["effects"].append(
                    dict(
                        **key,
                        control=control,
                        view=x["view"],
                        **deltas(x, y),
                        vs_native_psnr=x["original_psnr"] - float(z["original_psnr"]),
                    )
                )
            print(
                s,
                arm,
                source,
                "speed",
                round(row["speedup"], 3),
                "confirmed",
                row["confirmed"],
                flush=True,
            )


def min_loo(rows, reference):
    d = [
        x["original_psnr"] - float(y["original_psnr"]) for x, y in zip(rows, reference, strict=True)
    ]
    return (math.fsum(d) - max(d)) / (len(d) - 1) if len(d) > 1 else None


def report():
    reg = read_json(OUT / "registration.json")
    tables = {n: [] for n in ("comparisons", "scenes", "views", "effects", "blocks", "telemetry")}
    files = {
        OUT / "registration.json",
        j.ROOT / "protocol.json",
        j.OUT / "views.csv",
        u.t.OUT / "registration.json",
        u.t.OUT / "summary.json",
        *prior_files(),
    }
    for s in A0:
        report_scene(s, reg, tables, files)
    result = summarize(tables["comparisons"])
    for name, rows in tables.items():
        path = OUT / (name + ".csv")
        write_csv(path, rows)
        files.add(path)
    write_json(OUT / "summary.json", result)
    files.add(OUT / "summary.json")
    tmp = OUT / "review_4v.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(files):
            for root, prefix in (
                (OUT, ""),
                (u.OUT, "controls/4u/"),
                (u.t.OUT, "controls/4t/"),
                (j.OUT, "controls/4j/"),
                (j.ROOT, ""),
            ):
                if path.is_relative_to(root):
                    name = prefix + path.relative_to(root).as_posix()
                    if name in z.NameToInfo or path.suffix not in {".json", ".sha256", ".csv"}:
                        raise ValueError(f"Unexpected ZIP entry {name}")
                    z.write(path, name)
                    break
            else:
                raise ValueError(f"Unrecognized source {path}")
    tmp.replace(OUT / "review_4v.zip")
    print(result, OUT / "review_4v.zip", flush=True)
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
            _, env = j.configure_python(args, OUT, sha256(SCRIPT), "a07-4v", [None], cpus)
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
