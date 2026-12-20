"""4AD. Paired structural repair, confirmation and frozen full-split benchmark."""

import argparse
import hashlib
import importlib.util
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import quality_4ad_engine as ad
import run_quality_4ac as ac
from run_a05_mip360 import (
    REPO,
    lock,
    read_json,
    run_logged,
    sha256,
    write_csv,
    write_json,
)
from run_quality_4ac import (
    LONG,
    NINE,
    REFERENCE,
    REPEATS,
    a,
    aa,
    ab,
    engine,
    j,
    k,
    m,
    o,
    official,
    seeds,
    v,
    x,
    y,
    z,
)

OUT = REPO / "results/a07_4ad"
SCRIPT = Path(__file__).resolve()
PAIRS = NINE + REPEATS
SCREEN = [("bicycle", 44), ("flowers", 42)]
CHECK = [("bicycle", 42), ("garden", 44), ("bonsai", 42)]
PINS = {
    "registration.json": "f8b06dce651d96f8b92251acb44c16b242920f2d3896df8b8bc7ab474e40d810",
    "summary.json": "8207e8685f1ced93c765c6c02658c180fcd9c5eaa0531423f2c5371f85ae2ff0",
    "comparisons.csv": "d0d673e001b3c77d5e7e019064249f601c97083e645956be6117a92c4d17f1fa",
    "freeze.json": "38b6dcd93ca8ddedbbd72164aa64be55f580b115302613c29de5222589fff0a4",
}
FORKS = "4c2f7def42220f71828853b5ef1a0d6f56e5b56d5e726193218d8bf77d7ddbe1"
CONTROLS = "1ecc0620415783d24b5006219b6b1f98e15684067721eeb04334540355b94fc8"


def forks(s, i):
    if i == 42 and s in ab.SCENES:
        return aa.OUT / s / "common", ab.OUT / s / "shared"
    root = ac.root_for(s, i)
    return root / "common", root / "shared"


def digest(paths):
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def control_files():
    paths = [j.OUT / "views.csv"]
    for s, i in PAIRS:
        if i != 42 or s == "bonsai":
            p = (seeds.OUT / s / str(i) if i != 42 else y.OUT / s) / "a0"
            paths.extend([p / "completed.json", p / "replay.json"])
        else:
            paths.append(j.ROOT / s / "a0/completed.json")
    return sorted(paths)


def parent(s, i, start, tensors=False):
    folder = forks(s, i)[{15000: 0, 19000: 1}[start]]
    rec = m.receipt(folder)
    if (
        rec["updates"] != start
        or rec["identity"]["scene"] != s
        or rec["identity"].get("seed", 42) != i
    ):
        raise ValueError(f"Wrong parent {folder}")
    if tensors:
        for file, field in (("fork.pt", "checkpoint"), ("ema.pt", "ema")):
            if sha256(folder / file) != rec[field]:
                raise ValueError(f"Changed parent {folder / file}")
    return folder, rec


def verify(run):
    for name, h in PINS.items():
        if sha256(ac.OUT / name) != h:
            raise ValueError(f"Changed 4AC {name}")
    plan, prev = ac.verify(False)
    if (
        digest(p / "trained.json" for s, i in sorted(PAIRS) for p in forks(s, i))
        != FORKS
        or digest(control_files()) != CONTROLS
    ):
        raise ValueError("Changed fitting forks or A0")
    reg = {
        "stage": "4AD",
        "sources": {
            SCRIPT.name: sha256(SCRIPT),
            Path(ad.__file__).name: sha256(Path(ad.__file__)),
        },
        "pins": PINS,
        "forks": FORKS,
        "controls": CONTROLS,
        "configs": prev["configs"],
        "profiles": prev["profiles"],
        "common": prev["common"],
        "devices": prev["devices"],
        "variants": ad.design(prev["configs"]["short"]),
        "screen": list(map(list, SCREEN)),
        "check": list(map(list, CHECK)),
        "limit": 4,
        "finalists": 2,
        "gate": "All nine strict margins on all 15 pairs. 2x advisory. Freeze one recipe before official scoring.",
    }
    if run:
        for s, _ in NINE:
            data = y.inputs(s) / s
            info = read_json(y.inputs(s) / "datasets" / f"{s}.json")
            if any(
                sha256(data / "sparse/0" / n) != h for n, h in info["prepared"].items()
            ) or any(
                sha256(data / "images" / row["name"]) != row["sha256"]
                for row in info["views"]
            ):
                raise ValueError(f"Changed prepared data for {s}")
        for s, i in PAIRS:
            base, _ = ac.baseline(s, i, [])
            _, common = parent(s, i, 15000, True)
            _, trunk = parent(s, i, 19000, True)
            if not (
                base["identity"] == common["identity"] == trunk["identity"]
                and trunk["parent"] == common["checkpoint"]
                and trunk["ema_parent"] == common["ema"]
                and trunk["config"] == reg["configs"]["shared"]
            ):
                raise ValueError("Unpaired 4AC fork")
    ac.save_once(OUT / "registration.json", reg, run)
    return plan, reg


def development(s, i, arm):
    return OUT / "development" / str(i) / s / arm


def frozen_choice(reg):
    freeze = read_json(OUT / "freeze.json")
    n = freeze["winner"]
    if (
        n not in reg["variants"]
        or n not in freeze["arms"]
        or sha256(OUT / "registration.json") != freeze["registration"]
        or sha256(OUT / "comparisons.csv") != freeze["comparisons"]
    ):
        raise ValueError("Missing or changed development winner")
    return n


def official_chain(root, cfg, name):
    phases = [root / "shared", root / "common"]
    if cfg["start"] == 19000:
        phases.append(root / "tail/shared")
    return [*phases, root / name]


def official_state(root, reg, name, ident, h, files, r=None, setup=None):
    cfg = reg["variants"][name]
    steps = official_chain(root, cfg, name)
    prior = rec = cache = None
    for idx, folder in enumerate(steps):
        if r is not None and not (folder / "trained.sha256").exists():
            if (
                any((later / "trained.sha256").exists() for later in steps[idx + 1 :])
                or (root / "score/complete.sha256").exists()
                or (steps[-1] / "policy/trained.sha256").exists()
            ):
                raise ValueError("Missing official parent")
            folder.mkdir(exist_ok=True, parents=True)
            if cache is None:
                r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                cache, transfer = o.cache_views(r)
            if idx == 0:
                o.prefix(r, root, ident, h, setup, cache, transfer)
            elif idx == 1:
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
            elif folder.name == "shared":
                engine.train(r, prior, folder, rec, reg["configs"]["shared"], h, cache)
            else:
                ad.train(r, prior, folder, rec, cfg, h, cache)
        if folder.name == name:
            rec = ad.validate(folder, rec, cfg, h)
        else:
            rec = official.validate(folder, rec, ident, reg, h)
        files.extend([folder / "trained.json", folder / "trained.sha256"])
        prior = folder
    return prior, rec


def worker(s, i, arm):
    import fcntl

    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    plan, reg = verify(False)
    job = plan["jobs"][s]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"] or (s, i) not in PAIRS:
        raise ValueError("Wrong GPU or pair")
    a.stage.A06_ARCHIVE = y.inputs(s)
    final = arm == "official"
    if final:
        if i != 42:
            raise ValueError("Expected official seed 42")
        name = frozen_choice(reg)
        root = OUT / "official" / s
        split = official.manifest(s)
        h = sha256(OUT / "freeze.json")
    else:
        root = development(s, i, arm)
        cfg = reg["variants"][arm]
        prior, shared = parent(s, i, cfg["start"], True)
        if shared["identity"] != ac.baseline(s, i, [])[0]["identity"]:
            raise ValueError("Unpaired A0")
        h = sha256(OUT / "registration.json")
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as tmp:
        with (OUT / ".build.lock").open("a+b") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            r = (
                a.runner(Path(tmp), job, s, "uniform")
                if i == 42
                else seeds.engine.runner(Path(tmp), job, s, "uniform", i)
            )
            if final:
                official.full_split(r, split)
            tick = perf_counter()
            band = a.g.probe.fitting_band(r)
            setup = perf_counter() - tick
            ident = {
                "scene": s,
                "device": device,
                "torch": str(torch.__version__),
                "band": band,
                "initial": a.s.fingerprint(r.splats),
                "order": r.camera_sha,
                "protocol": "official_1_in_8" if final else j.PROTOCOL,
            }
            if final or i != 42:
                ident["seed"] = i
            if final:
                ac.save_once(root / "split.json", split, True)
                ac.save_once(root / "identity.json", ident, True)
            elif ident != shared["identity"] or read_json(
                Path(tmp) / "development_split.json"
            ) != a.split_for(s):
                raise ValueError("Changed identity or cameras")
            a.s.g.compute(r, r.trainset[r.order[0]], 0)
            r.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        try:
            if final:
                folder, rec = official_state(root, reg, name, ident, h, [], r, setup)
            else:
                folder = root
                if not (folder / "trained.sha256").exists():
                    if (folder / "policy/trained.sha256").exists() or any(
                        folder.glob("scores/*/complete.sha256")
                    ):
                        raise ValueError("Missing development model")
                    r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                    cache, _ = o.cache_views(r)
                    ad.train(r, prior, folder, shared, cfg, h, cache)
                    del cache
                rec = ad.validate(folder, shared, cfg, h)
            for opt in r.optimizers.values():
                opt.state.clear()
            r.strategy_state.clear()
            v.load(r, folder, rec)
            policy = folder / "policy"
            if not (policy / "trained.sha256").exists():
                if (
                    any(folder.glob("scores/*/complete.sha256"))
                    or (root / "score/complete.sha256").exists()
                ):
                    raise ValueError("Missing deployment measurements")
                policy.mkdir(exist_ok=True)
                m.seal(
                    policy,
                    dict(
                        **x.calibration(r, band),
                        registration=h,
                        checkpoint=rec["checkpoint"],
                    ),
                )
            if final:
                spec = official.deployment(folder, rec, split)
                if not v.u.evaluated(root / "score", spec):
                    v.u.evaluate(r, root / "score", spec, j.scorer())
            else:
                print(z.policy(folder, rec)["decision"], flush=True)
                metrics = j.scorer()
                for n in y.missing(folder, rec):
                    v.u.evaluate(
                        r, folder / "scores" / n, y.spec(folder, rec, n), metrics
                    )
        finally:
            r.writer.close()


def official_report(reg, files):
    winner = frozen_choice(reg)
    h = sha256(OUT / "freeze.json")
    rows = []
    for s, i in NINE:
        root = OUT / "official" / s
        ident = read_json(root / "identity.json")
        split = official.manifest(s)
        if (
            read_json(root / "split.json") != split
            or ident["scene"] != s
            or ident["seed"] != i
            or ident["device"] != reg["devices"][s]
            or ident["protocol"] != "official_1_in_8"
            or ident["order"]
            != official.order_hash(official.sequence(len(split["train"])))
        ):
            raise ValueError("Wrong official training split")
        folder, rec = official_state(root, reg, winner, ident, h, files)
        files.extend(
            [
                root / "split.json",
                root / "identity.json",
                folder / "policy/trained.json",
                folder / "policy/trained.sha256",
            ]
        )
        spec = official.deployment(folder, rec, split)
        score = root / "score"
        if not v.u.evaluated(score, spec):
            raise ValueError("Missing official scores")
        refs = read_json(score / "replay.json")
        if [r["view"] for r in refs] != split["test"]:
            raise ValueError("Wrong official test views")
        data, metrics, _ = v.read_scores(score, refs)
        files.extend([*k.evidence_files(score), score / "complete.sha256"])
        rows.append(
            dict(
                scene=s,
                arm=winner,
                seconds=spec["seconds"],
                gaussians=rec["gaussians"],
                peak_bytes=rec["peak_bytes"],
                fps_1080p=data["rows"]["clip"]["render_fps_1080p"],
                cutoff=spec["arm"],
                views=len(refs),
                **metrics,
            )
        )
    result = official.benchmark(rows)
    dest = OUT / "official"
    write_csv(dest / "scenes.csv", rows)
    write_json(dest / "summary.json", result)
    files.extend([dest / "scenes.csv", dest / "summary.json"])
    return result


def controls():
    rows = []
    for raw in a.stage.csv_rows(ac.OUT / "comparisons.csv"):
        if raw["arm"] not in (REFERENCE, LONG) or raw["policy"] != "adaptive":
            continue
        out = dict(raw)
        for key in (*x.METRICS, "seconds", "a0_seconds"):
            out[key] = float(raw[key])
        for key in ("seed", "max_tail_processes", "views", "loo_quality_passes"):
            out[key] = int(raw[key] or 0)
        for key in ("quality_pass", "passed"):
            out[key] = raw[key] == "True"
        rows.append(out)
    for arm in (REFERENCE, LONG):
        ac.group(rows, arm, PAIRS)
    return rows


def endpoint(s, i, arm, reg, files):
    cfg = reg["variants"][arm]
    folder = development(s, i, arm)
    base, refs = ac.baseline(s, i, files)
    _, shared = parent(s, i, cfg["start"])
    rec = ad.validate(folder, shared, cfg, sha256(OUT / "registration.json"))
    calls = m.receipt(forks(s, i)[0])["feature_calls"]
    if cfg["start"] == 19000:
        calls += shared["feature_calls"]
    batch = ac.collect(folder, rec, base, refs, files, calls, shared, arm)
    for row in batch:
        row.update(
            repair_steps=rec["repair_steps"],
            priority=rec["priority"],
            tracked_cameras=rec["tracked_cameras"],
        )
    return batch


def compare(rows, arm, pairs):
    result = ac.compare(rows, arm, pairs)
    data = ac.group(rows, arm, pairs)

    def margin(r):
        return min(float(r["vs_clip_" + p + "_ssim"]) for p in ("png", "original"))

    result.update(
        min_ssim=min(map(margin, data)),
        wins=sum(r["quality_pass"] for r in data),
        loo=sum(r["loo_quality_passes"] for r in data),
        views=sum(r["views"] for r in data),
    )
    return result


def quality(r):
    d = r["changes"]
    return d["png_psnr"] / 0.1 + d["png_ssim"] / 0.002 - d["png_lpips_vgg"] / 0.003


def shortlist(rows, arms, pairs, limit):
    rank = [compare(rows, n, pairs) for n in arms]
    eligible = [r for r in rank if r["all_pass"]]
    # Reserve distinct slots for quality and for protecting the narrow SSIM margin.
    keys = [
        lambda r: (r["protected"], quality(r), r["min_ssim"]),
        lambda r: (r["min_ssim"], quality(r)),
        lambda r: (r["protected"], not r["sampled_contention"], -r["time_ratio"]),
        lambda r: (r["loo"], quality(r)),
    ]
    picks = []
    for key in keys[:limit]:
        if eligible:
            best = max(eligible, key=key)
            picks.append(best["arm"])
            eligible.remove(best)
    return picks, rank


def choose(rows, names):
    valid = []
    for n in names:
        nine = compare(rows, n, NINE)
        repeat = compare(rows, n, REPEATS)
        if nine["all_pass"] and repeat["all_pass"]:
            valid.append(
                (
                    nine["breakthrough"] and repeat["protected"],
                    nine["protected"] and repeat["protected"],
                    quality(nine),
                    min(nine["min_ssim"], repeat["min_ssim"]),
                    n,
                )
            )
    return max(valid)[-1] if valid else None


def package(files):
    tmp = OUT / "review_4ad.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(set(files)):
            name = (
                p.relative_to(OUT)
                if p.is_relative_to(OUT)
                else Path("controls") / p.relative_to(REPO / "results")
            )
            if (
                p.suffix not in (".csv", ".json", ".sha256")
                or name.as_posix() in archive.NameToInfo
            ):
                raise ValueError(name)
            archive.write(p, name.as_posix())
    tmp.replace(OUT / "review_4ad.zip")


def campaign(reg, lanes, run, include_official):
    files = [OUT / "registration.json", *[ac.OUT / n for n in PINS], *control_files()]
    for s, i in PAIRS:
        for folder in forks(s, i):
            files.extend([folder / "trained.json", folder / "trained.sha256"])
    rows = controls()
    mutex = Lock()
    done = set()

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

    def lane(jobs):
        for s, i, arm in jobs:
            if arm == "official":
                if (
                    run
                    and not (OUT / "official" / s / "score/complete.sha256").exists()
                ):
                    launch(s, i, arm)
                continue
            folder = development(s, i, arm)
            if run and not all(
                (folder / "scores" / n / "complete.sha256").exists() for n in x.OPTIONS
            ):
                launch(s, i, arm)
            # Baseline helpers set a process-wide archive root.
            with mutex:
                batch = endpoint(s, i, arm, reg, files)
                rows.extend(batch)
                write_csv(OUT / "progress.csv", rows)
                r = batch[0]
                print(
                    f"{s}/{i}/{arm}  {r['png_psnr']:.4f} dB  SSIM {r['png_ssim']:.6f}  LPIPS {r['png_lpips_vgg']:.5f}  {r['speedup']:.3f}x",
                    r["quality_misses"] or "quality passed",
                    flush=True,
                )

    def execute(arms, pairs):
        jobs = []
        for idx, (s, i) in enumerate(pairs):
            for n in arms if idx % 2 == 0 else reversed(arms):
                job = (s, i, n)
                if job in done:
                    raise ValueError("Duplicate endpoint")
                if n != "official":
                    done.add(job)
                jobs.append(job)
        if not jobs:
            return
        if not run:
            lane(jobs)
            return
        queues = {}
        for job in jobs:
            queues.setdefault(reg["devices"][job[0]], []).append(job)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lane, queues.values()))

    def decision(name, value):
        p = OUT / (name + ".json")
        files.append(p)
        return ac.save_once(p, value, run)

    arms = list(reg["variants"])
    execute(arms, SCREEN)
    selected, screen = shortlist(rows, arms, SCREEN, reg["limit"])
    decision("screen", {"advance": selected, "metrics": screen})
    execute(selected, CHECK)
    checked = SCREEN + CHECK
    finalists, confirmation = shortlist(rows, selected, checked, reg["finalists"])
    decision("confirmation", {"advance": finalists, "metrics": confirmation})
    remaining = [p for p in PAIRS if p not in checked]
    execute(finalists, remaining)
    winner = choose(rows, finalists)
    # If both fail, spend only on already screened, fully passing reserves.
    reserves = [
        r["arm"] for r in confirmation if r["all_pass"] and r["arm"] not in finalists
    ]
    tested = list(finalists)
    for name in reserves:
        if winner:
            break
        execute([name], remaining)
        tested.append(name)
        winner = choose(rows, tested)
    rows.sort(key=lambda r: (r["arm"], r["scene"], r["seed"], r["policy"]))
    write_csv(OUT / "comparisons.csv", rows)
    files.append(OUT / "comparisons.csv")
    decision(
        "freeze",
        {
            "winner": winner,
            "arms": tested,
            "registration": sha256(OUT / "registration.json"),
            "comparisons": sha256(OUT / "comparisons.csv"),
        },
    )
    names = [REFERENCE, LONG, *tested]
    summary = {
        "stage": "4AD",
        "winner": winner,
        "official": None,
        "official_updates": 0,
        "development_endpoints": len(done),
        "new_updates": sum(
            reg["variants"][n]["end"] - reg["variants"][n]["start"] for _, _, n in done
        ),
        "screen": screen,
        "confirmation": confirmation,
        "nine": [compare(rows, n, NINE) for n in names],
        "repeats": [compare(rows, n, REPEATS) for n in names],
        "contrasts": [
            ac.compare(rows, n, SCREEN, ref)
            for n, ref in (
                ("pyramid", "structure"),
                ("orthogonal", REFERENCE),
                ("persistent", "orthogonal"),
                ("bridge", "persistent"),
                ("early_structure", "structure"),
                ("early_bridge", "bridge"),
                ("redistribute", "early_bridge"),
                ("long_structure", LONG),
                ("long_bridge", LONG),
                ("long_bridge", "bridge"),
            )
        ],
    }
    board = []
    for scope in ("screen", "confirmation", "nine", "repeats", "contrasts"):
        for entry in summary[scope]:
            flat = dict(entry)
            flat.update({"delta_" + k: v for k, v in flat.pop("changes").items()})
            flat["misses"] = " | ".join(flat["misses"])
            board.append(dict(scope=scope, **flat))
    write_csv(OUT / "leaderboard.csv", board)

    def publish():
        write_json(OUT / "summary.json", summary)
        package([*files, OUT / "summary.json", OUT / "leaderboard.csv"])

    publish()
    print(
        "Frozen choice",
        winner,
        "development updates",
        summary["new_updates"],
        flush=True,
    )
    if winner and (
        (run and include_official)
        or (OUT / "official/summary.json").exists()
        or all(
            (OUT / "official" / s / "score/complete.sha256").exists() for s, _ in NINE
        )
    ):
        if run and include_official:
            execute(["official"], NINE)
        summary["official"] = official_report(reg, files)
        summary["official_updates"] = len(NINE) * reg["variants"][winner]["end"]
        publish()
        print("Official nine-scene means", summary["official"]["mean"], flush=True)
        print(
            "Published quality comparisons",
            summary["official"]["published"],
            flush=True,
        )
    print(OUT / "review_4ad.zip", flush=True)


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
                args, OUT, sha256(SCRIPT), "a07-4ad", [None], cpus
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
        campaign(reg, lanes, args.run, not args.development_only)


if __name__ == "__main__":
    main()
