"""Single-entry final DRGS benchmark. Defaults to a CPU-only plan."""

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import inventory
from core import (
    DATA,
    EXT,
    FAST,
    GRAPH,
    HERE,
    OUT,
    PIN,
    PY,
    ROOT,
    SCENES,
    VAR,
    capture,
    digest,
    directory,
    key,
    load,
    need,
    preserve,
    read,
    scheduled,
    seal,
    sealed,
    sha,
    task,
    verify_data,
    write,
)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        nargs="?",
        default="plan",
        choices=(
            "plan",
            "inventory",
            "preflight",
            "register",
            "run",
            "evaluate",
            "mesh",
            "aggregate",
            "archive",
            "verify",
            "figures",
            "tables",
        ),
    )
    p.add_argument("--benchmark", choices=[f"B0{i}" for i in range(1, 8)])
    p.add_argument("--scene", choices=SCENES)
    p.add_argument("--seed", type=int, choices=range(42, 46))
    p.add_argument("--method", choices=["DRGS", "control", *EXT, *VAR])
    return p.parse_args()


def select(jobs, args):
    chosen = set()

    def include(t):
        if t in chosen:
            return
        chosen.add(t)
        if args.action == "run":
            for d in jobs[t]["deps"]:
                include(d)

    for name, j in jobs.items():
        if args.action == "mesh" and j["protocol"] != "mesh":
            continue
        if args.action == "evaluate" and j["protocol"] == "mesh":
            continue
        if args.benchmark and args.benchmark not in j["benchmark"].split():
            continue
        if all(getattr(args, k) in (None, j[k]) for k in ("scene", "method", "seed")):
            include(name)
    need(chosen, "no jobs match filters")
    return {n: j for n, j in jobs.items() if n in chosen}


@contextlib.contextmanager
def locked(path):
    import fcntl

    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


ORIGINAL = "673aa8fec2bc1049cbe5f218736d276890e85210"


SHARED = "ebc048fd335d5d6e138cc4ccabd4f04ffa47418e"


def upgrade_patch(name, before, after):
    record = OUT / (name + "_upgrade.json")
    patch = OUT / (name + ".patch")
    if record.exists():
        old = load(record)
        need(
            old["original"] == before
            and old["revision"] == after
            and old["patch"] == sha(patch),
            "upgrade changed",
        )
        return
    subprocess.run(
        [
            "git",
            "diff",
            "--binary",
            "--output=" + str(patch),
            before,
            after,
            "--",
            "scripts",
        ],
        check=True,
    )
    write(
        record,
        {
            "original": before,
            "revision": after,
            "patch": sha(patch),
            "unix": time.time(),
        },
    )


def shared_upgrade(obj, revision):
    need(
        obj["revision"] in (ORIGINAL, SHARED)
        and capture("git", "rev-parse", "HEAD^") == SHARED,
        "checkout changed, use registered revision",
    )
    paths = set(capture("git", "diff", "--name-only", SHARED, revision).splitlines())
    need(
        "scripts/drgs_final/environment.py" in paths
        and paths
        <= {
            "docs/EXPERIMENT_LOG.md",
            "scripts/drgs_final/run.py",
            "scripts/drgs_final/environment.py",
            "scripts/drgs_final/test_final.py",
            "scripts/drgs_final/README.md",
        },
        "unexpected changes in shared GPU upgrade",
    )
    need(
        sha(OUT / "source.zip") == obj["source"]
        and sha(HERE / "FINAL_BENCHMARK_PLAN.md") == obj["plan"]
        and obj["recipe"] == PIN,
        "original campaign evidence changed",
    )
    if obj["revision"] == ORIGINAL:
        upgrade_patch("shared", ORIGINAL, SHARED)
    upgrade_patch("renderer", SHARED, revision)


def register(args):
    revision = capture("git", "rev-parse", "HEAD")
    need(
        not capture(
            "git",
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "scripts",
            "gsplat",
            "examples",
            "report/DualRangeGS/data",
        ),
        "dirty training or reporting sources",
    )
    need(
        digest(read(ROOT / "scripts/a07_quality_config.json").encode())
        == PIN["config"],
        "config drift",
    )
    reg = OUT / "registration.json"
    if reg.exists():
        obj = load(reg)
        need(
            read(OUT / "registration.sha256").strip() == sha(reg),
            "registration changed",
        )
        if obj["revision"] != revision:
            shared_upgrade(obj, revision)
        return obj
    obj, reuse = inventory.discover()
    jobs = scheduled(reuse)
    work = inventory.estimate(jobs)
    print("Actual detected plan", work, flush=True)
    inventory.report_inventory(OUT, obj, work)
    if args.action == "inventory":
        return
    for f in sorted(HERE.iterdir()):
        if f.is_file():
            write(OUT / "source" / f.name, read(f))
    for f in DATA.glob("*.csv"):
        write(OUT / "history" / f.name, read(f))
    for n in ("closeout", "4ac", "4ad", "4y"):
        f = ROOT / "results" / ("a07_" + n) / ("review_" + n + ".zip")
        if f.is_file() and sha(f) == PIN[n]:
            shutil.copyfile(f, OUT / "history" / f.name)
    # Keep reproducible project sources without copying the dataset or the environment.
    command = [
        "git",
        "archive",
        "--format=zip",
        "-o",
        str(OUT / "source.zip"),
        "HEAD",
        "scripts",
        "examples",
        "gsplat",
        "setup.py",
    ]
    subprocess.run(command, check=True)
    obj = {
        "revision": revision,
        "registered": time.time(),
        "source": sha(OUT / "source.zip"),
        "plan": sha(HERE / "FINAL_BENCHMARK_PLAN.md"),
        "jobs": jobs,
        "workload": work,
        "external": {"FastGS": FAST, "Graphdeco": GRAPH},
        "recipe": PIN,
    }
    write(reg, obj)
    write(OUT / "registration.sha256", sha(reg))
    return obj


def stage_key(job, mode):
    return key([sha(OUT / "registration.json"), job, mode])


def completed(job, mode, full=True):
    return sealed(directory(job["task"]) / mode, stage_key(job, mode), full)


def run_stage(job, mode, env):
    root = directory(job["task"])
    p = root / mode
    if completed(job, mode):
        return
    preserve(p)
    p.mkdir(parents=True)
    write(p / "job.json", job)
    print("Starting", mode, job["task"], flush=True)
    write(
        p / "execution.json",
        {"revision": capture("git", "rev-parse", "HEAD"), "gpu_policy": "shared"},
    )
    start = time.monotonic()
    with (p / "worker.log").open("w") as log:
        result = subprocess.run(
            [PY, "-u", HERE / "worker.py", mode, job["task"]],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(
            f"{job['task']} {mode} failed {result.returncode}\n"
            + read(p / "worker.log")[-1500:]
        )
    write(p / "wall.json", {"seconds": time.monotonic() - start})
    need(
        (
            p / {"score": "scores.json", "fit": "fit.json", "mesh": "mesh.json"}[mode]
        ).is_file(),
        p,
    )
    seal(p, stage_key(job, mode))


def runner(args, reg, subset, lanes, failures, blocked):
    alljobs = reg["jobs"]

    def done(t):
        j = alljobs[t]
        return (
            completed(j, "mesh", False)
            if j["protocol"] == "mesh"
            else completed(j, "fit", False) and completed(j, "score", False)
        )

    def job_worker(t, env):
        job = alljobs[t]
        if done(t):
            return
        s, m = job["scene"], job["method"]
        need(s not in blocked and m not in blocked, (s, m, "unavailable"))
        if job["protocol"] == "mesh":
            need("mesh" not in blocked, "mesh environment unavailable")
            parent = alljobs[job["deps"][0]]
            need(completed(parent, "fit"), "missing mesh parent")
            if s != "room" and task("mesh", "room", 42, m) in subset:
                need(done(task("mesh", "room", 42, m)), "Room mesh pilot")
            run_stage(job, "mesh", env)
            return
        if args.action == "run" and not completed(job, "fit", False):
            for dep in job["deps"]:
                need(completed(alljobs[dep], "fit"), dep)
            if job["protocol"] == "official" and s != "room":
                pilot = task("official", "room", 42, m)
                if pilot in subset:
                    need(done(pilot), "Room external or official pilot")
            if job["protocol"] == "dev" and job["phase"] in (4, 8, 9):
                for pilot in SCENES[:3]:
                    for k in ("DRGS", "control"):
                        dep = task("dev", pilot, 42, k)
                        if dep in subset:
                            need(done(dep), "missing development pilot " + dep)
            run_stage(job, "fit", env)
        need(completed(job, "fit"), "evaluation requires sealed model")
        run_stage(job, "score", env)

    def lane(pair, phase):
        scenes, env = pair
        for t, job in subset.items():
            if job["phase"] != phase or job["scene"] not in scenes:
                continue
            try:
                job_worker(t, env)
                prior = directory(t) / "failure.txt"
                if prior.exists() and done(t):
                    preserve(prior)
                if job["scene"] == "room" and job["method"] == "DRGS" and phase == 0:
                    pilot = load(
                        directory(t)
                        / (
                            "mesh/mesh.json"
                            if job["protocol"] == "mesh"
                            else "fit/fit.json"
                        )
                    )
                    print(
                        "Room pilot",
                        t,
                        pilot.get("training_s")
                        if isinstance(pilot, dict)
                        else len(pilot),
                        flush=True,
                    )
            except Exception:  # noqa: BLE001 - preserve independent results and diagnostics
                failures[t] = traceback.format_exc()
                write(directory(t) / "failure.txt", failures[t])
                print(failures[t], flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for phase in sorted({j["phase"] for j in subset.values()}):
            print(
                "Phase",
                phase,
                "available GiB",
                shutil.disk_usage(OUT).free // 2**30,
                flush=True,
            )
            list(pool.map(lambda item, phase=phase: lane(item, phase), lanes))
            write(OUT / "failures.json", failures)
            if phase in (0, 3):
                sample = []
                for t, j in subset.items():
                    if j["phase"] <= phase and j["protocol"] != "mesh" and done(t):
                        f = load(directory(t) / "fit/fit.json")
                        sample.append(
                            {
                                "scene": j["scene"],
                                "method": j["method"],
                                "seconds": f["training_s"],
                                "steps": f["updates"],
                                "peak_bytes": f["peak_bytes"],
                            }
                        )
                rates = {
                    m: mean(
                        r["seconds"] / r["steps"] for r in sample if r["method"] == m
                    )
                    for m in {r["method"] for r in sample}
                }
                write(
                    OUT / f"pilot_{phase}.json",
                    {
                        "measured": sample,
                        "remaining_proxy_hours": sum(
                            j["new_updates"]
                            * rates.get(j["method"], rates.get("control", 0.02))
                            for j in subset.values()
                            if j["phase"] > phase
                        )
                        / 3600,
                    },
                )


def package():
    target = OUT.parent / (OUT.name + "_review.zip")
    tmp = target.with_suffix(".zip.part")
    console = OUT.parent / (OUT.name + "_console.log")
    if console.is_file():
        shutil.copyfile(console, OUT / "console.log")
    print("Packaging ZIP64", target, flush=True)
    files = sorted(
        p
        for p in OUT.rglob("*")
        if p.is_file()
        and not p.is_symlink()
        and p != OUT / "SHA256SUMS"
        and "interrupted" not in p.relative_to(OUT).parts
        and not p.name.endswith((".lock", ".part"))
    )
    size = sum(p.stat().st_size for p in files)
    if shutil.disk_usage(OUT).free < size:
        print("Warning: available space below uncompressed archive size", flush=True)
    write(
        OUT / "SHA256SUMS",
        "".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in files),
    )
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for p in [*files, OUT / "SHA256SUMS"]:
            c = (
                zipfile.ZIP_DEFLATED
                if p.suffix.lower()
                in (".json", ".txt", ".md", ".csv", ".tex", ".py", ".log")
                else zipfile.ZIP_STORED
            )
            z.write(p, p.relative_to(OUT).as_posix(), compress_type=c)
    with zipfile.ZipFile(tmp) as z:
        need(
            len(z.namelist()) == len(set(z.namelist())) == len(files) + 1
            and z.testzip() is None,
            "ZIP integrity",
        )
    tmp.replace(target)
    write(target.with_suffix(".zip.sha256"), sha(target) + "  " + target.name + "\n")
    print(
        "RETURN THIS FILE",
        target,
        round(target.stat().st_size / 2**30, 2),
        "GiB",
        flush=True,
    )


def execute(args):
    import environment as setup
    from run_quality_4j import assign, quality

    failures = {}
    reg = register(args)
    if args.action in ("inventory", "register"):
        return
    jobs = reg["jobs"]
    subset = select(jobs, args)
    if args.action in ("run", "preflight", "evaluate", "mesh"):
        start = time.monotonic()
        setup.command(
            PY,
            "-c",
            "import sys;sys.path.insert(0,'scripts/drgs_final');import environment;environment.packages()",
        )
        blocked = set()
        scenes = {j["scene"] for j in subset.values()}
        for s in scenes:
            try:
                verify_data(s)
            except Exception:  # noqa: BLE001 - preserve independent results and diagnostics
                failures["dataset/" + s] = traceback.format_exc()
                blocked.add(s)
        if not scenes - blocked:
            write(OUT / "failures.json", failures)
            raise RuntimeError("prepared inputs unavailable")
        lanes = list(
            assign(
                PIN["jobs"],
                {j["device"] for j in jobs.values()},
                os.environ.copy(),
                quality.cpus(),
            )
        )
        for kind, fn in [
            ("mesh", setup.blender),
            *((name, lambda n=name: setup.build(n)) for name in EXT),
        ]:
            if kind == "mesh" and not any(
                j["protocol"] == "mesh" for j in subset.values()
            ):
                continue
            if kind != "mesh" and (
                args.action in ("evaluate", "mesh")
                or not any(j["method"] == kind for j in subset.values())
            ):
                continue
            try:
                fn()
            except Exception:  # noqa: BLE001 - preserve independent results and diagnostics
                failures[kind] = traceback.format_exc()
                print(failures[kind], flush=True)
                blocked.add(kind)
        setup.command(
            PY,
            "-m",
            "unittest",
            "discover",
            "-s",
            HERE,
            "-p",
            "test_*.py",
            env=dict(os.environ, DRGS_SKIP_MESH=str(int("mesh" in blocked))),
        )
        for _, env in lanes:
            setup.command(PY, HERE / "worker.py", "smoke", "-", env=env)
        write(
            OUT / "preflight.json",
            {
                "seconds": time.monotonic() - start,
                "failures": failures,
                "work": inventory.estimate(subset),
                "threads": [e["OMP_NUM_THREADS"] for _, e in lanes],
            },
        )
        if args.action == "preflight":
            return failures
        print(
            "Shared GPU mode. Other compute processes will be recorded without delaying training.",
            flush=True,
        )
        runner(args, reg, subset, lanes, failures, blocked)
    else:
        failures = (
            load(OUT / "failures.json") if (OUT / "failures.json").exists() else {}
        )
    for t, j in jobs.items():
        for mode in ["mesh"] if j["protocol"] == "mesh" else ["fit", "score"]:
            try:
                completed(j, mode)
            except Exception:  # noqa: BLE001 - preserve independent results and diagnostics
                failures[t] = traceback.format_exc()
    write(OUT / "failures.json", failures)
    if args.action != "verify":
        import report

        report.generate(reg, failures)
    return failures


def main():
    args = cli()
    if args.action == "plan":
        jobs = select(scheduled({}), args)
        print(
            json.dumps(
                {"before_remote_reuse": inventory.estimate(jobs), "jobs": list(jobs)},
                indent=2,
            )
        )
        return
    if os.name != "posix":
        raise SystemExit("Use Calypso for execution")
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action not in (
        "inventory",
        "register",
        "archive",
        "verify",
    ) and not os.environ.get("DRGS_BOOT"):
        import environment

        try:
            python = environment.prepare()
        except (OSError, RuntimeError, subprocess.SubprocessError):
            write(OUT / "bootstrap_error.txt", traceback.format_exc())
            package()
            raise
        os.environ["DRGS_BOOT"] = "1"
        os.execv(python, [python, "-u", str(HERE / "run.py"), *sys.argv[1:]])
    with contextlib.ExitStack() as stack:
        stack.enter_context(locked(OUT / ".campaign.lock"))
        if args.action in ("run", "mesh", "evaluate", "preflight"):
            for dev in sorted({j["device"] for j in PIN["jobs"].values()}):
                stack.enter_context(
                    locked(Path.home() / ".cache/drgs-locks" / (dev + ".lock"))
                )
        if args.action == "archive":
            package()
            return
        failures = {}
        try:
            failures = execute(args) or {}
        except Exception:  # noqa: BLE001 - preserve independent results and diagnostics
            write(OUT / "fatal.txt", traceback.format_exc())
            traceback.print_exc()
            failures["fatal"] = True
        if args.action in ("run", "mesh", "evaluate") or failures:
            write(
                OUT / "last_run.json",
                {
                    "action": args.action,
                    "errors": list(failures),
                    "finished": time.time(),
                },
            )
            package()
        if failures:
            raise SystemExit(
                "INCOMPLETE. See failure logs. Repeat the same command to resume."
            )
        print("Finished", args.action, flush=True)


if __name__ == "__main__":
    main()
