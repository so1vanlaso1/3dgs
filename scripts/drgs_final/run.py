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
            "aggregate",
            "archive",
            "verify",
            "figures",
            "tables",
        ),
    )
    p.add_argument("--benchmark", choices=["B02", "B03", "B05"])
    p.add_argument("--scene", choices=SCENES)
    p.add_argument("--seed", type=int, choices=[42])
    p.add_argument("--method", choices=["DRGS", *EXT])
    return p.parse_args()


def official_jobs(registered):
    expected = scheduled()
    for name, job in expected.items():
        need(registered.get(name) == job, "registered job mismatch " + name)
    return expected


def select(jobs, args):
    chosen = {
        name: j
        for name, j in official_jobs(jobs).items()
        if (not args.benchmark or args.benchmark in j["benchmark"].split())
        and all(getattr(args, k) in (None, j[k]) for k in ("scene", "method", "seed"))
    }
    need(chosen, "no jobs match filters")
    return chosen


@contextlib.contextmanager
def locked(path):
    import fcntl

    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


ORIGINAL = "673aa8fec2bc1049cbe5f218736d276890e85210"


SHARED = "ebc048fd335d5d6e138cc4ccabd4f04ffa47418e"


RENDERER = "6455c247a216814be01c2cbe497975dd9fa181d4"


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
        obj["revision"] in (ORIGINAL, SHARED, RENDERER)
        and capture("git", "rev-parse", "HEAD^") == RENDERER,
        "checkout changed, use registered revision",
    )
    paths = set(capture("git", "diff", "--name-only", RENDERER, revision).splitlines())
    need(
        "scripts/drgs_final/internal.py" in paths
        and paths
        <= {
            "docs/EXPERIMENT_LOG.md",
            "scripts/drgs_final/run.py",
            "scripts/drgs_final/internal.py",
            "scripts/drgs_final/test_final.py",
            "scripts/drgs_final/README.md",
            "scripts/drgs_final/launch.sh",
            "scripts/drgs_final/stop.py",
            "scripts/drgs_final/core.py",
            "scripts/drgs_final/worker.py",
            "scripts/drgs_final/scoring.py",
            "scripts/drgs_final/report.py",
            "scripts/drgs_final/export.py",
        },
        "unexpected changes in checkpoint upgrade",
    )
    need(
        sha(OUT / "source.zip") == obj["source"]
        and sha(HERE / "FINAL_BENCHMARK_PLAN.md") == obj["plan"]
        and obj["recipe"] == PIN,
        "original campaign evidence changed",
    )
    if obj["revision"] == ORIGINAL:
        upgrade_patch("shared", ORIGINAL, SHARED)
    if obj["revision"] != RENDERER:
        upgrade_patch("renderer", SHARED, RENDERER)
    upgrade_patch("official42", RENDERER, revision)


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
        need(s not in blocked, (s, "unavailable"))
        if args.action == "run" and not completed(job, "fit", False):
            need(m not in blocked, (m, "unavailable"))
            for dep in job["deps"]:
                need(completed(alljobs[dep], "fit"), dep)
            if s != "room":
                pilot = task("official", "room", 42, m)
                if pilot in alljobs and not args.scene:
                    need(done(pilot), "Room external or official pilot")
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
            if phase == 0:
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
    allowed = set(scheduled())

    def in_scope(path):
        parts = path.relative_to(OUT).parts
        if parts[0] == "runs":
            return "/".join(parts[1:5]) in allowed
        if parts[0] == "tables":
            return parts[-1].startswith(("ch3_", "ch4_", "ch5_")) and parts[-1] not in (
                "ch5_equal.tex",
                "ch5_development.tex",
            )
        return parts[0] not in {
            "pilot_3.json",
            "benchmark_ablation.csv",
            "benchmark_robustness.csv",
            "benchmark_mesh.csv",
            "benchmark_seed_summary.csv",
        }

    files = sorted(
        p
        for p in OUT.rglob("*")
        if in_scope(p)
        and p.is_file()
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
    jobs = official_jobs(reg["jobs"])
    reg = dict(reg, jobs=jobs, workload=inventory.estimate(jobs))
    subset = select(jobs, args)
    if args.action == "run":
        print(
            "Checking official seed 42 results for DRGS, FastGS and Graphdeco",
            flush=True,
        )
        for stale in ("fatal.txt", "bootstrap_error.txt"):
            preserve(OUT / stale)
        pending = {}
        for name, j in subset.items():
            fit = completed(j, "fit")
            score = completed(j, "score")
            need(fit or not score, "score without a sealed fit " + name)
            if not (fit and score):
                pending[name] = j
            print(
                "Reuse" if fit and score else "Score only" if fit else "Fit and score",
                name,
                flush=True,
            )
        write(
            OUT / "run_scope.json",
            {
                "seed": 42,
                "methods": ["DRGS", *EXT],
                "protocol": "official",
                "selected": list(subset),
                "pending_at_start": list(pending),
            },
        )
        subset = pending
    if args.action in ("run", "preflight", "evaluate") and subset:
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
        for kind in EXT:
            if args.action == "evaluate" or not any(
                j["method"] == kind and not completed(j, "fit", False)
                for j in subset.values()
            ):
                continue
            try:
                setup.build(kind)
            except Exception:  # noqa: BLE001 - preserve independent results and diagnostics
                failures[kind] = traceback.format_exc()
                print(failures[kind], flush=True)
                blocked.add(kind)
        print("Running synthetic tests. See preflight_tests.log", flush=True)
        with (OUT / "preflight_tests.log").open("w") as tests:
            setup.command(
                PY,
                "-m",
                "unittest",
                "discover",
                "-s",
                HERE,
                "-p",
                "test_*.py",
                env=dict(os.environ, DRGS_SKIP_MESH="1"),
                stdout=tests,
                stderr=subprocess.STDOUT,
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
    elif args.action != "run" and (OUT / "failures.json").exists():
        failures = {
            k: v
            for k, v in load(OUT / "failures.json").items()
            if k in jobs or k in EXT or k.startswith("dataset/")
        }
    for t, j in jobs.items():
        for mode in ("fit", "score"):
            try:
                if not completed(j, mode) and args.action == "run" and t in subset:
                    failures.setdefault(t, "Missing " + mode)
            except Exception:  # noqa: BLE001 - preserve independent results and diagnostics
                failures[t] = traceback.format_exc()
    write(OUT / "failures.json", failures)
    if args.action != "verify":
        import report

        preserve(OUT / "figures")
        preserve(OUT / "tables")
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
