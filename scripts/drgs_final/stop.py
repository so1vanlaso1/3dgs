"""Stop only this user's DRGS run and the queued renderer retry in this checkout."""

import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path.cwd().resolve()
RESULTS = ROOT / "results"
LOCK = RESULTS / "drgs_final_launch.lock"
RETRY = "flock results/drgs_final_launch.lock git merge --ff-only 6455c247"


def identify(argv, log):
    if not argv:
        return None
    exe = Path(argv[0]).name
    if log == RESULTS / "drgs_recovery.log":
        if exe == "bash" and argv[1:2] == ["-c"] and RETRY in argv[2]:
            return "queue"
        if exe == "flock" and argv == RETRY.split():
            return "queue"
    if exe.startswith("python"):
        args = argv[1:]
        if args[:1] == ["-u"]:
            args = args[1:]
        if len(args) >= 2:
            script = (ROOT / args[0]).resolve()
            if script == ROOT / "scripts/drgs_final/run.py" and args[1] == "run":
                return "runner"
            if script == ROOT / "scripts/drgs_final/worker.py" and args[1] in (
                "fit",
                "score",
                "mesh",
                "smoke",
                "external_check",
            ):
                return "worker"
    return None


def identity(proc):
    # Linux /proc start ticks distinguish recycled PIDs.
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[1]), fields[19]


def snapshot():
    rows = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(proc.name)
            if pid == os.getpid() or proc.stat().st_uid != os.getuid():
                continue
            parent, born = identity(proc)
            role = None
            if (proc / "cwd").resolve(strict=True) == ROOT:
                argv = (
                    (proc / "cmdline")
                    .read_bytes()
                    .rstrip(b"\0")
                    .decode(errors="replace")
                    .split("\0")
                )
                if argv and argv[0]:
                    role = identify(argv, (proc / "fd/1").resolve())
            rows[pid] = (parent, born, role)
        except (OSError, ValueError, IndexError):
            continue
    return rows


def stop(roles):
    tracked = {}
    sent = set()
    for _ in range(100):
        rows = snapshot()
        tracked = {
            pid: born
            for pid, born in tracked.items()
            if pid in rows and rows[pid][1] == born
        }
        tracked.update(
            {pid: born for pid, (_, born, role) in rows.items() if role in roles}
        )
        if not tracked:
            return
        while True:
            children = {
                pid: born
                for pid, (parent, born, _) in rows.items()
                if parent in tracked and pid not in tracked
            }
            if not children:
                break
            tracked.update(children)
        for pid, born in tracked.items():
            if (pid, born) in sent:
                continue
            try:
                if identity(Path("/proc") / str(pid))[1] == born:
                    print("Stopping DRGS process", pid, flush=True)
                    os.kill(pid, signal.SIGTERM)
                    sent.add((pid, born))
            except ProcessLookupError:
                pass
            except FileNotFoundError:
                pass
        time.sleep(0.2)
    raise SystemExit(f"Still exiting: {sorted(tracked)}. Repeat stop before updating.")


def main():
    import fcntl

    if not (ROOT / "scripts/drgs_final/run.py").is_file() or not LOCK.is_file():
        sys.exit("Run from the existing Calypso campaign checkout.")
    # Cancel the waiting retry before freeing the lock it is waiting for.
    stop({"queue"})
    stop({"runner", "worker"})
    with LOCK.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Launch lock still busy. Repeat stop before updating.")
        print("DRGS stopped. Launch lock is free.")


if __name__ == "__main__":
    main()
