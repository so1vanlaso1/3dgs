"""One-time Linux handoff from the original launch.sh, before updating the checkout."""

import contextlib
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "results/drgs_final"
LOCK = ROOT / "results/drgs_final_launch.lock"
OLD = "673aa8fec2bc1049cbe5f218736d276890e85210"


def matches(proc):
    try:
        return (
            proc.stat().st_uid == os.getuid()
            and (proc / "cwd").resolve(strict=True) == ROOT
            and (proc / "fd/9").samefile(LOCK)
            and (proc / "cmdline").read_bytes().split(b"\0")[1:]
            == [b"-u", os.fsencode(ROOT / "scripts/drgs_final/run.py"), b"run", b""]
        )
    except OSError:
        return False


def no_children(proc):
    try:
        threads = list((proc / "task").iterdir())
        return bool(threads) and all(
            not (t / "children").read_text().strip() for t in threads
        )
    except OSError:
        return False


def waiting(proc):
    # The old launcher creates job.json before the idle check and worker.log after it.
    return (
        matches(proc)
        and any(
            not p.with_name("worker.log").exists()
            and not (p.parent.parent / "failure.txt").exists()
            for p in (OUT / "runs").glob("*/*/*/*/fit/job.json")
        )
        and no_children(proc)
    )


def handoff():
    import fcntl

    if not LOCK.exists():
        return
    with LOCK.open("a+") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                pass
            if (
                subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
                != OLD
            ):
                raise SystemExit(
                    "Campaign already running on a different revision. Left it running."
                )
            targets = [p for p in Path("/proc").glob("[0-9]*") if matches(p)]
            if len(targets) != 1:
                raise SystemExit(
                    "Cannot identify the old launcher safely. Left it running."
                )
            proc = targets[0]
            if not waiting(proc):
                print("Waiting for active workers or packaging to finish.", flush=True)
                time.sleep(10)
                continue
            # Pin the PID and stop just the supervisor briefly to close the spawn race.
            with contextlib.ExitStack() as stack:
                fd = os.pidfd_open(int(proc.name))
                stack.callback(os.close, fd)
                if not waiting(proc):
                    continue
                try:
                    signal.pidfd_send_signal(fd, signal.SIGSTOP)
                    for _ in range(100):
                        states = [
                            f.read_text().split("State:")[1].strip()[0]
                            for f in (proc / "task").glob("*/status")
                        ]
                        if states and set(states) == {"T"}:
                            if waiting(proc):
                                print(
                                    "Retiring idle DRGS supervisor",
                                    proc.name,
                                    flush=True,
                                )
                                signal.pidfd_send_signal(fd, signal.SIGTERM)
                            break
                        time.sleep(0.01)
                finally:
                    signal.pidfd_send_signal(fd, signal.SIGCONT)
            time.sleep(1)


if __name__ == "__main__":
    handoff()
