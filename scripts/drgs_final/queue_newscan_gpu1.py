"""Move pending DRGS to GPU 1 during the original Linux Newscan run."""
import os
import signal
import subprocess
import time
from pathlib import Path


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def read_args(proc):
    return (proc / "cmdline").read_bytes().decode().strip("\0").split("\0")


def find_pair(data):
    for child in Path("/proc").glob("[0-9]*"):
        try:
            args = read_args(child)
            if args[-4:-1] != ["worker", "Graphdeco", str(data)]:
                continue
            parent = Path("/proc") / (child / "status").read_text().split("PPid:")[1].split()[0]
            cmd = read_args(parent)
            if (parent / "cwd").resolve() == Path.cwd() and any(
                arg.endswith("drgs_final/newscan.py") and cmd[i+1:i+2] == ["run"]
                for i, arg in enumerate(cmd)
            ) and cmd[-3:] == ["--gpus", "0", "1"]:
                yield parent, child, args
        except (OSError, UnicodeError):
            continue


def main():
    import fcntl
    root = Path.cwd() / "results/drgs_newscan_a6000_seed42"
    data = root / "input"
    with (root / "gpu1-helper.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handoff(root)


def handoff(root):
    require(any((root / "FastGS").glob("*/complete.json")), "FastGS scoring still pending")
    require(not any((root / "DRGS").glob("*")), "DRGS already has an attempt")
    good = 0
    while True:
        pairs = list(find_pair(data))
        require(len(pairs) == 1, "No unique original Graphdeco worker. Leaving the launcher alone.")
        parent, child, args = pairs[0]
        uuid, util, free = [v.strip() for v in subprocess.check_output([
            "nvidia-smi", "-i", "1", "--query-gpu=uuid,utilization.gpu,memory.free",
            "--format=csv,noheader,nounits"], text=True).split(",")]
        good = good + 1 if int(util) < 70 and int(free) >= 36864 else 0
        print(f"GPU 1 at {util}% with {free} MiB free, ready samples {good}/3", flush=True)
        if good == 3:
            break
        time.sleep(10)
    env = dict(item.split("=", 1) for item in os.fsdecode(
        (child / "environ").read_bytes()).strip("\0").split("\0") if "=" in item)
    env["CUDA_VISIBLE_DEVICES"] = uuid
    pid = int(parent.name)
    require((parent / "stat").read_text().split()[2] in ("S", "R"), "Launcher unavailable")
    require(list(find_pair(data)) == pairs, "Graphdeco state changed")
    print(f"Pausing scheduler PID {pid}. Emergency resume after helper exits: kill -CONT {pid}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: exit(1))
    try:
        os.kill(pid, signal.SIGSTOP)
        for _ in range(100):
            if (parent / "stat").read_text().split()[2] == "T":
                break
            time.sleep(.01)
        require((parent / "stat").read_text().split()[2] == "T" and
                list(find_pair(data)) == pairs and not any((root / "DRGS").glob("*")),
                "State changed, aborting")
        out = root / "DRGS" / str(time.time_ns())
        out.mkdir(parents=True)
        for stage in ("worker", "score"):
            log = out / (stage + ".log")
            print(f"DRGS {stage} on GPU 1. See {log}", flush=True)
            with log.open("w") as stream:
                subprocess.run(args[:-4] + [stage, "DRGS", str(data), str(out)],
                               env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        require((out / "complete.json").is_file(), "Missing completion receipt")
    finally:
        os.kill(pid, signal.SIGCONT)
        print("Scheduler resumed", flush=True)


if __name__ == "__main__":
    main()
