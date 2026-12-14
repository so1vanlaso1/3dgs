"""One dense continuation from the saved Stage 4K full-view prefix."""

import math
import os
import subprocess
import threading
from contextlib import contextmanager
from time import perf_counter, time

import a07_quality_engine as e
from a07_quality_engine import FORK, GROW_STOP, a
from run_a05_mip360 import sha256, write_json

ENDS = (e.END, 24000, 30000)
INTERVAL = a.s.d.EMA_INTERVAL


def rates(step):
    if not FORK <= step < ENDS[-1]:
        raise ValueError(step)
    pos, other = a.g.rates(min(step, e.END - 1))
    return pos, other if step < GROW_STOP else 1.0


def endpoint_ema(splats, ema, n):
    # At 19,178 only two of eight visits have elapsed. Flush a copy for scoring
    # so the next interval of the live trajectory still contains eight visits.
    partial = (n - FORK) % INTERVAL
    if not partial:
        return ema
    snapshot = {k: p.detach().clone() for k, p in ema.items()}
    a.s.d.average(splats, snapshot, partial)
    return snapshot


def gpu_sample(device):
    def query(kind, columns):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "GPU-" + device,
                f"--query-{kind}={columns}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()

    fields = "utilization.gpu,clocks.sm,memory.used,memory.total,power.draw,temperature.gpu"
    values = query("gpu", fields)
    row = dict(zip(fields.split(","), (v.strip() for v in values.split(",")), strict=True))
    try:
        pids = query("compute-apps", "pid").splitlines()
        # Report only a count. Host and container PIDs can differ.
        row["compute_processes"] = sum(p.strip().isdigit() for p in pids)
        row["worker_pid_visible"] = str(os.getpid()) in {p.strip() for p in pids}
    except (OSError, subprocess.SubprocessError):
        row["compute_processes"] = None
    return row


@contextmanager
def monitor(device, samples):
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            stamp = time()
            try:
                result = gpu_sample(device)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                result = {"unavailable": type(exc).__name__}
            samples.append({"unix": stamp, **result})
            stop.wait(5)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


class Timer:
    """Current-stream intervals. Read only after the next regular synchronization."""

    timing = True

    def __init__(self):
        self.events = []
        self("start")

    def __call__(self, name):
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((name, event))

    def result(self):
        return {
            key + "_ms": x.elapsed_time(y) for (_, x), (key, y) in zip(self.events, self.events[1:])
        }


def dense_step(r, step, ema, timer=None):
    data = r.trainset[r.order[step]]
    r.check_camera(step, int(data["image_id"]))
    loss = a.s.g.compute(r, data, step, fast=True, stats=False, mark=timer)[0]
    pos, other = rates(step)
    for key, opt in r.optimizers.items():
        opt.param_groups[0]["lr"] = r.base_lr[key] * (pos if key == "means" else other)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if timer:
            timer("adam_" + key)
    if (step + 1 - FORK) % INTERVAL == 0:
        a.s.d.average(r.splats, ema, INTERVAL)
    if timer:
        timer("ema")
    return loss


def restore(r, folder, previous):
    import torch

    start = previous["updates"]
    if start == FORK:
        e.restore(r, folder / "fork.pt", FORK)
        return None
    e.restore(r, folder / "resume.pt", start)
    model = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    if model["step"] != start - 1:
        raise ValueError("Resume step mismatch")
    return {k: p.to(r.device) for k, p in model.get("live_ema", model["splats"]).items()}


def train(r, root, parent, registration, previous, source):
    import torch

    start = previous["updates"]
    ema = restore(r, source, previous)
    identity = parent["identity"]
    r.cfg.near_plane = identity["band"]
    if r.reset_steps != [3000, 6000] or "shN" not in r.optimizers:
        raise ValueError("Unexpected prefix or missing SH optimizer")
    clock = previous["seconds"]
    peak = previous["peak_bytes"]
    policy = e.Schedule("dense_growth", len(r.trainset))
    population = None if start == FORK else previous["gaussians"]
    for end in ENDS:
        if end <= start:
            continue
        folder = root / str(end)
        folder.mkdir(parents=True, exist_ok=True)
        progress, samples, profile = [], [], []
        with monitor(identity["device"], samples):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = last = perf_counter()
            left = start
            if ema is None:
                ema = {k: p.detach().clone() for k, p in r.splats.items()}
            pending = None
            for step in range(start, end):
                n = step + 1
                if step < GROW_STOP:
                    loss = e.suffix(r, policy, step, ema)
                    if n == GROW_STOP:
                        population = len(r.splats["means"])
                else:
                    # One sample per 97 updates so all EMA and sync offsets are exercised.
                    timer = Timer() if (step - GROW_STOP) % 97 == 0 else None
                    loss = dense_step(r, step, ema, timer)
                    if timer:
                        pending = step, timer
                if n % 10 and n != end:
                    continue
                torch.cuda.synchronize()
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(step)
                if pending:
                    i, timer = pending
                    profile.append(dict(step=i, camera=r.order[i], **timer.result()))
                    pending = None
                if n % 1000 == 0 or n == end:
                    now = perf_counter()
                    progress.append(
                        {
                            "start": left,
                            "end": n,
                            "seconds": now - last,
                            "unix": time(),
                            "cumulative": clock + now - begin,
                            "gaussians": len(r.splats["means"]),
                        }
                    )
                    print(
                        n,
                        "updates",
                        round(progress[-1]["cumulative"], 2),
                        "s",
                        len(r.splats["means"]),
                        "Gaussians",
                        flush=True,
                    )
                    last, left = now, n
            snapshot = endpoint_ema(r.splats, ema, end)
            torch.cuda.synchronize()
            clock += perf_counter() - begin
            peak = max(peak, torch.cuda.max_memory_allocated())

        if len(r.splats["means"]) != population or r.reset_steps != [3000, 6000]:
            raise ValueError("Topology changed during the fixed phase")
        r.scene.validate()
        if start == FORK and dict(policy.counts) != {"full": GROW_STOP - FORK}:
            raise ValueError("Unexpected sampling in the growth window")
        model = {
            "splats": snapshot,
            "raw": r.splats.state_dict(),
            "step": end - 1,
            "near_plane": r.cfg.near_plane,
            "ids": r.lineage.ids,
            "birth": r.lineage.birth,
        }
        if snapshot is not ema:
            model["live_ema"] = ema
        torch.save(a.s.d.offload(model), folder / "final.pt")
        del model, snapshot
        resume = None
        if end != ENDS[-1]:
            e.save_fork(r, folder / "resume.pt", end)
            resume = sha256(folder / "resume.pt")
        record = {
            "arm": "steady",
            "identity": identity,
            "registration": registration,
            "updates": end,
            "start": start,
            "seconds": clock,
            "prefix_seconds": parent["seconds"],
            "parent": parent["checkpoint"],
            "previous": previous["checkpoint"],
            "peak_bytes": peak,
            "gaussians": population,
            "checkpoint": sha256(folder / "final.pt"),
            "resume": resume,
            "full_updates": end - FORK,
            "shN_steps": end - FORK,
            "ema_partial": (end - FORK) % INTERVAL,
            "growth": r.strategy_state["growth_history"],
            "blocks": progress,
            "profile": profile,
            "telemetry": samples,
        }
        write_json(folder / "trained.json", record)
        (folder / "trained.sha256").write_text(sha256(folder / "trained.json"))
        previous, start = record, end
