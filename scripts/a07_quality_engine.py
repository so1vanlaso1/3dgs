"""A07 quality experiment. One isolated process per scene and arm."""

import math
import random
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import a07_generalize as a
from run_a05_mip360 import REPO, read_json, sha256, write_json

FORK = a.g.FORK
END = a.g.END
GROW_STOP = 12000
# The reference for each contrast is registered before looking at scores.
CONTRAST = {
    "uniform": "a0",
    "dense": "uniform",
    "patch": "uniform",
    "hybrid": "uniform",
    "scorefull": "uniform",
    "growth": "scorefull",
    "dense_growth": "dense",
    "native": "uniform",
    "uncool": "uniform",
    "long": "uniform",
}
ARMS = ("a0", "prefix", *CONTRAST)
GROW = ("growth", "dense_growth")
CONFIG = Path(__file__).with_name("a07_quality_config.json")


def end_step(arm):
    if arm == "prefix":
        return FORK
    return a.stage.END if arm in ("long", "a0") else END


def quadrant(data, phase):
    """Same number of pixels as a 2x2 phase, but keep native SSIM neighborhoods."""
    if phase not in range(4):
        raise ValueError(phase)
    h, w = data["image"].shape[:2]
    y = (h + 1) // 2
    x = (w + 1) // 2
    left, right = (x, w) if phase % 2 else (0, x)
    top, bottom = (y, h) if phase // 2 else (0, y)
    k = data["K"].clone()
    k[0, 2] -= left
    k[1, 2] -= top
    return {**data, "image": data["image"][top:bottom, left:right], "K": k}


class Schedule:
    def __init__(self, arm, n):
        a.configure(n)
        self.arm = arm
        self.stop = end_step(arm)
        # Only the long arm extends the six-epoch policy and cooling horizon.
        a.g.POLISH = self.stop - 3 * n
        self.uniform = a.g.Policy("uniform")
        self.counts = Counter()
        self.visits = Counter()

    def choose(self, step, camera):
        phase, _ = self.uniform.choose(step, camera)
        if self.arm in ("dense", "dense_growth") or (
            self.arm in ("growth", "scorefull") and step < GROW_STOP and step % 10 == 0
        ):
            phase = -1
        if phase < 0:
            mode = "full"
        else:
            # Alternate blocks of four visits so both sample patterns cycle completely.
            patch = self.arm == "patch" or (
                self.arm == "hybrid" and (camera + self.visits[camera] // 4) % 2 == 0
            )
            self.visits[camera] += 1
            mode = "patch" if patch else "phase"
        self.counts[mode] += 1
        self.uniform.rows[-1].update(mode=mode, phase=phase)
        return mode, phase

    def rates(self, step):
        if self.arm == "long":
            f = (step - FORK) / (self.stop - FORK - 1)
            return 0.01 ** (0.3 + 0.7 * f), 0.6 + 0.4 * math.cos(math.pi * f)
        pos, other = a.g.rates(step)
        return pos, 1.0 if self.arm == "uncool" else other


def save_fork(r, path, step):
    import numpy as np
    import torch

    name, keys, pos, gauss, spare = np.random.get_state()
    state = {
        "step": step,
        "splats": r.splats.state_dict(),
        "optimizers": {k: o.state_dict() for k, o in r.optimizers.items()},
        "scheduler": r.scheduler.state_dict(),
        "strategy": r.strategy_state,
        "component_index": r.scene.component_index,
        "ids": r.lineage.ids,
        "birth": r.lineage.birth,
        "next_id": r.lineage.next_id,
        "resets": r.reset_steps,
        "rng": {
            "python": random.getstate(),
            "numpy": (name, torch.from_numpy(keys.astype("int64")), pos, gauss, spare),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(r.device),
        },
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(r, path, step):
    import torch

    state = a.stage.load_fork(path)
    if state["step"] != step or (step == FORK and state["resets"] != [3000, 6000]):
        raise ValueError("Invalid prefix")
    for k, p in r.splats.items():
        p.data = state["splats"][k].to(r.device)
        r.optimizers[k].load_state_dict(state["optimizers"][k])
    r.scheduler.load_state_dict(state["scheduler"])
    r.strategy_state = {
        k: v.to(r.device) if torch.is_tensor(v) else v for k, v in state["strategy"].items()
    }
    r.scene.component_index = state["component_index"].to(r.device)
    r.lineage.ids = state["ids"].to(r.device)
    r.lineage.birth = state["birth"].to(r.device)
    r.lineage.next_id = state["next_id"]
    r.reset_steps = state["resets"]
    r.scene.validate()
    r.random_state = state["rng"]
    r.restore_random_state()


def suffix(r, schedule, step, ema, dry=False):
    camera = r.order[step]
    data = r.trainset[camera]
    r.check_camera(step, int(data["image_id"]))
    mode, phase = schedule.choose(step, camera)
    stats = schedule.arm in GROW and step < GROW_STOP
    if mode == "patch":
        data = quadrant(data, phase)
        phase = -1
    loss, rgb, info = a.s.g.compute(r, data, step, phase, fast=True, stats=stats)
    del rgb, info
    if dry:
        r.splats.zero_grad(set_to_none=True)
        return loss
    pos, other = schedule.rates(step)
    for k, opt in r.optimizers.items():
        opt.param_groups[0]["lr"] = r.base_lr[k] * (pos if k == "means" else other)
        opt.step()
        opt.zero_grad(set_to_none=True)
    if stats and step % 100 == 0:
        # Same A06 edit, no opacity resets. Never average across changed row identities.
        strategy = r.cfg.strategy
        r.lineage.step = step
        args = (r.splats, r.optimizers, r.strategy_state, step)
        strategy._grow_gs(*args, scene=r.lineage)
        strategy._prune_gs(*args, scene=r.lineage)
        for k in ("grad2d", "count"):
            r.strategy_state[k].zero_()
        ema.clear()
        ema.update({k: p.detach().clone() for k, p in r.splats.items()})
    elapsed = (step + 1 - FORK) % a.s.d.EMA_INTERVAL
    if not elapsed or step + 1 == schedule.stop:
        a.s.d.average(r.splats, ema, elapsed or a.s.d.EMA_INTERVAL)
    return loss


def preflight(r, folder, band, initial):
    import torch

    save_fork(r, folder / "dry.pt", 0)
    restore(r, folder / "dry.pt", 0)
    losses = [a.baseline(r, 0, True), a.s.visit(r, 3310, True)]
    for arm in CONTRAST:
        r.cfg.near_plane = 0.01 if arm == "native" else band
        policy = Schedule(arm, len(r.trainset))
        for i in (FORK, a.g.FIRST + a.g.N, policy.stop - 1):
            losses.append(suffix(r, policy, i, None, True))
    if (
        not all(torch.isfinite(x) for x in losses)
        or a.s.fingerprint(r.splats) != initial
        or any(o.state for o in r.optimizers.values())
    ):
        raise RuntimeError("Frozen preflight failed")
    print("Frozen check passed", band)


def train(r, folder, arm, identity, setup):
    import torch

    branched = arm in CONTRAST
    end = end_step(arm)
    prefix_time = 0.0
    parent = None
    if branched:
        prefix = folder.parent / "prefix"
        rec = read_json(prefix / "completed.json")
        parent = sha256(prefix / "fork.pt")
        if rec["identity"] != identity or rec["checkpoint"] != parent:
            raise ValueError("Fork identity or checkpoint changed")
        restore(r, prefix / "fork.pt", FORK)
        prefix_time = rec["seconds"]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    if branched:
        policy = Schedule(arm, len(r.trainset))
        r.cfg.near_plane = 0.01 if arm == "native" else identity["band"]
        ema = {k: p.detach().clone() for k, p in r.splats.items()}
    for step in range(FORK if branched else 0, end):
        if arm == "a0":
            loss = a.baseline(r, step)
        elif arm == "prefix":
            loss = a.s.visit(r, step)
        else:
            loss = suffix(r, policy, step, ema)
        if (step + 1) % 10 == 0 or step + 1 == end:
            torch.cuda.synchronize()
            if not math.isfinite(loss.item()):
                raise FloatingPointError(step)
            if (step + 1) % 1000 == 0 or step + 1 == end:
                print(
                    step + 1,
                    end,
                    round(prefix_time + perf_counter() - tic, 2),
                    len(r.splats["means"]),
                    flush=True,
                )
    seconds = prefix_time + perf_counter() - tic + (setup if arm == "prefix" else 0)
    peak = torch.cuda.max_memory_allocated()
    if branched:
        peak = max(peak, rec["peak_bytes"])
        write_json(folder / "decisions.json", policy.uniform.rows)
    r.scene.validate()
    hist = r.strategy_state["growth_history"]
    stop = 20001 if arm == "a0" else GROW_STOP if arm in GROW else FORK
    if [row["step"] for row in hist] != list(range(600, stop, 100)):
        raise ValueError("Incorrect growth cadence")
    write_json(folder / "growth.json", hist)
    if arm == "prefix":
        path = folder / "fork.pt"
        save_fork(r, path, FORK)
    else:
        path = folder / "final.pt"
        model = {
            "splats": ema if branched else r.splats.state_dict(),
            "step": end - 1,
            "near_plane": r.cfg.near_plane,
            "ids": r.lineage.ids,
            "birth": r.lineage.birth,
        }
        if branched:
            model["raw"] = r.splats.state_dict()
        torch.save(a.s.d.offload(model), path)
    return {
        "arm": arm,
        "identity": identity,
        "updates": end,
        "seconds": seconds,
        "peak_bytes": peak,
        "checkpoint": sha256(path),
        "parent": parent,
        "prefix_seconds": prefix_time,
        "counts": dict(policy.counts) if branched else {},
    }


def evaluate(r, folder, rec):
    import torch

    for opt in r.optimizers.values():
        opt.state.clear()
    r.strategy_state.clear()
    r.cfg.strategy.absgrad = False
    torch.cuda.empty_cache()
    model = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    rows = {}
    with torch.no_grad():
        for mode in ["native", "clip"] if rec["arm"] == "a0" else ["native", "clip", "raw_clip"]:
            for k, p in r.splats.items():
                p.data = model["raw" if mode == "raw_clip" else "splats"][k].to(r.device)
                if not torch.isfinite(p).all():
                    raise FloatingPointError(k)
            plane = 0.01 if mode == "native" else rec["identity"]["band"]
            rows[mode] = a.evaluate(r, folder, mode, plane, rec["updates"], rec["seconds"])
    return rows


def worker(root, scene, arm, dry=False):
    import torch

    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    a.stage.A06_ARCHIVE = root / "inputs"
    registration = root / ("preflight.json" if dry else "protocol.json")
    protocol = read_json(registration)
    job = protocol["jobs"][scene]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if device != job["device"]:
        raise ValueError("Wrong physical GPU")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) if dry else root / scene / arm
        folder.mkdir(parents=True, exist_ok=True)
        r = a.runner(folder, job, scene, "a0" if arm == "a0" else "uniform")
        try:
            tic = perf_counter()
            band = a.g.probe.fitting_band(r)
            setup = perf_counter() - tic
            identity = {
                "scene": scene,
                "device": device,
                "torch": str(torch.__version__),
                "band": band,
                "initial": a.s.fingerprint(r.splats),
                "order": r.camera_sha,
                "protocol": sha256(registration),
            }
            if dry:
                preflight(r, folder, band, identity["initial"])
                return
            path = folder / "trained.json"
            if not path.exists():
                r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
                a.s.g.compute(r, r.trainset[r.order[0]], 0)
                r.splats.zero_grad(set_to_none=True)
                write_json(path, train(r, folder, arm, identity, setup))
            rec = read_json(path)
            model = "fork.pt" if arm == "prefix" else "final.pt"
            if (
                rec["identity"] != identity
                or rec["arm"] != arm
                or rec["checkpoint"] != sha256(folder / model)
            ):
                raise ValueError("Inconsistent saved training state")
            if arm == "prefix":
                a.stage.load_fork(folder / model)
            else:
                rec["rows"] = evaluate(r, folder, rec)
            write_json(folder / "completed.json", rec)
        finally:
            r.writer.close()
