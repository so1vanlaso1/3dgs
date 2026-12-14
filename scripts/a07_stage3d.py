"""Stage 3D. Test interlaced full-field supervision at the frozen Bonsai bridge."""

import argparse
from collections import Counter
from copy import deepcopy
from itertools import permutations
import math
import os
import random
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import a07_stage3c as c
from a07_stage3c import START, END, METRICS, stage
from run_a05_mip360 import (REPO, compiler_environment, lock, read_json, run_logged,
                            sha256, write_csv, write_json)

SOURCE = REPO / "results/a07_stage3c_bonsai"
BRIDGE = SOURCE / "bridge"
ARMS = ("cool", "fixed", "adaptive")
ORDERS = list(permutations(ARMS))
CAMERAS = 223
FIRST = START + (-START % CAMERAS)
POLISH = FIRST + 42 * CAMERAS
EMA_INTERVAL = 8
EMA_HALF_LIFE = 64


def controls():
    plan = c.controls()
    if plan != read_json(SOURCE / "protocol.json"):
        raise ValueError("Stage 3C registration changed")
    receipt = c.validate_bridge(SOURCE, plan)
    if receipt["fork_sha256"] != read_json(SOURCE / "paired/completed.json")["bridge_sha256"]:
        raise ValueError("Bridge differs from the paired Stage 3C run")
    return dict(previous=plan, bridge=receipt, arms=list(ARMS), runner=sha256(Path(__file__)),
                first=FIRST, polish=POLISH, half_life=EMA_HALF_LIFE, primary="ema",
                blocks=c.BLOCKS, interval=EMA_INTERVAL)


def priority(previous, current):
    """Estimate lost gradient direction from relative high-frequency residual energy."""
    if len(current) != 4 or any(len(q) != 3 or any(x < 0 or not math.isfinite(x) for x in q)
                               for q in current):
        raise ValueError("Invalid regional evidence")
    weighted_edges = 0.
    for i, (rgb, edge, _) in enumerate(current):
        # High relative residual detail makes the wider SSIM footprint risky.
        gain = 0.
        if previous is not None:
            old = previous[i]
            gain = mean((old[k] - current[i][k]) / (old[k] + 1e-10) for k in range(2))
        # Give a deteriorating region a stronger recovery bonus.
        bonus = min(.5, max(gain, -2 * gain))
        weighted_edges += edge * (1 + bonus)
    relative = weighted_edges / (sum(q[0] for q in current) + 1e-10)
    return relative / math.sqrt(1 + sum(q[2] for q in current))


class Schedule:
    """One full anchor per six epochs. Two more epochs share a fixed dense budget."""
    def __init__(self, arm):
        self.arm = arm
        self.history, self.scores, self.visits = {}, {}, Counter()
        self.rows = []
        self.dense = set()

    def choose(self, step, camera):
        phase, reason = -1, "full"
        if self.arm != "cool" and FIRST <= step < POLISH:
            epoch, offset = divmod(step - FIRST, CAMERAS)
            slot = epoch % 6
            if slot == 0:
                reason = "anchor"
            else:
                if slot in (2, 4) and offset == 0:
                    indices = list(range(CAMERAS))
                    random.Random(42 + epoch).shuffle(indices)
                    if self.arm == "adaptive":
                        if len(self.scores) != CAMERAS:
                            raise ValueError("Missing training camera evidence")
                        indices.sort(key=self.scores.__getitem__, reverse=True)
                    self.dense = set(indices[:CAMERAS // 2])
                if slot in (2, 4) and camera in self.dense:
                    reason = "correction"
                else:
                    reason = "interlaced"
                    phase = (0, 3, 1, 2)[(camera + self.visits[camera]) % 4]
                    self.visits[camera] += 1
        self.rows.append(dict(step=step, camera=camera, phase=phase, reason=reason))
        measure = self.arm == "adaptive" and reason in ("anchor", "correction")
        return phase, measure

    def observe(self, camera, sample):
        self.scores[camera] = priority(self.history.get(camera), sample)
        self.history[camera] = sample
        self.rows[-1]["evidence"] = sample


def replay(arm, rows, order):
    policy = Schedule(arm)
    if len(rows) != END - START:
        raise ValueError("Incomplete schedule")
    for step, row in enumerate(rows, START):
        camera = order[step - stage.FORK]
        _, measure = policy.choose(step, camera)
        if measure:
            policy.observe(camera, row["evidence"])
        if policy.rows[-1] != row:
            raise ValueError(f"Invalid {arm} decision at {step}")
    counts = Counter(row["reason"] for row in rows)
    if arm != "cool" and counts != dict(full=633, anchor=1561, correction=1554, interlaced=6251):
        raise ValueError(f"Unexpected coverage {counts}")
    return counts


def phase_camera(data, phase):
    """Sample (2i+x,2j+y) at native pixel centers. No image interpolation."""
    if phase not in range(4):
        raise ValueError("Invalid phase")
    x, y = phase % 2, phase // 2
    k = data["K"].clone()
    k[:2] *= .5
    k[0, 2] += .25 - .5*x
    k[1, 2] += .25 - .5*y
    return k, data["image"][y::2, x::2]


def backward(runner, data, phase, measure=False):
    import torch
    from gsplat.losses import l1_loss, ssim_loss

    if "mask" in data or "exposure" in data:
        raise ValueError("Expected unmasked Bonsai RGB")
    # The blur is a variance in pixel units. Scale it with the squared focal length.
    if phase == -1:
        k, image, eps = data["K"], data["image"], .3
    else:
        k, image = phase_camera(data, phase)
        eps = .075
    h, w = image.shape[:2]
    pixels = image[None].to(runner.device).float() / 255
    colors, _, info = runner.stage.render(
        runner.scene.id, camtoworlds=data["camtoworld"][None].to(runner.device),
        Ks=k[None].to(runner.device), width=w, height=h, sh_degree=3, eps2d=eps,
        near_plane=runner.cfg.near_plane, far_plane=runner.cfg.far_plane)
    stats = c.evidence(colors, pixels, info) if measure else None
    loss = torch.lerp(l1_loss(colors, pixels).mean(),
                      ssim_loss(colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2)),
                      runner.cfg.ssim_lambda)
    loss.backward()
    return loss.detach(), colors.detach(), stats


def worker(root, plan, checking):
    for directory in (REPO, REPO / "examples"):
        sys.path.insert(0, str(directory))
    import torch
    from a05_mip360_worker import Config

    old = plan["previous"]
    spec = old["spec"]
    if (str(torch.cuda.get_device_properties(0).uuid) != spec["device_uuid"]
            or torch.__version__ != spec["torch"] or torch.version.cuda != spec["cuda"]):
        raise RuntimeError("GPU or runtime changed")
    strategy_type, runner_type = stage.worker_types()
    cfg = read_json(Path(spec["config"]))
    cfg.update(strategy=strategy_type(**cfg["strategy"]), data_dir=spec["data"],
               result_dir=str(root / "setup"), record_experiment=False, timed_eval_seconds=[])
    runner = runner_type(Config(**cfg), "a3", spec, old["prefix_runner_sha256"])
    try:
        if (sha256(runner.output / "camera_order.json") != old["order_sha256"]
                or sha256(runner.output / "development_split.json") != old["split_sha256"]):
            raise RuntimeError("Camera order or split changed")
        state = stage.load_fork(BRIDGE / "fork.pt")
        if state["next_step"] != START or len(state["ids"]) != plan["bridge"]["gaussians"]:
            raise ValueError("Incorrect starting state")
        for k, p in runner.splats.items():
            p.data = state["splats"][k].to(runner.device)
        runner.scene.component_index = state["component_index"].to(runner.device)
        runner.scene.validate()
        sched = torch.optim.lr_scheduler.ExponentialLR(runner.optimizers["means"], .01 ** (1 / END))
        for k, opt in runner.optimizers.items():
            opt.load_state_dict(state["optimizers"][k])
        sched.load_state_dict(state["schedulers"][0])
        ids, birth = state["ids"], state["birth"]
        del state
        runner.trainset.preload_images(num_workers=runner.cfg.image_cache_workers)
        if checking:
            before = offload(c.capture(runner, sched))
            check(runner, root)
            paired(runner, sched, root, ids, birth, dry=True)
            for k, p in runner.splats.items():
                if (not torch.equal(p.cpu(), before["splats"][k])
                        or runner.optimizers[k].state[p]["step"].item() != START):
                    raise RuntimeError(f"Unexpected update for {k}")
            # Exercise the eval paths in temporary storage only.
            evals = {"cool": dict(raw=[], ema=[])}
            evaluate(runner, root / "paired", "cool", before["splats"], evals, START,
                     0., None, ids, birth)
            for group in evals["cool"].values():
                for m in METRICS:
                    if abs(group[0][m] - plan["bridge"]["evaluations"][-1][m]) > 1e-5:
                        raise ValueError(f"Bridge {m} failed reproduction")
            print("Frozen bridge, branch swaps and both evaluation paths passed")
        else:
            paired(runner, sched, root, ids, birth)
    finally:
        runner.writer.close()


def check(runner, root):
    """Compare selected pixels and gradients to the full camera with frozen weights."""
    import torch
    from torch.nn.functional import cosine_similarity

    rows = []
    # Keep the original two warmups and 12 paired cameras, then cover all others.
    first = runner.order[START:START+14]
    indices = first + sorted(set(range(CAMERAS)) - set(first[2:]))
    for i, index in enumerate(indices):
        data = runner.trainset[index]
        runner.splats.zero_grad(set_to_none=True)
        _, reference, stats = backward(runner, data, -1, measure=True)
        sample = stats.tolist()
        ref = {k: p.grad for k, p in runner.splats.items()}
        # Offset the probe by one phase from the initial exploratory audit.
        names = [-1, (i + 1) % 4, -2]
        for mode in ORDERS[i % 6]:
            phase = dict(zip(ARMS, names))[mode]
            if i >= 14 and phase == -2:
                continue
            row = dict(camera=index, mode={-1:"full", -2:"crop"}.get(phase, "phase"), phase=phase,
                       priority=priority(None, sample), cost=sum(q[2] for q in sample),
                       rgb=mean(q[0] for q in sample), edge=mean(q[1] for q in sample))
            runner.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start = perf_counter()
            if phase == -2:
                loss, image = c.backward(runner, c.crop(data, i % 4), START)
            elif phase == -1:
                loss, image = c.backward(runner, data, START)
            else:
                loss, image, _ = backward(runner, data, phase)
            torch.cuda.synchronize()
            row["ms"] = 1000 * (perf_counter() - start)
            if phase >= 0:
                expected = reference[:, phase//2::2, phase%2::2]
                row["mae"] = (image - expected).abs().mean().item()
            if not torch.isfinite(loss):
                raise ValueError("Invalid loss")
            for k, p in runner.splats.items():
                row[k] = cosine_similarity(ref[k].flatten(), p.grad.flatten(), dim=0).item()
                if not math.isfinite(row[k]):
                    raise ValueError(f"Invalid {k} gradient")
            if i >= 2:
                rows.append(row)
            runner.splats.zero_grad(set_to_none=True)
        del ref
    write_csv(root / "probe.csv", rows)
    for mode in ("full","crop","phase"):
        selected = [r for r in rows[:36] if r["mode"] == mode]
        print(mode, {k: round(median(r[k] for r in selected), 6) for k in ("ms", *runner.splats)})
    thin = sorted((r for r in rows if r["mode"] == "phase"), key=lambda r: -r["priority"])
    if len(set(r["camera"] for r in thin)) != CAMERAS:
        raise ValueError("Incomplete training camera audit")
    print("Top and bottom priority mean gradient cosine",
          [mean(mean(r[k] for k in runner.splats) for r in group)
           for group in (thin[:CAMERAS//2], thin[CAMERAS//2:])])
    print("Maximum mean pixel mismatch", max(r.get("mae", 0) for r in rows))
    if any(r.get("mae", 0) >= 1e-4 or (r["mode"] == "full" and
           min(r[k] for k in runner.splats) < .999) for r in rows):
        raise ValueError("Misaligned projection or dense gradient mismatch")


def environment():
    compiler_environment(os.environ)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    for key, default in dict(TORCH_CUDA_ARCH_LIST="7.5", NUM_CHANNELS="3,4", MAX_JOBS="6",
                             OMP_NUM_THREADS="6", TQDM_MININTERVAL="30",
                             TORCH_EXTENSIONS_DIR=str(REPO / ".cache/torch_extensions"),
                             TORCH_HOME=str(REPO / ".cache/torch")).items():
        os.environ.setdefault(key, default)



def blocks():
    # Rotate the arm order between groups to avoid aliasing the coverage cycle.
    for i, (start, stop, _) in enumerate(c.blocks()):
        yield start, stop, ORDERS[(i + i // 6) % 6]


def offload(value):
    """Keep inactive branches off the 6 GiB GPU, including their Adam moments."""
    import torch

    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: offload(v) for k, v in value.items()}
    if isinstance(value, list):
        return [offload(v) for v in value]
    return deepcopy(value)


def average(splats, ema, elapsed):
    import torch

    with torch.no_grad():
        for name, p in splats.items():
            ema[name].lerp_(p, 1 - 2 ** (-elapsed / EMA_HALF_LIFE))


def evaluate(runner, folder, arm, ema, evaluations, update, seconds, target, ids, birth):
    """Score the raw model and its running average at exactly the same training time."""
    import torch

    raw = {k: p.detach().clone() for k, p in runner.splats.items()}
    try:
        for kind, weights in (("raw", raw), ("ema", ema)):
            runner.splats.load_state_dict(weights)
            path = folder / arm / kind
            runner.output = path
            runner.evaluations = evaluations[arm][kind]
            runner.eval(update - 1, stage=f"time{target}" if target else "val",
                        save_images=not target and update == END and kind == "ema",
                        train_seconds=seconds, target_seconds=target)
            if not target and update == END:
                if any(not torch.isfinite(p).all() for p in weights.values()):
                    raise FloatingPointError(f"Invalid {arm}/{kind} weights")
                torch.save(dict(step=update-1, splats=weights, ids=ids, birth=birth), path / "final.pt")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    finally:
        runner.splats.load_state_dict(raw)


def paired(runner, sched, root, ids, birth, dry=False):
    import torch

    folder = root / "paired"
    folder.mkdir()
    states, policies, evaluations = {}, {}, {}
    initial = offload(c.capture(runner, sched))
    for arm in ARMS:
        for kind in ("raw", "ema"):
            for sub in ("stats", "renders"):
                (folder / arm / kind / sub).mkdir(parents=True)
        states[arm] = (deepcopy(initial), deepcopy(initial["splats"]))
        policies[arm] = Schedule(arm)
        evaluations[arm] = dict(raw=[], ema=[])
    del initial
    base = {k: opt.param_groups[0]["lr"] for k, opt in runner.optimizers.items()}
    clocks = dict.fromkeys(ARMS, 0.)
    targets = dict.fromkeys(ARMS, 60)
    ledger = []
    schedule = [(FIRST, FIRST+2, ORDERS[0]), (FIRST+CAMERAS, FIRST+CAMERAS+2, ORDERS[-1])] if dry else blocks()
    for start, stop, order in schedule:
        for position, arm in enumerate(order):
            state, shadow = states.pop(arm)
            c.restore(runner, sched, state)
            ema = {k: t.to(runner.device) for k, t in shadow.items()}
            del state, shadow
            for k, opt in runner.optimizers.items():
                p = runner.splats[k]
                if (opt.param_groups[0]["params"][0] is not p
                        or opt.state[p]["exp_avg"].device != p.device
                        or opt.state[p]["step"].item() != (START if dry else start)):
                    raise ValueError(f"Incorrect optimizer state for {k} at {start}")
            policy = policies[arm]
            before = clocks[arm]
            torch.cuda.synchronize()
            tic = perf_counter()
            for step in range(start, stop):
                index = runner.order[step]
                data = runner.trainset[index]
                runner.check_camera(step, data["image_id"])
                phase, measure = policy.choose(step, index)
                loss, _, stats = backward(runner, data, phase, measure)
                if measure:
                    policy.observe(index, stats.tolist())
                factor = c.rate("cool", step)
                for k, opt in runner.optimizers.items():
                    if k != "means":
                        opt.param_groups[0]["lr"] = base[k] * factor
                    if not dry:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                if not dry:
                    sched.step()
                update = step + 1
                elapsed = (update - START) % EMA_INTERVAL
                if not elapsed or update == END or dry:
                    average(runner.splats, ema, elapsed or EMA_INTERVAL)
                milestone = update in (25000, END)
                if update % 10 and update != stop and not milestone:
                    continue
                torch.cuda.synchronize()
                now = perf_counter()
                clocks[arm] += now - tic
                tic = now
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"Nonfinite loss at {update}")
                if clocks[arm] >= targets[arm] or milestone:
                    if clocks[arm] >= targets[arm]:
                        evaluate(runner, folder, arm, ema, evaluations, update, clocks[arm],
                                 targets[arm], ids, birth)
                        targets[arm] += 60
                    if milestone:
                        evaluate(runner, folder, arm, ema, evaluations, update, clocks[arm],
                                 None, ids, birth)
                    torch.cuda.synchronize()
                    tic = perf_counter()
            ledger.append(dict(arm=arm, start=start, stop=stop, position=position,
                               seconds=clocks[arm]-before))
            if stop != END:
                states[arm] = (offload(c.capture(runner, sched)), offload(ema))
            del ema
        write_csv(folder / "blocks.csv", ledger)
        print("Through", stop, {k: round(v, 2) for k, v in clocks.items()}, flush=True)
    if dry:
        return
    write_json(folder / "decisions.json", {a: p.rows for a, p in policies.items()})
    write_json(folder / "completed.json", dict(
        bridge_sha256=sha256(BRIDGE / "fork.pt"), seconds=clocks, evaluations=evaluations,
        checkpoints={a: {v: sha256(folder / a / v / "final.pt") for v in evaluations[a]}
                     for a in ARMS}))


def validate_views(path, samples, reference, bridge, seconds):
    result = {}
    last_time, last_update = 0., START
    for sample in samples:
        target = sample.get("target_seconds")
        t, update = sample["training_seconds"], sample["updates"]
        key = ("seconds", target) if target else ("updates", update)
        stats = path / f"time_{target:04}" if target else path
        views = stage.csv_rows(stats / "stats" / f"views_{update}.csv")
        if (len(views) != 32 or len(reference) != 32 or key in result
                or {r["name"]: r["decoded_rgb_sha256"] for r in views} != reference
                or sample["gaussians"] != bridge["gaussians"] or sample["views"] != 32
                or not last_time <= t <= seconds or not last_update <= update <= END
                or (target and not 0 <= t - target < 5)):
            raise ValueError(f"Invalid evaluation {key} at {path}")
        for metric in (*METRICS, "lpips_alex"):
            value = mean(float(v[metric]) for v in views)
            if not math.isfinite(value) or not math.isclose(value, sample[metric], abs_tol=1e-7):
                raise ValueError(f"Incorrect {metric} for {path} at {key}")
        result[key] = sample
        last_time, last_update = t, update
    required = {("seconds", t) for t in range(60, int(seconds)+1, 60)}
    if (set(result) != required | {("updates", 25000), ("updates", END)}
            or result["updates", END]["training_seconds"] != seconds):
        raise ValueError("Incomplete evaluations")
    return result


def compare(samples, times, shared):
    comparisons, report = [], {}
    pairs = [("adaptive", "cool"), ("fixed", "cool"), ("adaptive", "fixed")]
    for kind in ("ema", "raw"):
        for a, b in pairs:
            left, right = samples[a][kind], samples[b][kind]
            timed = []
            for key in sorted(left.keys() & right.keys()):
                delta = {m: left[key][m] - right[key][m] for m in METRICS}
                win = all(v < 0 if m == "lpips_vgg" else v > 0 for m, v in delta.items())
                comparisons.append(dict(model=kind, candidate=a, control=b, kind=key[0],
                                        target=key[1], joint_win=win, **delta))
                if key[0] == "seconds":
                    timed.append(win)
            faster = sum(x < y for x, y in zip(times[a], times[b], strict=True))
            x, y = sum(times[a]), sum(times[b])
            majority = len(timed) >= 3 and sum(timed) > len(timed)/2
            report[f"{kind}_{a}_vs_{b}"] = dict(
                suffix_saving=1-x/y, total_saving=(y-x)/(shared+y), faster_blocks=faster,
                joint_wins=sum(timed), common_targets=len(timed), quality_majority=majority,
                pilot_pass=majority and faster > c.BLOCKS/2 and x < y)
    return report, comparisons


def score(root, plan):
    bridge = plan["bridge"]
    folder = root / "paired"
    run = read_json(folder / "completed.json")
    ledger = stage.csv_rows(folder / "blocks.csv")
    expected = [(a, s, e, i) for s, e, order in blocks() for i, a in enumerate(order)]
    if (run["bridge_sha256"] != bridge["fork_sha256"]
            or sha256(root / "setup/development_split.json") != bridge["split_sha256"]
            or sha256(root / "setup/camera_order.json") != plan["previous"]["order_sha256"]
            or [(r["arm"], int(r["start"]), int(r["stop"]), int(r["position"]))
                for r in ledger] != expected):
        raise ValueError("Invalid paired experiment")
    decisions = read_json(folder / "decisions.json")
    order = read_json(BRIDGE / "camera_order.json")
    counts = {a: replay(a, decisions[a], order) for a in ARMS}
    reassigned = sum(r["reason"] == "correction" and s["reason"] != "correction"
                     for r, s in zip(decisions["adaptive"], decisions["fixed"], strict=True))
    shared = plan["previous"]["prefix_seconds"] + bridge["elapsed_seconds"]
    ref = stage.csv_rows(c.prior.BASE / "a3/stats/views_30000.csv")
    reference = {r["name"]: r["decoded_rgb_sha256"] for r in ref}
    times, samples, quality = {}, {}, []
    for a in ARMS:
        times[a] = [float(r["seconds"]) for r in ledger if r["arm"] == a]
        seconds = run["seconds"][a]
        if (not all(t > 0 and math.isfinite(t) for t in times[a])
                or not math.isclose(sum(times[a]), seconds)):
            raise ValueError(f"Invalid clock for {a}")
        samples[a] = {}
        for kind in ("raw", "ema"):
            path = folder / a / kind
            if sha256(path / "final.pt") != run["checkpoints"][a][kind]:
                raise ValueError(f"Changed checkpoint for {a}/{kind}")
            records = run["evaluations"][a][kind]
            samples[a][kind] = validate_views(path, records, reference, bridge, seconds)
            quality.extend(dict(arm=a, model=kind, total_minutes=(shared+r["training_seconds"])/60,
                                **r) for r in records)
        for key, r in samples[a]["raw"].items():
            avg = samples[a]["ema"][key]
            if any(r[k] != avg[k] for k in ("training_seconds", "updates")):
                raise ValueError("Unpaired EMA and raw measurements")
    report, differences = compare(samples, times, shared)
    report.update(counts=counts, corrections_reassigned=reassigned,
                  adaptive_pass=(report["ema_adaptive_vs_cool"]["pilot_pass"]
                                 and report["ema_adaptive_vs_fixed"]["pilot_pass"]))
    write_csv(root / "quality.csv", quality)
    write_csv(root / "differences.csv", differences)
    write_json(root / "summary.json", report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", action="store_true", help="Run paired continuations and score")
    modes.add_argument("--score", action="store_true")
    modes.add_argument("--check", action="store_true", help="Frozen-weight checks only")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.out.resolve()
    for source in (SOURCE, c.prior.SOURCE, REPO / "results/a07_stage3_bonsai",
                   REPO / "results/a07_stage3b_bonsai"):
        if root == source or source in root.parents:
            raise ValueError("Keep previous experiments separate")
    plan = controls()
    protocol = root / "protocol.json"
    if args.worker or args.score or protocol.exists():
        if read_json(protocol) != plan:
            raise ValueError("Stage 3D registration changed. Use a fresh directory.")
    if args.worker:
        worker(root, plan, False)
        return
    if not args.score:
        environment()
    with lock(root / ".stage3d.lock"):
        if args.check:
            with TemporaryDirectory() as temp:
                worker(Path(temp), plan, True)
                write_csv(root / "probe.csv", stage.csv_rows(Path(temp) / "probe.csv"))
            return
        if not protocol.exists():
            if any(p.name not in (".stage3d.lock", "probe.csv", "probe_initial.csv") for p in root.iterdir()):
                raise ValueError("Choose an empty Stage 3D output directory")
            write_json(protocol, plan)
        if read_json(protocol) != plan:
            raise ValueError("Registration changed")
        paired_dir = root / "paired"
        if args.run and not (paired_dir / "completed.json").exists():
            if paired_dir.exists():
                paired_dir.rename(root / f"interrupted_{uuid4().hex[:8]}")
            print("Starting Stage 3D from the Stage 3C bridge", flush=True)
            run_logged([sys.executable, "-u", str(Path(__file__).resolve()), str(root), "--worker"],
                       os.environ.copy(), root / "paired.log")
        score(root, plan)


if __name__ == "__main__":
    main()
