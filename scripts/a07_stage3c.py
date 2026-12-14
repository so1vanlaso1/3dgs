"""Stage 3C. Paired Bonsai continuations from one post-pruning A3 state."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from itertools import permutations
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import a07_stage2 as stage
import a07_stage3 as prior
from run_a05_mip360 import (REPO, compiler_environment, lock, read_json, run_logged,
                            sha256, write_csv, write_json)

START, END = 20_001, stage.END
POLISH = 29_000
ARMS = ("dense", "cool", "regional")
ORDERS = list(permutations(ARMS))
BLOCKS = 42
METRICS = stage.METRICS


def controls():
    plan, receipts = prior.controls()
    if plan != read_json(REPO / "results/a07_stage3_bonsai/protocol.json"):
        raise RuntimeError("Changed Stage 3 registration")
    plan.update(paired_sha256=sha256(Path(__file__)), arms=list(ARMS), start=START,
                blocks=BLOCKS, polish=POLISH, split_sha256=receipts["a3"]["split_sha256"],
                order_sha256=sha256(prior.BASE / "a3/camera_order.json"))
    return plan


def blocks():
    for i in range(BLOCKS):
        yield (START + i * (END - START) // BLOCKS,
               START + (i + 1) * (END - START) // BLOCKS, ORDERS[i % len(ORDERS)])


def evidence(colors, pixels, info):
    """Quadrant RGB and gradient errors, plus actual binned tile intersections."""
    import torch

    residual = colors[0].detach().clamp(0, 1) - pixels[0]
    offsets = info["isect_offsets"][0]
    flat = offsets.flatten()
    counts = torch.diff(flat, append=flat.new_full((1,), info["flatten_ids"].numel())).view_as(offsets)
    costs = torch.stack([q.sum() for row in counts.tensor_split(2) for q in row.tensor_split(2, 1)])
    errors = torch.stack([prior.errors(q) for row in residual.tensor_split(2)
                          for q in row.tensor_split(2, 1)])
    return torch.cat((errors, costs[:, None]), dim=1)


def decide(old, new, history):
    """Rank complementary splits. Broad local damage instead triggers dense recovery."""
    if len(new) != 4 or any(len(q) != 3 or any(not math.isfinite(x) or x < 0 for x in q)
                            for q in new):
        raise ValueError("Bad regional evidence")
    gains = [[(a[j] - b[j]) / max(a[j], 1e-10) for j in range(2)] for a, b in zip(old, new)]
    smoothed = [0.5 * h + 0.5 * max(-0.25, min(0.25, mean(g))) for h, g in zip(history, gains)]
    if any(max(g) < -0.15 for g in gains):
        return [], smoothed
    avg = [mean(q[j] for q in new) + 1e-10 for j in range(3)]
    scores = []
    for (rgb, edge, cost), trend in zip(new, smoothed):
        difficulty = 0.5 * (rgb / avg[0] + edge / avg[1])
        scores.append(difficulty * (1 + 2 * trend) / (0.5 + 0.5 * cost / avg[2]))
    # Left / right or top / bottom. Select the more informative contrast.
    sides = [scores[0] + scores[2], scores[1] + scores[3],
             scores[0] + scores[1], scores[2] + scores[3]]
    first = max(range(4), key=sides.__getitem__)
    return [first, first ^ 1], smoothed


def crop(data, side):
    # Align the origin to a 16-pixel tile and retain SSIM context at the seam.
    axis = side // 2
    dim = 1 - axis
    size = data["image"].shape[dim]
    middle = round(size / 32) * 16
    start, stop = (middle - 16, size) if side % 2 else (0, middle + 16)
    k = data["K"].clone()
    k[axis, 2] -= start
    return dict(data, K=k, image=data["image"].narrow(dim, start, stop - start))


class Policy:
    def __init__(self):
        self.samples, self.history, self.queue, self.rows = {}, {}, {}, []

    def choose(self, step, index):
        side, reason = -1, "polish"
        if step < POLISH:
            samples = self.samples.setdefault(index, [])
            queue = self.queue.setdefault(index, [])
            reason = "refresh"
            if queue:
                side, reason = queue.pop(), "complement"
            elif len(samples) == 2:
                old, new = samples
                pair, self.history[index] = decide(old, new, self.history.get(index, [0.] * 4))
                if pair:
                    side, reason = pair[0], "priority"
                    queue.append(pair[1])
                else:
                    reason = "recover"
                samples.pop(0)
        return side, reason

    def select(self, step, index, data):
        side, reason = self.choose(step, index)
        h, w = data["image"].shape[:2]
        chosen = data if side < 0 else crop(data, side)
        self.rows.append(dict(step=step, camera=index, side=side, reason=reason,
                              pixels=h*w, selected=chosen["image"].numel() // 3))
        return chosen

    def observe(self, step, index, colors, pixels, info):
        if step < POLISH and self.rows[-1]["side"] == -1:
            sample = evidence(colors, pixels, info).tolist()
            self.samples[index].append(sample)
            self.rows[-1]["evidence"] = sample


def rate(arm, step):
    if arm == "dense":
        return 1.
    return 0.6 + 0.4 * math.cos(math.pi * (step - START) / (END - START - 1))


def backward(runner, data, step, policy=None):
    import torch
    from gsplat.losses import l1_loss, ssim_loss

    index = data["image_id"]
    if policy:
        data = policy.select(step, index, data)
    if "mask" in data or "exposure" in data:
        raise ValueError("Expected unmasked Bonsai RGB without exposure correction")
    pixels = data["image"][None].to(runner.device).float() / 255
    h, w = pixels.shape[1:3]
    colors, _, info = runner.stage.render(
        runner.scene.id, camtoworlds=data["camtoworld"][None].to(runner.device),
        Ks=data["K"][None].to(runner.device), width=w, height=h, sh_degree=3,
        near_plane=runner.cfg.near_plane, far_plane=runner.cfg.far_plane)
    if policy:
        policy.observe(step, index, colors, pixels, info)
    loss = torch.lerp(l1_loss(colors, pixels).mean(),
                      ssim_loss(colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2)),
                      runner.cfg.ssim_lambda)
    loss.backward()
    return loss.detach(), colors.detach()


def capture(runner, scheduler):
    return dict(splats=runner.splats.state_dict(),
                optimizers={k: opt.state_dict() for k, opt in runner.optimizers.items()},
                scheduler=scheduler.state_dict())


def restore(runner, scheduler, state):
    runner.splats.load_state_dict(state["splats"])
    for k, opt in runner.optimizers.items():
        opt.load_state_dict(state["optimizers"][k])
    scheduler.load_state_dict(state["scheduler"])


def check(runner, scheduler, root):
    """Fixed-state GPU paired timings. No optimizer updates."""
    import torch

    state = deepcopy(capture(runner, scheduler))
    with torch.no_grad():
        runner.splats["means"].zero_()
    restore(runner, scheduler, state)
    if not torch.equal(runner.splats["means"], state["splats"]["means"]):
        raise RuntimeError("Parameter restore failed")
    data = runner.trainset[runner.order[START]]
    _, full = backward(runner, data, START)
    runner.splats.zero_grad(set_to_none=True)
    for side in range(4):
        partial = crop(data, side)
        loss, image = backward(runner, partial, START)
        expected = crop(dict(data, image=full[0]), side)["image"]
        mae = (expected - image[0]).abs().mean().item()
        print(f"Side {side} MAE {mae:.8f}")
        if (not mae < 1e-4 or not torch.isfinite(loss)
                or any(p.grad is None or not torch.isfinite(p.grad).all() for p in runner.splats.values())):
            raise RuntimeError("Invalid crop alignment, loss or gradients")
        runner.splats.zero_grad(set_to_none=True)
    rows = []
    for n, index in enumerate(runner.order[START:START + 14]):
        data = runner.trainset[index]
        policy = Policy()
        # Identical history bootstraps a no-change decision on this same camera.
        for i in range(2):
            backward(runner, data, START + i, policy)
            runner.splats.zero_grad(set_to_none=True)
        row = dict(camera=index)
        for arm in (("dense", "regional") if n % 2 else ("regional", "dense")):
            torch.cuda.synchronize()
            start = perf_counter()
            for i in range(3):
                backward(runner, data, START + i + 2, policy if arm == "regional" else None)
                runner.splats.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            row[arm] = (perf_counter() - start) * 1000
        if [r["reason"] for r in policy.rows[-3:]] != ["priority", "complement", "refresh"]:
            raise RuntimeError("Complementary coverage failed")
        if n >= 2:
            rows.append(row)
    # Test the actual serializer and interleaved state switches in temporary storage.
    runner.sample_before_edit(stage.FORK, perf_counter(), 0)
    runner.finish([scheduler], 0.)
    restored = stage.load_fork(runner.output / "fork.pt")
    paired(runner, scheduler, root, restored["ids"], restored["birth"], dry=True)
    if any(not torch.equal(p, state["splats"][k]) for k, p in runner.splats.items()):
        raise RuntimeError("Unexpected parameter change")
    write_csv(root / "probe.csv", rows)
    print("Median ms per three forward/loss/backward calls",
          {arm: median(r[arm] for r in rows) for arm in ("dense", "regional")})
    print("Faster pairs", sum(r["regional"] < r["dense"] for r in rows), "/", len(rows))


def worker(root, plan, checking):
    for directory in (REPO, REPO / "examples"):
        sys.path.insert(0, str(directory))
    import torch
    from a05_mip360_worker import Config

    spec = plan["spec"]
    if (str(torch.cuda.get_device_properties(0).uuid) != spec["device_uuid"]
            or torch.__version__ != spec["torch"] or torch.version.cuda != spec["cuda"]):
        raise RuntimeError("GPU or PyTorch runtime differs from Stage 2")
    strategy_type, runner_type = stage.worker_types()

    class Runner(runner_type):
        def prepare_fork(self, schedulers):
            self.fork_path = prior.PREFIX / "fork.pt"
            super().prepare_fork(schedulers)

        def finish(self, schedulers, elapsed):
            if self.reset_steps or self.growth or self.stop != START:
                raise RuntimeError("Expected A3 bridge")
            # Use the Stage 2 full-state serializer in a new directory.
            self.fork_path = self.output / "fork.pt"
            self.prefix = True
            super().finish(schedulers, elapsed)

    cfg = read_json(Path(spec["config"]))
    strategy = strategy_type(**cfg.pop("strategy"))
    if (strategy.refine_stop_iter != START or not cfg["packed"] or cfg["batch_size"] != 1
            or cfg["sh_degree"] != 3 or any(cfg[k] for k in ("pose_opt", "app_opt", "visible_adam",
            "sparse_grad", "opacity_reg", "scale_reg", "surface_lambda", "depth_loss",
            "random_bkgd", "post_processing", "data_workers"))):
        raise RuntimeError("Unsupported suffix configuration")
    bridge = root / "bridge"
    bridge.mkdir(exist_ok=True)
    cfg.update(strategy=strategy, data_dir=spec["data"], result_dir=str(bridge),
               record_experiment=False, timed_eval_seconds=[], eval_steps=[START])
    runner = Runner(Config(**cfg), "a3", spec, plan["prefix_runner_sha256"])
    runner.stop = START
    if sha256(bridge / "camera_order.json") != plan["order_sha256"]:
        raise ValueError("Camera sequence changed")
    try:
        scheduler_type = torch.optim.lr_scheduler.ExponentialLR
        if checking:
            sched = scheduler_type(runner.optimizers["means"], 0.01 ** (1 / END))
            runner.prepare_fork([sched])
            check(runner, sched, root)
            return
        if not (bridge / "completed.json").exists():
            write_json(bridge / "config.json", asdict(runner.cfg))
            runner.train()
        else:
            runner.trainset.preload_images(num_workers=runner.cfg.image_cache_workers)
        validate_bridge(root, plan)
        state = stage.load_fork(bridge / "fork.pt")
        if state["next_step"] != START:
            raise RuntimeError("Wrong bridge index")
        for k, p in runner.splats.items():
            p.data = state["splats"][k].to(runner.device)
        runner.scene.component_index = state["component_index"].to(runner.device)
        runner.scene.validate()
        for k, opt in runner.optimizers.items():
            opt.load_state_dict(state["optimizers"][k])
        sched = scheduler_type(runner.optimizers["means"], 0.01 ** (1 / END))
        sched.load_state_dict(state["schedulers"][0])
        paired(runner, sched, root, state["ids"], state["birth"])
    finally:
        runner.writer.close()


def validate_bridge(root, plan):
    bridge = root / "bridge"
    receipt = read_json(bridge / "completed.json")
    edits = [r for r in read_json(bridge / "growth.json") if r["step"] >= stage.FORK]
    if (receipt["spec"] != plan["spec"] or receipt["reset_steps"]
            or receipt["start"] != stage.FORK or receipt["stop"] != START
            or receipt["fork_sha256"] != sha256(bridge / "fork.pt")
            or sha256(bridge / "development_split.json") != plan["split_sha256"]
            or sha256(bridge / "camera_order.json") != plan["order_sha256"]
            or [e["step"] for e in edits] != list(range(stage.FORK, START, 100))
            or any(e["added"] or e["recycled"] for e in edits)):
        raise RuntimeError("Invalid shared A3 continuation")
    return receipt


def paired(runner, sched, root, ids, birth, *, dry=False):
    """Share only immutable camera data. Swap weights and Adam state outside timed blocks."""
    import torch

    folder = root / "paired"
    folder.mkdir()
    states = {arm: deepcopy(capture(runner, sched)) for arm in ARMS}
    base = {k: opt.param_groups[0]["lr"] for k, opt in runner.optimizers.items()}
    clock = dict.fromkeys(ARMS, 0.)
    targets = dict.fromkeys(ARMS, 60)
    evaluations = {arm: [] for arm in ARMS}
    ledger = []
    policy = Policy()
    bridge = runner.output
    for k, opt in runner.optimizers.items():
        if opt.param_groups[0]["params"][0] is not runner.splats[k]:
            raise ValueError(f"Optimizer detached from {k}")
        pointers = {states[a]["splats"][k].data_ptr() for a in ARMS}
        moments = {states[a]["optimizers"][k]["state"][0]["exp_avg"].data_ptr() for a in ARMS}
        if len(pointers) != len(ARMS) or len(moments) != len(ARMS):
            raise ValueError("Training arms share mutable storage")
    for arm in ARMS:
        for directory in ("stats", "renders"):
            (folder / arm / directory).mkdir(parents=True)
    schedule = [(START, START+2, ORDERS[0]), (START+2, START+4, ORDERS[-1])] if dry else blocks()
    for start, stop, order in schedule:
        for position, arm in enumerate(order):
            restore(runner, sched, states[arm])
            runner.output = folder / arm
            runner.evaluations = evaluations[arm]
            before = clock[arm]
            torch.cuda.synchronize()
            tic = perf_counter()
            for step in range(start, stop):
                index = runner.order[step]
                data = runner.trainset[index]
                runner.check_camera(step, data["image_id"])
                loss, _ = backward(runner, data, step, policy if arm == "regional" else None)
                factor = rate(arm, step)
                for k, opt in runner.optimizers.items():
                    if k != "means":
                        opt.param_groups[0]["lr"] = base[k] * factor
                    if not dry:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                if not dry:
                    sched.step()
                update = step + 1
                milestone = update in (25_000, END)
                if update % 10 and not milestone and update != stop:
                    continue
                torch.cuda.synchronize()
                now = perf_counter()
                clock[arm] += now - tic
                tic = now
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"Nonfinite loss for {arm} at {update}")
                if milestone or clock[arm] >= targets[arm]:
                    if clock[arm] >= targets[arm]:
                        runner.eval(step, stage=f"time{targets[arm]}", save_images=False,
                                    train_seconds=clock[arm], target_seconds=targets[arm])
                        targets[arm] += 60
                    if milestone:
                        runner.eval(step, train_seconds=clock[arm], save_images=update == END)
                    torch.cuda.synchronize()
                    tic = perf_counter()
            ledger.append(dict(arm=arm, start=start, stop=stop, position=position,
                               seconds=clock[arm] - before))
            # state_dict tensors alias the live module. Freeze before switching arms.
            states[arm] = deepcopy(capture(runner, sched))
            if stop == END:
                if any(not torch.isfinite(p).all() for p in runner.splats.values()):
                    raise FloatingPointError(f"Nonfinite parameters in {arm}")
                torch.save(dict(step=stop - 1, splats=runner.splats.state_dict(), ids=ids, birth=birth),
                           runner.output / "final.pt")
        write_csv(folder / "blocks.csv", ledger)
        print("Through", stop, {arm: round(t, 2) for arm, t in clock.items()}, flush=True)
    if dry:
        return
    write_json(folder / "decisions.json", policy.rows)
    write_json(folder / "completed.json", dict(bridge_sha256=sha256(bridge / "fork.pt"),
               seconds=clock, evaluations=evaluations,
               checkpoints={a: sha256(folder / a / "final.pt") for a in ARMS}))


def replay(rows, order):
    policy = Policy()
    if len(rows) != END - START:
        raise ValueError("Incomplete decision history")
    pixels = selected = 0
    from collections import Counter
    counts = Counter()
    for step, row in enumerate(rows, START):
        index = order[step - stage.FORK]
        if row["step"] != step or row["camera"] != index:
            raise ValueError("Camera mismatch")
        # Replay the decision directly from saved training evidence.
        side, reason = policy.choose(step, index)
        if (side, reason) != (row["side"], row["reason"]):
            raise ValueError(f"Invalid policy decision at {step}")
        if step < POLISH and side == -1:
            policy.samples[index].append(row["evidence"])
        if not 0 < row["selected"] <= row["pixels"] or (row["selected"] == row["pixels"]) != (side < 0):
            raise ValueError("Invalid pixel counts")
        counts[reason] += 1
        pixels += row["pixels"]
        selected += row["selected"]
    return dict(counts=counts, skipped_fraction=1 - selected / pixels)


def score(root, plan):
    bridge = validate_bridge(root, plan)
    folder = root / "paired"
    result = read_json(folder / "completed.json")
    if result["bridge_sha256"] != bridge["fork_sha256"]:
        raise ValueError("Fork mismatch")
    order = read_json(root / "bridge/camera_order.json")
    report = replay(read_json(folder / "decisions.json"), order)
    ledger = stage.csv_rows(folder / "blocks.csv")
    expected = [(a, s, e, i) for s, e, order in blocks() for i, a in enumerate(order)]
    if [(r["arm"], int(r["start"]), int(r["stop"]), int(r["position"])) for r in ledger] != expected:
        raise ValueError("Unbalanced timing blocks")
    shared = plan["prefix_seconds"] + bridge["elapsed_seconds"]
    ref = stage.csv_rows(prior.BASE / "a3/stats/views_30000.csv")
    hashes = {r["name"]: r["decoded_rgb_sha256"] for r in ref}
    samples, quality, comparisons, durations = {}, [], [], {}
    for arm in ARMS:
        path = folder / arm
        durations[arm] = [float(r["seconds"]) for r in ledger if r["arm"] == arm]
        seconds = result["seconds"][arm]
        if (not all(t > 0 and math.isfinite(t) for t in durations[arm])
                or not math.isclose(sum(durations[arm]), seconds)
                or sha256(path / "final.pt") != result["checkpoints"][arm]):
            raise ValueError(f"Invalid {arm} timing or checkpoint")
        samples[arm] = {}
        for sample in result["evaluations"][arm]:
            target = sample.get("target_seconds")
            key = ("seconds", target) if target else ("updates", sample["updates"])
            stats = path / f"time_{target:04}" if target else path
            views = stage.csv_rows(stats / "stats" / f"views_{sample['updates']}.csv")
            if (len(views) != 32 or len(hashes) != 32 or key in samples[arm]
                    or sample["gaussians"] != bridge["gaussians"]
                    or {r["name"]: r["decoded_rgb_sha256"] for r in views} != hashes):
                raise ValueError(f"Unpaired evaluation for {arm}")
            for m in METRICS:
                value = mean(float(r[m]) for r in views)
                if not math.isfinite(value) or not math.isclose(value, sample[m], abs_tol=1e-7):
                    raise ValueError(f"Incorrect {m} at {key}")
            if target and not 0 <= sample["training_seconds"] - target < 5:
                raise ValueError("Unmatched timing target")
            samples[arm][key] = sample
            quality.append(dict(arm=arm, total_minutes=(shared + sample["training_seconds"]) / 60,
                                **sample))
        required = {("seconds", t) for t in range(60, int(seconds) + 1, 60)}
        if (set(samples[arm]) != required | {("updates", 25000), ("updates", END)}
                or samples[arm]["updates", END]["training_seconds"] != seconds):
            raise ValueError("Incomplete evaluation schedule")
    for candidate, control in (("regional", "dense"), ("regional", "cool"), ("cool", "dense")):
        common = samples[candidate].keys() & samples[control].keys()
        timed = []
        for key in sorted(common):
            a, b = samples[candidate][key], samples[control][key]
            delta = {m: a[m] - b[m] for m in METRICS}
            wins = all(v < 0 if m == "lpips_vgg" else v > 0 for m, v in delta.items())
            comparisons.append(dict(candidate=candidate, control=control, kind=key[0], target=key[1],
                                    joint_win=wins, **delta))
            if key[0] == "seconds":
                timed.append(wins)
        a, b = result["seconds"][candidate], result["seconds"][control]
        faster = sum(x < y for x, y in zip(durations[candidate], durations[control]))
        report[f"{candidate}_vs_{control}"] = dict(
            suffix_saving=1-a/b, total_saving=(b-a)/(shared+b), faster_blocks=faster,
            joint_wins=sum(timed), common_targets=len(timed),
            pilot_pass=(len(timed) >= 3 and sum(timed) > len(timed)/2 and faster > BLOCKS/2 and a < b))
    write_csv(root / "quality.csv", quality)
    write_csv(root / "differences.csv", comparisons)
    write_json(root / "summary.json", report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Check rendering, gradients and timings without training")
    modes.add_argument("--run", action="store_true", help="Train shared A3 bridge and three interleaved suffixes")
    modes.add_argument("--score", action="store_true")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.out.resolve()
    if any(root == p or p in root.parents for p in (prior.SOURCE, REPO / "results/a07_stage3_bonsai", REPO / "results/a07_stage3b_bonsai")):
        raise ValueError("Choose a separate Stage 3C output directory")
    plan = controls()
    protocol = root / "protocol.json"
    if args.worker or args.score or protocol.exists():
        if read_json(protocol) != plan:
            raise RuntimeError("Stage 3C protocol changed. Choose a fresh output directory.")
    if args.worker:
        worker(root, plan, False)
        return
    if not args.score:
        compiler_environment(os.environ)
        os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
        for key, default in dict(TORCH_CUDA_ARCH_LIST="7.5", NUM_CHANNELS="3,4", MAX_JOBS="6",
                                 OMP_NUM_THREADS="6", TQDM_MININTERVAL="30",
                                 TORCH_EXTENSIONS_DIR=str(REPO / ".cache/torch_extensions"),
                                 TORCH_HOME=str(REPO / ".cache/torch")).items():
            os.environ.setdefault(key, default)
    if args.check:
        with TemporaryDirectory() as folder:
            worker(Path(folder), plan, True)
            root.mkdir(parents=True, exist_ok=True)
            write_csv(root / "probe.csv", stage.csv_rows(Path(folder) / "probe.csv"))
        return
    with lock(root / ".stage3c.lock"):
        if not protocol.exists():
            if any(p.name not in (".stage3c.lock", "probe.csv") for p in root.iterdir()):
                raise RuntimeError("Choose an empty Stage 3C output directory")
            write_json(protocol, plan)
        if read_json(protocol) != plan:
            raise RuntimeError("Registration changed")
        output = root / "paired"
        if args.run and not (output / "completed.json").exists():
            if output.exists():
                output.rename(root / f"interrupted_{uuid4().hex[:8]}")
            print("Starting paired Bonsai comparison", flush=True)
            run_logged([sys.executable, "-u", str(Path(__file__).resolve()), str(root), "--worker"],
                       os.environ.copy(), root / "paired.log")
        score(root, plan)


if __name__ == "__main__":
    main()
