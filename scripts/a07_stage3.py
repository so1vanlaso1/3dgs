"""Run one adaptive Bonsai continuation against the frozen Stage 2 controls."""

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import a07_stage2 as stage
from run_a05_mip360 import (REPO, compiler_environment, lock, read_json, run_logged,
                            sha256, write_csv, write_json)

SOURCE = REPO / "results/a07_stage2_bonsai"
BASE = SOURCE / "bonsai"
PREFIX = BASE / "prefix"
FORK, END = stage.FORK, stage.END
LAST_EDIT = 20_000
POLISH = 29_000
SAMPLES = (0, 25, 50, 90)


def controls():
    registration, migrate = stage.resume_registration(SOURCE, stage.plan(["bonsai"]))
    if migrate:
        raise RuntimeError("Stage 2 needs a completed registration")
    job = registration["jobs"]["bonsai"]
    spec = dict(read_json(PREFIX / "completed.json")["spec"], **job,
                runner_sha256=registration["runner_sha256"], scene="bonsai",
                archive_sha256=registration["archive_sha256"], seed=read_json(Path(job["config"]))["seed"])
    digest = stage.registered_prefix_sha(registration, "bonsai")
    prefix = stage.prefix_receipt(PREFIX, spec, digest)
    receipts = {}
    for arm in ("a0", "a1", "a3"):
        path = BASE / arm
        receipt = read_json(path / "completed.json")
        if (receipt["spec"] != spec or receipt["start"] != FORK or receipt["stop"] != END
                or receipt["reset_steps"] != ([15000, 18000] if arm == "a0" else [])
                or sha256(path / "development_split.json") != prefix["split_sha256"]
                or any(receipt[k] != prefix[k] for k in
                       ("fork_sha256", "split_sha256", "camera_sequence_sha256"))):
            raise RuntimeError(f"Unmatched Stage 2 control {arm}")
        receipts[arm] = receipt
    plan = dict(controller_sha256=sha256(Path(__file__)), spec=spec, prefix_runner_sha256=digest,
                fork_sha256=prefix["fork_sha256"], prefix_seconds=prefix["elapsed_seconds"],
                sources={str(p.relative_to(BASE)): sha256(p) for p in
                         [PREFIX / "probes.csv", *(BASE / a / "completed.json" for a in receipts)]})
    return plan, receipts


def errors(residual):
    import torch

    edges = (residual.diff(dim=0).square().mean() + residual.diff(dim=1).square().mean()) / 2
    return torch.stack((residual.square().mean(), edges))


def regions(info, height, width, rows, columns):
    """Charge each packed Gaussian's tile intersections to its projected center."""
    import torch

    xy = info["means2d"].detach()
    x, y = xy.unbind(-1)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)

    def bins(values, size, count):
        # tensor_split puts the remainder in the first chunks.
        edges = [i * (size // count) + min(i, size % count) for i in range(1, count)]
        return torch.bucketize(values.contiguous(), values.new_tensor(edges), right=True)

    index = bins(y, height, rows) * columns + bins(x, width, columns)
    costs = xy.new_zeros(rows * columns)
    costs.scatter_add_(0, index, info["tiles_per_gauss"].float() * valid)
    return costs, index, valid


def progress(previous, current, costs):
    gain = (previous - current) / previous.clamp_min(1e-10)
    relative_cost = (costs + 1) / (costs.mean() + 1)
    return gain.mean(-1) / relative_cost.clamp_min(0.25)


class ScheduledViews:
    """Single-worker sampler. Refresh each camera fully after every partial visit."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.step = FORK
        self.previous = {}
        self.pending = {}
        self.rows = []

    def __len__(self):
        return len(self.dataset)

    def preload_images(self, **kwargs):
        self.dataset.preload_images(**kwargs)

    def __getitem__(self, index):
        data = self.dataset[index]
        self.current = index
        self.partial = False
        step = self.step
        self.step += 1
        if not LAST_EDIT < step < POLISH or index not in self.pending:
            return data
        evidence = self.pending.pop(index).tolist()
        scores = evidence[0]
        if not all(math.isfinite(x) for pair in evidence for x in pair):
            raise ValueError("Nonfinite regional progress")
        # Retain full frames on ties, broad progress and joint regression.
        keep = int(scores[1] > scores[0])
        self.partial = max(scores) > 0 and min(scores) <= 0
        height, width = data["image"].shape[:2]
        left, right = 0, width
        if self.partial:
            # Include context beyond the half-frame seam for the SSIM window.
            middle = (width + 1) // 2
            if keep:
                left = middle - 6
            else:
                right = middle + 6
            data["K"] = data["K"].clone()
            data["K"][0, 2] -= left
            data["image"] = data["image"][:, left:right]
        self.rows.append(dict(step=step, camera=index, left_tiles=evidence[1][0], right_tiles=evidence[1][1],
                              left_rgb_gain=evidence[2][0], right_rgb_gain=evidence[2][1],
                              left_edge_gain=evidence[3][0], right_edge_gain=evidence[3][1],
                              left_utility=scores[0],
                              right_utility=scores[1], rest=("left" if keep else "right")
                              if self.partial else "none", skipped_pixels=height * (width - right + left)))
        return data

    def observe(self, step, info, colors, pixels):
        import torch

        if not LAST_EDIT < step < POLISH or self.partial:
            return
        residual = colors[0].detach().clamp(0, 1) - pixels[0]
        stats = torch.stack([errors(tile) for tile in residual.tensor_split(2, dim=1)])
        cost, _, _ = regions(info, *residual.shape[:2], 1, 2)
        if self.current in self.previous:
            previous = self.previous[self.current]
            gain = previous - stats
            self.pending[self.current] = torch.stack((progress(previous, stats, cost), cost,
                                                      gain[:, 0], gain[:, 1]))
        self.previous[self.current] = stats


def worker_types():
    import torch

    strategy_type, runner_type = stage.worker_types()

    class Strategy(strategy_type):
        def observe_image(self, params, state, step, info, colors, pixels, masks=None, **kwargs):
            self.runner.trainset.observe(step, info, colors, pixels)
            super().observe_image(params, state, step, info, colors, pixels, masks, **kwargs)

        def _grow_gs(self, params, optimizers, state, step, scene=None):
            # The archived configuration has gradient-only eligibility and clears
            # this whole evidence window immediately after growth and pruning.
            self.protected = ~self.runner.allowed
            state["grad2d"].masked_fill_(self.protected, 0)
            result = super()._grow_gs(params, optimizers, state, step, scene)
            self.protected = None
            return result

        def _recycling_donors(self, params, state, eligible, step, target, unmet_demand):
            return super()._recycling_donors(params, state, eligible | self.protected,
                                             step, target, unmet_demand)

    class Runner(runner_type):
        def prepare_fork(self, schedulers):
            self.fork_path = PREFIX / "fork.pt"
            super().prepare_fork(schedulers)
            self.full = self.trainset
            self.trainset = ScheduledViews(self.full)
            self.decisions = []
            self.names = [self.parser.image_names[self.full.indices[i]] for i in self.probe_cameras]
            baseline = {(int(r["step_index"]), r["camera"], int(r["patch"])):
                        [float(r[k]) for k in ("rgb_mse", "gradient_mse")]
                        for r in stage.csv_rows(PREFIX / "probes.csv")}
            self.window = torch.tensor([[
                baseline[FORK + gap, name, i] for name in self.names for i in range(16)
            ] for gap in (-75, -50, -25)], device=self.device)
            self.blocked = torch.zeros(32, dtype=torch.bool, device=self.device)
            self.utility = torch.zeros(32, device=self.device)

        def probe(self, step, phase):
            # Stage 2's extra pre-reset diagnostic is redundant with resets off.
            return 0.0

        @torch.no_grad()
        def measure(self, step, phase, origin, excluded):
            tiles, costs, projections = [], [], []
            for index in self.probe_cameras:
                data = self.full[index]
                target = data["image"].to(self.device) / 255.0
                height, width = target.shape[:2]
                render, _, info = self.stage.render(
                    self.scene.id, camtoworlds=data["camtoworld"][None].to(self.device),
                    Ks=data["K"][None].to(self.device), width=width, height=height,
                    sh_degree=3, near_plane=self.cfg.near_plane, far_plane=self.cfg.far_plane)
                residual = render[0].clamp(0, 1) - target
                tiles.extend(errors(tile) for band in residual.tensor_split(4, dim=0)
                             for tile in band.tensor_split(4, dim=1))
                cost, patch, valid = regions(info, height, width, 4, 4)
                if phase == "before":
                    projections.append((info["gaussian_ids"][valid].long(), patch[valid] + len(costs) * 16))
                costs.append(cost)
            stats, cost = torch.stack(tiles), torch.cat(costs)
            values = torch.cat((stats, cost[:, None]), dim=1).tolist()
            seconds = perf_counter() - origin - excluded
            self.probe_rows.extend(dict(step_index=step, phase=phase, camera=self.names[i // 16],
                                        patch=i % 16, training_seconds=seconds, rgb_mse=rgb,
                                        gradient_mse=edge, tile_intersections=count)
                                   for i, (rgb, edge, count) in enumerate(values))
            return stats, cost, projections, seconds

        def sample_before_edit(self, step, origin, excluded):
            if step > LAST_EDIT or step % 100:
                return 0.0
            self.pre, cost, projections, _ = self.measure(step, "before", origin, excluded)
            self.limit = self.pre + self.window.amax(0) - self.window.amin(0)
            # High residual with weak progress per tile is a capacity hypothesis.
            severity = (self.pre / self.pre.mean(0).clamp_min(1e-10)).mean(1)
            grow = (severity >= 1) & (self.utility <= self.utility.median()) & ~self.blocked
            event = (step - FORK) // 100
            explore = (torch.arange(32, device=self.device) + event) % 10 == 0
            grow |= explore
            ids = self.lineage.ids
            self.allowed = (ids + event) % 10 == 0
            for parents, patches in projections:
                self.allowed[parents[grow[patches]]] = True
            self.actions = torch.stack((grow, explore, self.blocked, self.utility, cost), dim=1).tolist()
            self.samples = []
            return 0.0

        def sample_after_edit(self, step, origin, excluded):
            offset = step % 100
            if step > LAST_EDIT + 90 or offset not in SAMPLES:
                return 0.0
            stats, cost, _, seconds = self.measure(step, "after" if not offset else "trajectory",
                                                   origin, excluded)
            self.samples.append((stats, seconds))
            if offset == 90:
                self.update(step - offset, cost)
            # All probes and decisions remain on the measured training clock.
            return 0.0

        def update(self, event, cost):
            post, start = self.samples[0]
            self.window = torch.stack([value for value, _ in self.samples[1:]])
            recovered = (self.window <= self.limit).all(-1)
            damaged = (post > self.limit).any(-1)
            self.utility = progress(self.pre, self.window[-1], cost)
            recent = progress(self.window[1], self.window[-1], cost)
            self.blocked = damaged & ~recovered.any(0) & (recent <= 0)
            flags = torch.cat((damaged[:, None], recovered.T), dim=1).tolist()
            gains = torch.stack((self.utility, recent), dim=1).tolist()
            for i, (hit, *ok) in enumerate(flags):
                first = next((j for j, yes in enumerate(ok, 1) if yes), None) if hit else 0
                grow, retry, blocked, utility, tiles = self.actions[i]
                self.decisions.append(dict(
                    event=event, camera=self.names[i // 16], patch=i % 16,
                    action="grow" if grow else "optimize", exploration=bool(retry),
                    paused=bool(blocked), prior_utility=utility, tile_intersections=tiles,
                    damaged=hit, recovery_updates=None if first is None else SAMPLES[first],
                    recovery_seconds=None if first is None else self.samples[first][1] - start,
                    gain_to_90=gains[i][0], gain_50_to_90=gains[i][1]))

        def finish(self, schedulers, elapsed):
            if len(self.decisions) != 51 * 32 or self.trainset.step != END or self.reset_steps:
                raise RuntimeError("Incomplete adaptive trajectory")
            write_csv(self.output / "decisions.csv", self.decisions)
            write_csv(self.output / "rest.csv", self.trainset.rows)
            super().finish(schedulers, elapsed)

    return Strategy, Runner


def worker(output, plan, check):
    for directory in (REPO, REPO / "examples"):
        sys.path.insert(0, str(directory))
    import torch
    from a05_mip360_worker import Config

    spec = plan["spec"]
    props = torch.cuda.get_device_properties(0)
    if (str(props.uuid) != spec["device_uuid"] or torch.__version__ != spec["torch"]
            or torch.version.cuda != spec["cuda"]):
        raise RuntimeError("GPU or PyTorch runtime differs from Stage 2")
    strategy_type, runner_type = worker_types()
    config = read_json(Path(spec["config"]))
    strategy = strategy_type(**config.pop("strategy"))
    if (not config["packed"] or config["data_workers"] or config["batch_size"] != 1
            or strategy.refine_scale2d_stop_iter or strategy.fallback_rank != "off"
            or strategy.refine_every != 100 or strategy.refine_stop_iter != LAST_EDIT + 1):
        raise RuntimeError("Unexpected Stage 2 training configuration")
    config.update(strategy=strategy, data_dir=spec["data"], result_dir=str(output),
                  record_experiment=False, timed_eval_seconds=list(stage.ELAPSED_TARGETS),
                  eval_steps=[18_001, 20_001, 25_000, END])
    output.mkdir(parents=True, exist_ok=check)
    # A1 supplies the no-reset, growth-enabled switches. Strategy gates its parents.
    runner = runner_type(Config(**config), "a1", spec, plan["prefix_runner_sha256"])
    try:
        write_json(output / "config.json", asdict(runner.cfg))
        if check:
            with torch.no_grad():
                check_forward(runner, torch)
        else:
            runner.train()
    finally:
        runner.writer.close()


def check_forward(runner, torch):
    scheduler = torch.optim.lr_scheduler.ExponentialLR(runner.optimizers["means"], 0.01 ** (1 / END))
    runner.prepare_fork([scheduler])
    runner.sample_before_edit(FORK, perf_counter(), 0)
    if (runner.allowed.shape != runner.strategy_state["grad2d"].shape
            or not 0 < runner.allowed.sum() < len(runner.allowed)
            or not torch.isfinite(runner.pre).all()):
        raise RuntimeError("Invalid projection or growth mask")
    views = runner.trainset
    index = runner.order[FORK]
    views.step = LAST_EDIT + 1

    def render(data):
        height, width = data["image"].shape[:2]
        return runner.stage.render(
            runner.scene.id, camtoworlds=data["camtoworld"][None].to(runner.device),
            Ks=data["K"][None].to(runner.device), width=width, height=height, sh_degree=3,
            near_plane=runner.cfg.near_plane, far_plane=runner.cfg.far_plane)

    data = views[index]
    full, _, info = render(data)
    target = data["image"][None].to(runner.device) / 255.0
    views.observe(views.step - 1, info, full, target)
    views.observe(views.step - 1, info, full, target)
    if views.pending[index][0].abs().max() != 0:
        raise RuntimeError("Identical frames should have zero progress")
    for scores in ((-1., 1.), (1., -1.)):
        views.pending[index] = torch.zeros(4, 2)
        views.pending[index][0] = torch.tensor(scores)
        partial = views[index]
        cropped, _, _ = render(partial)
        left = round(float(data["K"][0, 2] - partial["K"][0, 2]))
        expected = full[:, :, left:left + cropped.shape[2]]
        difference = (expected - cropped).abs().mean().item()
        if (not difference < 1e-4 or cropped.shape[2] >= full.shape[2]
                or views[index]["image"].shape != data["image"].shape):
            raise RuntimeError(f"Crop alignment or refresh failed, MAE {difference}")
        print(f"Crop width {cropped.shape[2]}, full-frame RGB MAE {difference:.8f}")
    # Exercise the first selection on disposable restored statistics, without a backward pass.
    strategy = runner.cfg.strategy
    state = runner.strategy_state
    runner.lineage.step = FORK
    eligible = (state["grad2d"] / state["count"].clamp_min(1) > strategy.grow_grad2d)
    eligible &= runner.splats["opacities"].sigmoid().flatten() >= strategy.prune_opa
    expected = int((eligible & runner.allowed).sum())
    strategy._apply_refinement(runner.splats, runner.optimizers, state, FORK, runner.lineage)
    if state["growth_history"][-1]["eligible"] != expected or runner.reset_steps:
        raise RuntimeError("Adaptive growth eligibility mismatch")
    runner.scene.validate()
    origin = perf_counter()
    for offset in SAMPLES:
        runner.sample_after_edit(FORK + offset, origin, 0)
    if len(runner.decisions) != 32:
        raise RuntimeError("Missing regional recovery decisions")
    runner.sample_before_edit(FORK + 100, origin, 0)
    if runner.allowed.shape != state["grad2d"].shape:
        raise RuntimeError("Growth gate did not follow topology")
    print(f"Checked {expected:,} of {int(eligible.sum()):,} eligible parents after gating. "
          "No optimizer updates.")


def summarize(root, plan, receipts):
    path = root / "adaptive"
    receipt = read_json(path / "completed.json")
    reference = receipts["a3"]
    if (any(receipt[k] != reference[k] for k in ("start", "stop", "spec", "fork_sha256",
            "camera_sequence_sha256", "split_sha256", "reset_steps"))
            or sha256(path / "camera_order.json") != sha256(BASE / "a3/camera_order.json")
            or sha256(path / "development_split.json") != reference["split_sha256"]):
        raise RuntimeError("Unmatched adaptive trajectory")
    arms = dict(receipts, adaptive=receipt)
    rows, samples = [], {}
    targets = None
    for arm, result in arms.items():
        folder = path if arm == "adaptive" else BASE / arm
        samples[arm] = {}
        for sample in result["evaluations"]:
            target = sample.get("target_seconds")
            key = ("seconds", target) if target else ("updates", sample["updates"])
            if key in samples[arm] or sample["views"] != 32:
                raise RuntimeError(f"Invalid {arm} evaluation at {key}")
            stats = folder / f"time_{target:04}" if target else folder
            views = stage.csv_rows(stats / "stats" / f"views_{sample['updates']}.csv")
            hashes = {row["name"]: row["decoded_rgb_sha256"] for row in views}
            if targets is None:
                targets = hashes
            if len(views) != 32 or len(hashes) != 32 or hashes != targets:
                raise RuntimeError(f"Target mismatch for {arm} at {key}")
            for metric in stage.METRICS:
                mean = math.fsum(float(row[metric]) for row in views) / 32
                if not math.isfinite(mean) or abs(mean - sample[metric]) > 1e-7:
                    raise RuntimeError(f"Invalid {metric} for {arm} at {key}")
            samples[arm][key] = sample
            rows.append(dict(arm=arm, condition=key[0], target=key[1],
                             total_minutes=(plan["prefix_seconds"] + sample["training_seconds"]) / 60,
                             **sample))
        if ("updates", END) not in samples[arm]:
            raise RuntimeError(f"Missing endpoint for {arm}")
    comparisons = []
    for arm in receipts:
        common = samples[arm].keys() & samples["adaptive"].keys()
        for key in sorted(common):
            a, b = samples["adaptive"][key], samples[arm][key]
            delta = {m: a[m] - b[m] for m in stage.METRICS}
            comparisons.append(dict(control=arm, condition=key[0], target=key[1],
                                    adaptive_seconds=a["training_seconds"], control_seconds=b["training_seconds"],
                                    **delta))
    write_csv(root / "quality.csv", rows)
    write_csv(root / "adaptive_minus_control.csv", comparisons)
    for control in receipts:
        timed = [r for r in comparisons if r["control"] == control and r["condition"] == "seconds"]
        if timed:
            wins = {m: sum(r[m] < 0 if m == "lpips_vgg" else r[m] > 0 for r in timed)
                    for m in stage.METRICS}
            print(f"Adaptive wins against {control} across {len(timed)} common time targets: {wins}")
    for arm, values in samples.items():
        end = values["updates", END]
        print(arm, {key: round(end[key], 5) for key in (*stage.METRICS, "training_seconds")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Check rendering and in-memory topology without training")
    modes.add_argument("--run", action="store_true", help="Train only the adaptive continuation and score")
    modes.add_argument("--score", action="store_true")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.out.resolve()
    if root == SOURCE or SOURCE in root.parents:
        raise ValueError("Choose a separate Stage 3 output directory")
    plan, receipts = controls()
    protocol = root / "protocol.json"
    if args.worker or args.score or protocol.exists():
        if read_json(protocol) != plan:
            raise RuntimeError("Stage 3 protocol changed. Choose a fresh output directory.")
    if args.worker:
        worker(root / "adaptive", plan, False)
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
        return
    with lock(root / ".stage3.lock"):
        if not protocol.exists():
            if any(p.name != ".stage3.lock" for p in root.iterdir()):
                raise RuntimeError("Choose an empty Stage 3 output directory")
            write_json(protocol, plan)
        if read_json(protocol) != plan:
            raise RuntimeError("Stage 3 registration changed")
        output = root / "adaptive"
        if args.run and not (output / "completed.json").exists():
            if output.exists():
                output.rename(root / f"interrupted_{uuid4().hex[:8]}")
            print("Starting Bonsai adaptive continuation from update 15,000", flush=True)
            run_logged([sys.executable, "-u", str(Path(__file__).resolve()), str(root), "--worker"],
                       os.environ.copy(), root / "adaptive.log")
        summarize(root, plan, receipts)


if __name__ == "__main__":
    main()
