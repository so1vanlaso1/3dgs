"""Bonsai Stage 3B. Isolate regional Rest on the fixed A3 schedule."""

import a07_stage3 as previous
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
PRIOR = REPO / "results/a07_stage3_bonsai"


def controls():
    plan, receipts = previous.controls()
    if plan != read_json(PRIOR / "protocol.json"):
        raise RuntimeError("Stage 3 registration mismatch")
    path = PRIOR / "adaptive/completed.json"
    receipts["adaptive"] = read_json(path)
    plan.update(rest_runner_sha256=sha256(Path(__file__)), adaptive_sha256=sha256(path))
    return plan, receipts


def validate_rest(path):
    order = read_json(path / "camera_order.json")
    rows = stage.csv_rows(path / "rest.csv")
    lookup = {int(row["step"]): row for row in rows}
    if len(order) != END - FORK or not rows or len(lookup) != len(rows):
        raise RuntimeError("Incomplete camera order or duplicate decisions")
    seen, pending = set(), set()
    crops = 0
    for step in range(LAST_EDIT + 1, POLISH):
        camera = order[step - FORK]
        row = lookup.pop(step, None)
        if (row is not None) != (camera in pending):
            raise RuntimeError(f"Invalid decision or missing refresh at {step}")
        if row:
            pending.remove(camera)
            left, right = float(row["left_utility"]), float(row["right_utility"])
            expected = "left" if left <= 0 < right else "right" if right <= 0 < left else "none"
            if (int(row["camera"]) != camera or expected != row["rest"]
                    or not all(map(math.isfinite, (left, right)))
                    or (int(row["skipped_pixels"]) > 0) != (expected != "none")):
                raise RuntimeError(f"Invalid Rest ledger at {step}")
            if expected != "none":
                crops += 1
                continue
        if camera in seen:
            pending.add(camera)
        seen.add(camera)
    if lookup:
        raise RuntimeError("Rest outside the registered interval")
    print(f"Verified {len(rows)} decisions and {crops} partial visits")


def worker_types():
    strategy_type, runner_type = stage.worker_types()

    class Strategy(strategy_type):
        def observe_image(self, params, state, step, info, colors, pixels, masks=None, **kwargs):
            self.runner.trainset.observe(step, info, colors, pixels)
            super().observe_image(params, state, step, info, colors, pixels, masks, **kwargs)

    class Runner(runner_type):
        def prepare_fork(self, schedulers):
            if self.resets or self.growth:
                raise RuntimeError("Stage 3B requires A3")
            self.fork_path = PREFIX / "fork.pt"
            super().prepare_fork(schedulers)
            self.trainset = previous.ScheduledViews(self.trainset)

        def probe(self, step, phase):
            # Diagnostic cameras must never advance the training sampler.
            views = self.trainset
            self.trainset = views.dataset
            try:
                return super().probe(step, phase)
            finally:
                self.trainset = views

        def finish(self, schedulers, elapsed):
            if self.trainset.step != END or self.reset_steps:
                raise RuntimeError("Incomplete A3 + Rest trajectory")
            write_csv(self.output / "rest.csv", self.trainset.rows)
            validate_rest(self.output)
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
    runner = runner_type(Config(**config), "a3", spec, plan["prefix_runner_sha256"])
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
    if runner.trainset.step != FORK or len(runner.probe_rows) != 32:
        raise RuntimeError("Probe advanced training sampler or missed patches")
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


def summarize(root, plan, receipts):
    path = root / "rest"
    validate_rest(path)
    edits = [e for e in read_json(path / "growth.json") if e["step"] >= FORK]
    if ([e["step"] for e in edits] != list(range(FORK, LAST_EDIT + 1, 100))
            or any(e["added"] or e["recycled"] for e in edits)):
        raise RuntimeError("Unexpected A3 topology schedule")
    arms = dict(receipts, rest=read_json(path / "completed.json"))
    reference = receipts["a3"]
    folders = dict(a0=BASE / "a0", a1=BASE / "a1", a3=BASE / "a3",
                   adaptive=PRIOR / "adaptive", rest=path)
    rows, samples = [], {}
    targets = None
    for arm, result in arms.items():
        folder = folders[arm]
        if (any(result[k] != reference[k] for k in ("start", "stop", "spec", "fork_sha256",
                "camera_sequence_sha256", "split_sha256"))
                or (arm != "a0" and result["reset_steps"])
                or sha256(folder / "camera_order.json") != sha256(BASE / "a3/camera_order.json")
                or sha256(folder / "development_split.json") != reference["split_sha256"]):
            raise RuntimeError(f"Unmatched trajectory for {arm}")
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
    intervals = []
    for arm, values in samples.items():
        start = values["updates", LAST_EDIT + 1]
        end = values["updates", END]
        intervals.append(dict(arm=arm, pre_seconds=start["training_seconds"],
                              post_seconds=end["training_seconds"] - start["training_seconds"],
                              **{m + "_change": end[m] - start[m] for m in stage.METRICS}))
    write_csv(root / "intervals.csv", intervals)
    print("Time from 20,001 to 30,000 updates", {r["arm"]: round(r["post_seconds"], 2)
                                               for r in intervals})
    comparisons = []
    for arm in receipts:
        common = samples[arm].keys() & samples["rest"].keys()
        for key in sorted(common):
            a, b = samples["rest"][key], samples[arm][key]
            delta = {m: a[m] - b[m] for m in stage.METRICS}
            comparisons.append(dict(control=arm, condition=key[0], target=key[1],
                                    rest_seconds=a["training_seconds"], control_seconds=b["training_seconds"],
                                    **delta))
    write_csv(root / "quality.csv", rows)
    write_csv(root / "rest_minus_control.csv", comparisons)
    for control in receipts:
        timed = [r for r in comparisons if r["control"] == control and r["condition"] == "seconds"]
        if timed:
            wins = {m: sum(r[m] < 0 if m == "lpips_vgg" else r[m] > 0 for r in timed)
                    for m in stage.METRICS}
            print(f"Rest wins against {control} across {len(timed)} common time targets: {wins}")
    for arm, values in samples.items():
        end = values["updates", END]
        print(arm, {key: round(end[key], 5) for key in (*stage.METRICS, "training_seconds")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Check rendering and probe isolation without training")
    modes.add_argument("--run", action="store_true", help="Train only the rest continuation and score")
    modes.add_argument("--score", action="store_true")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.out.resolve()
    if any(root == p or p in root.parents for p in (SOURCE, PRIOR)):
        raise ValueError("Choose a separate Stage 3B output directory")
    plan, receipts = controls()
    protocol = root / "protocol.json"
    if args.worker or args.score or protocol.exists():
        if read_json(protocol) != plan:
            raise RuntimeError("Stage 3B protocol changed. Choose a fresh output directory.")
    if args.worker:
        worker(root / "rest", plan, False)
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
    with lock(root / ".stage3b.lock"):
        if not protocol.exists():
            if any(p.name != ".stage3b.lock" for p in root.iterdir()):
                raise RuntimeError("Choose an empty Stage 3B output directory")
            write_json(protocol, plan)
        if read_json(protocol) != plan:
            raise RuntimeError("Stage 3B registration changed")
        output = root / "rest"
        if args.run and not (output / "completed.json").exists():
            if output.exists():
                output.rename(root / f"interrupted_{uuid4().hex[:8]}")
            print("Starting Bonsai rest continuation from update 15,000", flush=True)
            run_logged([sys.executable, "-u", str(Path(__file__).resolve()), str(root), "--worker"],
                       os.environ.copy(), root / "rest.log")
        summarize(root, plan, receipts)


if __name__ == "__main__":
    main()
