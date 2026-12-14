"""Profile A06 and time A06/FastGS on the same prepared Mip-NeRF 360 inputs."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import hashlib
import inspect
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
from textwrap import dedent
from time import perf_counter

from run_a05_mip360 import INDOOR, REPO, SCENES, lock, read_json, sha256, write_json


MILESTONES = (1000, 3000, 7000, 15000, 20001, 30000)
DEVELOPMENT_SCENES = ("bonsai", "bicycle", "treehill")
A06_ARCHIVE = REPO / "results/a06_growth_repair_all9_uncapped"
FASTGS = REPO / ".tools/FastGS-a07"
FASTGS_REVISION = "44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f"
PROFILE_WINDOWS = ((990, 1011), (2990, 3011), (6900, 6921), (14990, 15011),
                   (19990, 20011), (27990, 28010))


def dataset_for(scene):
    return REPO / "data" / f"{scene}_factor{2 if scene in INDOOR else 4}"


class Profile:
    def __init__(self, output, windows):
        import torch

        self.torch = torch
        self.output = output
        self.windows = dict(windows)
        self.profiler = None
        self.pairs = []
        self.step = 0
        self.summary = []

    def region(self, name):
        if self.profiler is None:
            return nullcontext()
        return self.torch.profiler.record_function(f"a07/{name}")

    def tile_pairs(self, info):
        if self.profiler is not None:
            self.pairs.append({"step_index": self.step, "pairs": info["isect_ids"].numel()})

    def advance(self, step):
        if self.profiler is not None and step == self.stop:
            self.profiler.stop()
            table = self.profiler.key_averages()
            kernels = defaultdict(float)
            for event in self.profiler.events():
                if str(event.device_type) == "DeviceType.CUDA":
                    kernels[event.name] += event.time_range.elapsed_us() / 1000
            self.profiler.export_chrome_trace(str(self.output / f"trace_{self.start:05}.json"))
            scopes = {
                row.key.removeprefix("a07/"): {
                    "calls": row.count, "host_total_ms": row.cpu_time_total / 1000,
                    "cuda_total_ms": row.device_time_total / 1000,
                }
                for row in table if row.key.startswith("a07/")
            }
            self.summary.append(dict(start=self.start, stop_exclusive=self.stop, scopes=scopes,
                                     cuda_activity_ms=dict(sorted(kernels.items(), key=lambda row: -row[1])),
                                     gaussian_tile_pairs=self.pairs))
            write_json(self.output / "profile.json", self.summary)
            self.profiler = None
        if step in self.windows:
            self.start, self.stop = step, self.windows[step]
            self.pairs = []
            self.profiler = self.torch.profiler.profile(
                activities=[self.torch.profiler.ProfilerActivity.CPU,
                            self.torch.profiler.ProfilerActivity.CUDA]
            )
            self.profiler.start()
        self.step = step


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one instrumentation point for {old!r}")
    return source.replace(old, new, 1)


def scope(source, first, after, name, indent=8):
    start = source.index("\n" + " " * indent + first) + 1
    stop = source.index("\n" + " " * indent + after, start) + 1
    block = source[start:stop].splitlines(keepends=True)
    return (
        source[:start] + " " * indent + f'with stage1_profile.region("{name}"):\n'
        + "".join("    " + line if line.strip() else line for line in block) + source[stop:]
    )


def run_a06(args, output, archive_job, milestones):
    import torch
    import a05_mip360_worker as worker

    from functools import wraps

    profile = Profile(output, args.windows)
    runner_class = worker.Runner
    source = dedent(inspect.getsource(runner_class.train))
    source = replace_once(source, "    for step in pbar:\n",
                          "    for step in pbar:\n        stage1_profile.advance(step)\n")
    source = replace_once(source, "    if experiment is not None:\n        nonfinite",
                          "    stage1_profile.advance(max_steps)\n"
                          "    if experiment is not None:\n        nonfinite")
    if args.steps < 30000:
        # A truncated run keeps the full schedule so the prefix is comparable.
        source = replace_once(source, 'self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)',
                              'self.optimizers["means"], gamma=0.01 ** (1.0 / 30000)')
    # Exclude the existing pre-update checkpoint and its GPU synchronization.
    source = replace_once(source,
        "        if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:\n",
        "        if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:\n"
        "            torch.cuda.synchronize()\n"
        "            checkpoint_start = time.perf_counter()\n")
    source = replace_once(source, "        # Turn Gradients into Sparse Tensor",
        "            torch.cuda.synchronize()\n"
        "            eval_seconds += time.perf_counter() - checkpoint_start\n\n"
        "        # Turn Gradients into Sparse Tensor")
    if args.profile:
        for first, after, name in (
            ("try:\n", "height, width = pixels.shape", "input_and_transfer"),
            ("renders, alphas, info = self.stage.render(", "if renders.shape[-1]", "forward"),
            ("if masks is not None:\n", "loss.backward()", "loss"),
            ("loss.backward()", 'desc = f"loss=', "backward"),
            ('desc = f"loss=', "# save checkpoint before", "metrics_logging"),
            ("if allocation_profile:", "# Run post-backward", "adam_and_schedulers"),
            ("if self._gaussians_frozen:", "# Sample the same trained", "strategy_update"),
        ):
            # The first matching masks branch after input is the photometric loss.
            source = scope(source, first, after, name)
        source = replace_once(source, "        if renders.shape[-1]", "        stage1_profile.tile_pairs(info)\n        if renders.shape[-1]")
        def wrapped(function, label):
            @wraps(function)
            def measured(*positional, **keywords):
                with profile.region(label):
                    return function(*positional, **keywords)
            return measured

        for attr, name in {"observe_image": "residual_and_attribution",
                           "_grow_gs": "growth", "_prune_gs": "pruning"}.items():
            original = getattr(worker.BudgetStrategy, attr)
            setattr(worker.BudgetStrategy, attr, wrapped(original, name))
    namespace = runner_class.train.__globals__.copy()
    namespace["stage1_profile"] = profile
    exec(compile(source, inspect.getsourcefile(runner_class.train), "exec"), namespace)
    runner_class.train = namespace["train"]

    class Runner(worker.BenchmarkRunner):
        @torch.no_grad()
        def eval(self, step, stage="val", *, save_images=True, train_seconds=None, target_seconds=None):
            gaussians = len(self.splats["means"])
            self.training_allocated = max(self.training_allocated, torch.cuda.max_memory_allocated())
            self.training_reserved = max(self.training_reserved, torch.cuda.max_memory_reserved())
            degree = min(step // self.cfg.sh_degree_interval, self.cfg.sh_degree)
            images = []
            for i, index in enumerate(self.valset.indices):
                data = self.valset[i]
                target = data["image"].byte().numpy()
                height, width = target.shape[:2]
                rgb, _, _ = self.stage.render(
                    self.scene.id, camtoworlds=data["camtoworld"][None].cuda(),
                    Ks=data["K"][None].cuda(), width=width, height=height, sh_degree=degree,
                    near_plane=self.cfg.near_plane, far_plane=self.cfg.far_plane,
                    masks=data["mask"][None].cuda() if "mask" in data else None,
                )
                images.append((self.parser.image_names[index], target, encode_rgb(rgb[0])))
            write_snapshot(
                output, step + 1, images, train_seconds, gaussians,
                self.training_allocated, self.training_reserved,
            )
            if step + 1 != self.cfg.max_steps:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

    spec = dict(archive_job, steps=args.steps, eval_steps=milestones)
    write_json(output / "spec.json", spec)
    class Capture(Runner):
        def train(self):
            super().train()
            self.evaluations = [read_json(output / f"step_{n:05}" / "snapshot.json") for n in milestones]

    worker.BenchmarkRunner = Capture
    worker.run(output / "spec.json", dataset_for(args.scene), output)


def encode_rgb(chw_or_hwc):
    return chw_or_hwc.clamp(0, 1).mul(255).round().byte().cpu().numpy()


def write_snapshot(output, iteration, images, seconds, gaussians, allocated, reserved):
    import numpy as np
    from PIL import Image

    folder = output / f"step_{iteration:05}"
    folder.mkdir()
    views = []
    for index, (name, target, render) in enumerate(sorted(images, key=lambda row: row[0])):
        if target.shape != render.shape:
            raise ValueError(f"Target and render dimensions differ for {name}")
        height, width = target.shape[:2]
        views.append(dict(name=name, width=width, height=height,
                          sha256=hashlib.sha256(target.tobytes()).hexdigest()))
        Image.fromarray(np.concatenate((target, render), axis=1)).save(
            folder / f"{index:04}.png", compress_level=1)
    write_json(folder / "snapshot.json", dict(
        updates=iteration, training_seconds=seconds, gaussians=gaussians,
        peak_allocated_bytes=allocated, peak_reserved_bytes=reserved, views=views,
    ))
    print(f"Update {iteration}: training wall {seconds:.2f}s, {gaussians:,} Gaussians", flush=True)


def run_fastgs(args, output, milestones):
    import numpy as np
    import torch

    sys.path[:0] = [str(FASTGS), str(FASTGS / "a07_deps")]
    import train

    revision = subprocess.check_output(["git", "-C", FASTGS, "rev-parse", "HEAD"], text=True).strip()
    if revision != FASTGS_REVISION:
        raise ValueError(f"Expected FastGS {FASTGS_REVISION}, found {revision}")
    preset = "train_big.sh" if args.arm == "fastgs_big" else "train_base.sh"
    scene_token = f"./datasets/mipnerf360/{args.scene}"
    cmd, = [shlex.split(line) for line in (FASTGS / preset).read_text().splitlines()
            if line.startswith("CUDA_VISIBLE_DEVICES=") and f" -s {scene_token} " in line]
    parser = argparse.ArgumentParser()
    model, opt, pipe = train.ModelParams(parser), train.OptimizationParams(parser), train.PipelineParams(parser)
    stock = cmd[cmd.index("-i"):cmd.index("--test_iterations")] + cmd[cmd.index("--test_iterations") + 2:]
    original_data = dataset_for(args.scene)
    source_data = output / "input"
    model_data = source_data / "sparse/0"
    model_data.mkdir(parents=True)
    for path in (original_data / "sparse/0").glob("*.bin"):
        shutil.copy2(path, model_data / path.name)
    if os.name == "nt":
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(source_data / "images"),
                        str(original_data / "images")], check=True)
    else:
        (source_data / "images").symlink_to(original_data / "images", target_is_directory=True)
    opts = parser.parse_args([
        *stock, "-s", str(source_data), "-m", str(output), "-r", "1",
        "--data_device", "cpu", "--iterations", str(args.steps),
    ])
    write_json(output / "preset.json", dict(
        revision=revision, script=preset, source_command=cmd, effective_arguments=vars(opts),
        seed=args.seed,
    ))

    manifest = read_json(A06_ARCHIVE / "datasets" / f"{args.scene}.json")
    tests = {Path(row["name"]).stem: row for row in manifest["views"] if row["split"] == "test"}
    trains = {Path(row["name"]).stem for row in manifest["views"] if row["split"] == "train"}
    excluded = total_allocated = total_reserved = 0
    start = None
    export_seconds = 0

    def start_clock(scene):
        nonlocal start
        if ({cam.image_name for cam in scene.getTrainCameras()} != trains
                or {cam.image_name for cam in scene.getTestCameras()} != tests.keys()):
            raise RuntimeError("FastGS split differs from A06's frozen split")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()

    @torch.no_grad()
    def snapshot(iteration, scene, gaussians, pipeline, background, mult):
        nonlocal excluded, total_allocated, total_reserved, export_seconds
        if iteration not in milestones:
            return
        torch.cuda.synchronize()
        paused = perf_counter()
        elapsed = paused - start - excluded
        total_allocated = max(total_allocated, torch.cuda.max_memory_allocated())
        total_reserved = max(total_reserved, torch.cuda.max_memory_reserved())
        if iteration == args.steps and not all(
            torch.isfinite(getattr(gaussians, name)).all().item() for name in (
                "_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation")
        ):
            raise FloatingPointError("FastGS finished with nonfinite Gaussian parameters")
        images = []
        for camera in scene.getTestCameras():
            target = encode_rgb(camera.original_image.permute(1, 2, 0))
            view = tests[camera.image_name]
            if target.shape[:2] != (view["camera_height"], view["camera_width"]):
                raise ValueError(f"FastGS dimensions differ for {view['name']}")
            rgb = train.render_fastgs(camera, gaussians, pipeline, background, mult)["render"]
            images.append((view["name"], target, encode_rgb(rgb.permute(1, 2, 0))))
        write_snapshot(output, iteration, images, elapsed, len(gaussians.get_xyz),
                       total_allocated, total_reserved)
        if iteration == args.steps:
            t = perf_counter()
            scene.save(iteration)
            export_seconds = perf_counter() - t
        else:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        excluded += perf_counter() - paused

    def finish(paper_time):
        write_json(output / "completed.json", dict(
            steps=args.steps, native_cuda_event_seconds=paper_time, excluded_snapshot_seconds=excluded,
            export_seconds=export_seconds,
        ))

    source = inspect.getsource(train.training)
    source = replace_once(source, "    for iteration in range(first_iter, opt.iterations + 1):",
                          "    stage1_start_clock(scene)\n"
                          "    for iteration in range(first_iter, opt.iterations + 1):")
    source = replace_once(source, "            total_time += (iter_time + optim_time) / 1e3",
                          "            total_time += (iter_time + optim_time) / 1e3\n"
                          "            stage1_snapshot(iteration, scene, gaussians, pipe, background, opt.mult)")
    source = replace_once(source, '    print(f"Training time: {total_time}")',
                          '    print(f"Training time: {total_time}")\n    stage1_finish(total_time)')
    namespace = vars(train).copy()
    namespace.update(stage1_start_clock=start_clock, stage1_snapshot=snapshot, stage1_finish=finish)
    exec(compile(source, train.__file__, "exec"), namespace)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    namespace["training"](model.extract(opts), opt.extract(opts), pipe.extract(opts), [], [], [], None, -1, False)


def score(root):
    import numpy as np
    from PIL import Image
    import torch
    from statistics import mean
    from run_a05_mip360 import write_csv
    from score_a06_png import GRAPHDECO_REVISION as evaluator_revision, METRICS, load_scorer

    scorer = load_scorer(REPO / ".cache/a06_graphdeco_scorer")
    rows = []
    for path in sorted(root.glob("*/step_*/snapshot.json")):
        scene, arm = path.parents[1].name.split("_", 1)
        if arm.endswith("_profile"):
            continue
        snapshot = read_json(path)
        archived = A06_ARCHIVE / "runs" / f"{scene}_a06_s42" / "stats/views_30000.csv"
        with archived.open(newline="", encoding="utf-8") as file:
            expected = [(row["name"], int(row["width"]), int(row["height"]), row["decoded_rgb_sha256"])
                        for row in csv.DictReader(file)]
        actual = [(row["name"], row["width"], row["height"], row["sha256"]) for row in snapshot["views"]]
        if actual != expected:
            raise RuntimeError(f"Target view names, dimensions or pixels differ in {path}")
        score_path = path.parent / "scores.json"
        identity = dict(snapshot_sha256=sha256(path), png_sha256={
            name.name: sha256(name) for name in sorted(path.parent.glob("*.png"))
        })
        if score_path.is_file():
            cached = read_json(score_path)
            if cached["sources"] != identity or cached["evaluator_revision"] != evaluator_revision:
                raise RuntimeError(f"Inputs changed after scoring {path.parent}")
            rows.append(cached["summary"])
            continue
        view_scores = []
        with torch.inference_mode():
            for index, (_, width, height, hash_rgb) in enumerate(actual):
                with Image.open(path.parent / f"{index:04}.png") as image:
                    pair = np.asarray(image.convert("RGB"))
                if pair.shape != (height, width * 2, 3) or hashlib.sha256(pair[:, :width].tobytes()).hexdigest() != hash_rgb:
                    raise RuntimeError(f"Corrupt target/render pair in {path.parent}")
                gt, pred = [torch.from_numpy(x.copy()).cuda().permute(2, 0, 1)[None].contiguous().float() / 255
                            for x in (pair[:, :width], pair[:, width:])]
                view_scores.append([metric(pred, gt).item() for metric in scorer])
        metrics = dict(zip(METRICS, map(mean, zip(*view_scores))))
        row = dict(scene=scene, arm=arm, **{k: v for k, v in snapshot.items() if k != "views"},
                   views=len(actual), **metrics)
        write_json(score_path, dict(sources=identity, evaluator_revision=evaluator_revision,
                                    summary=row, per_view=view_scores))
        rows.append(row)
    write_csv(root / "quality_vs_time.csv", rows)
    final = {(row["scene"], row["arm"]): row for row in rows if row["updates"] == 30000}
    gaps = []
    for scene in SCENES:
        control = final.get((scene, "a06"))
        if control is None:
            continue
        for arm in ("fastgs", "fastgs_big"):
            reference = final.get((scene, arm))
            if reference is None:
                continue
            deadline = 1.25 * reference["training_seconds"]
            gaps.append(dict(
                scene=scene, reference=arm, a06_seconds=control["training_seconds"],
                reference_seconds=reference["training_seconds"], a06_time_ratio=(
                    control["training_seconds"] / reference["training_seconds"]),
                target_at_1_25x_seconds=deadline, required_a06_speedup=control["training_seconds"] / deadline,
                **{f"reference_minus_a06_{k}": reference[k] - control[k] for k in METRICS},
            ))
    write_csv(root / "runtime_gaps.csv", gaps)


def summarize_traces(folder):
    """Attribute activity by CUDA launch correlation, including autograd worker threads."""
    from run_a05_mip360 import write_csv

    rows = []
    operator_labels = {
        "gsplat::projection_ewa_3dgs_packed": "projection",
        "gsplat::projection_ewa_3dgs_packed_bwd": "projection",
        "gsplat::spherical_harmonics": "spherical_harmonics",
        "gsplat::spherical_harmonics_bwd": "spherical_harmonics",
        "gsplat::intersect_tile": "binning_sorting_and_offsets",
        "gsplat::intersect_offset": "binning_sorting_and_offsets",
        "gsplat::rasterize_to_pixels_3dgs": "pixel_blending",
        "gsplat::rasterize_to_pixels_3dgs_bwd": "pixel_blending",
        "gsplat::rasterize_top_contributing_gaussian_ids": "contributor_rasterization",
    }

    def index_spans(spans):
        return {name: tuple(zip(*sorted(intervals))) for name, intervals in spans.items()}

    def innermost(indexed, timestamp, fallback):
        if timestamp is None:
            return fallback
        scopes = []
        for name, (timestamps, durations) in indexed.items():
            location = bisect_right(timestamps, timestamp) - 1
            if location >= 0 and timestamp <= timestamps[location] + durations[location]:
                scopes.append((timestamps[location], name))
        return max(scopes)[1] if scopes else fallback

    for trace in sorted(folder.glob("trace_*.json")):
        events = read_json(trace)["traceEvents"]
        annotations = defaultdict(list)
        operators = defaultdict(list)
        runtime = {}
        for event in events:
            if event.get("cat") == "user_annotation" and event["name"].startswith("a07/"):
                annotations[event["name"][4:]].append((event["ts"], event["dur"]))
            if event.get("cat") == "cpu_op" and event["name"] in operator_labels:
                operators[event["name"]].append((event["ts"], event["dur"]))
            if event.get("cat") in ("cuda_runtime", "cuda_driver"):
                correlation = event.get("args", {}).get("correlation")
                if correlation:
                    runtime[correlation] = event["ts"]
        scope_index = index_spans(annotations)
        operator_index = index_spans(operators)
        activity = defaultdict(float)
        substage = defaultdict(float)
        waiting = defaultdict(float)
        for event in events:
            if event.get("cat") == "cuda_runtime" and "synchronize" in event["name"].lower():
                section = innermost(scope_index, event["ts"], "outside_scopes")
                waiting[section] += event["dur"]
            if event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
                continue
            launch = runtime.get(event.get("args", {}).get("correlation"))
            section = innermost(scope_index, launch, "outside_scopes")
            activity[section] += event["dur"]
            if section not in ("forward", "backward", "residual_and_attribution"):
                continue
            operator = innermost(operator_index, launch, "")
            label = operator_labels.get(operator, "ssim" if "ssim" in event["name"].lower() else "other")
            substage[f"{section}/{label}"] += event["dur"]

        for phase in sorted(set(activity) | set(annotations)):
            spans = annotations[phase]
            rows.append(dict(
                trace=trace.stem, region=phase, calls=len(spans),
                host_inclusive_ms=sum(duration for _, duration in spans) / 1000,
                host_cuda_wait_ms=waiting[phase] / 1000,
                cuda_exclusive_ms=activity[phase] / 1000,
            ))
        for phase, time_us in sorted(substage.items()):
            rows.append(dict(trace=trace.stem, region=phase, cuda_exclusive_ms=time_us / 1000))
    write_csv(folder / "profile_components.csv", rows)


def run_suite(root, jobs):
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "protocol.json", dict(
        script_sha256=sha256(Path(__file__)), seed=42, max_iterations=30000,
        milestones=MILESTONES, profile_windows=PROFILE_WINDOWS, fastgs_revision=FASTGS_REVISION,
        a06_protocol_sha256=sha256(A06_ARCHIVE / "protocol.json"),
        jobs=[dict(scene=scene, arm=arm, profile=profile) for scene, arm, profile in jobs],
    ))
    results = []
    tool = [sys.executable, "-u", str(Path(__file__).resolve()), str(root)]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(map(str, (REPO, REPO / "examples", REPO / "scripts")))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(name, "6")
    env.setdefault("TQDM_MININTERVAL", "30")
    for scene, arm, profile in jobs:
        tag = f"{scene}_{arm}" + ("_profile" if profile else "")
        log = root / f"{tag}.log"
        command = [*tool, "--scene", scene, "--arm", arm] + (["--profile"] if profile else [])
        t = perf_counter()
        entry = dict(run=tag, started_utc=datetime.now(timezone.utc).isoformat(), return_code=None)
        results.append(entry)
        write_json(root / "suite_progress.json", results)
        with log.open("x", encoding="utf-8") as stream:
            print(f"Starting {tag}. Log at {log}", flush=True)
            code = subprocess.call(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, env=env)
        entry.update(return_code=code, process_seconds=perf_counter() - t)
        write_json(root / "suite_progress.json", results)
        print(f"{tag} exited {code}", flush=True)
        if code == 0 and profile:
            summarize_traces(root / tag)
        if code == 0 and not profile:
            with (root / "scoring.log").open("a", encoding="utf-8") as stream:
                entry["score_return_code"] = subprocess.call([*tool, "--score"], cwd=REPO, env=env,
                                                              stdout=stream, stderr=subprocess.STDOUT)
            write_json(root / "suite_progress.json", results)
    return int(any(row["return_code"] or row.get("score_return_code", 0) for row in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--arm", choices=("a06", "fastgs", "fastgs_big"))
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--summarize-traces", action="store_true")
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--suite", nargs="+", choices=SCENES)
    batch.add_argument("--fastgs-all", action="store_true",
                       help="Run and score base FastGS on all nine scenes")
    batch.add_argument("--stage1-remaining", action="store_true",
                       help="Run FastGS-Big, timed A06 and separate A06 profiles on the three development scenes")
    args = parser.parse_args()
    if args.summarize_traces:
        summarize_traces(args.out.resolve())
        return
    if args.fastgs_all or args.stage1_remaining or args.suite is not None:
        if args.fastgs_all:
            jobs = [(scene, "fastgs", False) for scene in SCENES]
        else:
            scenes = DEVELOPMENT_SCENES if args.stage1_remaining else args.suite
            arms = ("fastgs_big", "a06") if args.stage1_remaining else ("fastgs", "fastgs_big", "a06")
            jobs = [(scene, arm, False) for scene in scenes for arm in arms]
            jobs.extend((scene, "a06", True) for scene in scenes)
        root = args.out.resolve()
        root.mkdir(parents=True, exist_ok=True)
        with lock(root / ".suite.lock"):
            return run_suite(root, jobs)
    if args.score or args.arm in ("fastgs", "fastgs_big"):
        # Both reference repositories supply their own namespace package named utils.
        sys.path[:] = [item for item in sys.path if Path(item).resolve() != REPO / "examples"]
    os.environ.setdefault("TORCH_HOME", str(REPO / ".cache/torch"))
    if args.score:
        score(args.out.resolve())
        return
    if args.scene is None or args.arm is None or args.steps < 2 or args.steps > 30000:
        parser.error("Choose an arm, scene and 2–30,000 iterations")
    if args.profile and args.arm != "a06":
        parser.error("Profiling applies to A06")
    suffix = "_profile" if args.profile else ""
    output = args.out.resolve() / f"{args.scene}_{args.arm}{suffix}"
    output.mkdir(parents=True)
    milestones = [n for n in MILESTONES if n < args.steps] + [args.steps]
    args.windows = ()
    if args.profile:
        milestones = [args.steps]
        args.windows = tuple(window for window in PROFILE_WINDOWS if window[1] < args.steps)
        if not args.windows:
            args.windows = ((max(0, args.steps - 12), args.steps - 1),)
    protocol = read_json(A06_ARCHIVE / "protocol.json")
    archive_job, = [job for job in protocol["jobs"] if job["scene"] == args.scene]
    for name, digest in protocol["sources"].items():
        if sha256(REPO / name) != digest:
            raise RuntimeError(f"Archived A06 source differs at {name}")
    manifest = read_json(A06_ARCHIVE / "datasets" / f"{args.scene}.json")
    data = dataset_for(args.scene)
    for name, digest in manifest["colmap_sha256"].items():
        if sha256(data / "sparse/0" / name) != digest:
            raise RuntimeError(f"COLMAP source differs at {name}")
    for row in manifest["views"]:
        if sha256(data / "images" / row["name"]) != row["sha256"]:
            raise RuntimeError(f"Image source differs at {row['name']}")

    from run_a05_mip360 import compiler_environment

    if args.arm == "a06":
        env = os.environ.copy()
        compiler_environment(env)
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        env.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
        env.setdefault("NUM_CHANNELS", "3,4")
        env.setdefault("MAX_JOBS", "6")
        os.environ.update(env)
        os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(REPO / ".cache/torch_extensions"))
    import torch

    write_json(output / "environment.json", dict(
        inputs_sha256=sha256(A06_ARCHIVE / "datasets" / f"{args.scene}.json"),
        script_sha256=sha256(Path(__file__)), torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True).strip(),
        start_free_bytes=torch.cuda.mem_get_info()[0],
        profile_windows=args.windows, milestones=milestones,
    ))
    if args.arm == "a06":
        run_a06(args, output, dict(archive_job, seed=args.seed), milestones)
    else:
        run_fastgs(args, output, milestones)


if __name__ == "__main__":
    sys.exit(main())
