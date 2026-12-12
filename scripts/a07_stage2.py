"""Fork the A06 late reset and growth ablation from one shared prefix per scene."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import inspect
import math
import os
from pathlib import Path
import random
import sys
from textwrap import dedent
from uuid import uuid4

from a07_stage1 import A06_ARCHIVE, DEVELOPMENT_SCENES, dataset_for, replace_once
from run_a05_mip360 import (REPO, compiler_environment, lock, read_json, run_logged,
                            sha256, write_csv, write_json)


FORK = 15_000
END = 30_000
ARMS = {"a0": (True, True), "a1": (False, True), "a2": (True, False), "a3": (False, False)}
METRICS = ("psnr", "ssim", "lpips_vgg")
PROBE_EVENTS = (15_000, 15_300, 18_000, 18_300)
HORIZONS = (1, 10, 25, 50, 90)
ELAPSED_TARGETS = tuple(range(60, 1801, 60))
LEGACY_RUNNER_SHA256 = "fe7be8f9cc4f0466905f16397a33737a42d15f5b8df2333a921e1479649ee808"


def load_fork(path):
    import numpy as np
    import torch

    # A06's scene scale also determines the means optimizer and scheduler rates.
    with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]):
        return torch.load(path, map_location="cpu", weights_only=True)


def prefix_receipt(path, spec, runner_sha256):
    receipt = read_json(path / "completed.json")
    expected = dict(spec, runner_sha256=runner_sha256)
    if (receipt["spec"] != expected or receipt["start"] != 0 or receipt["stop"] != FORK
            or receipt["split_sha256"] != sha256(path / "development_split.json")
            or receipt["fork_sha256"] != sha256(path / "fork.pt")):
        raise RuntimeError(f"Shared fork provenance does not match at {path}")
    return receipt


def instrument_train(train):
    """Extend the unchanged benchmark loop at its scheduler and clock boundaries."""
    source = dedent(inspect.getsource(train))
    source = replace_once(source, '    # Dump cfg.\n    if world_rank == 0:\n'
                          '        with open(f"{cfg.result_dir}/cfg.yml", "w") as f:\n'
                          '            yaml.dump(vars(cfg), f)\n', '')
    source = replace_once(source, "    pbar = tqdm.tqdm(range(init_step, max_steps))",
                          "    pbar = tqdm.tqdm(range(self.start, self.stop))")
    source = replace_once(source, "    if cfg.cache_images:\n",
                          "    self.prepare_fork(schedulers)\n    if cfg.cache_images:\n")
    source = replace_once(source, "    pbar = tqdm.tqdm(range(self.start, self.stop))",
                          "    self.restore_random_state()\n"
                          "    pbar = tqdm.tqdm(range(self.start, self.stop))")
    source = replace_once(source, "        # Run post-backward steps after backward and optimizer.",
                          "        eval_seconds += self.sample_before_edit(step, timed_tic, eval_seconds)\n"
                          "        # Run post-backward steps after backward and optimizer.")
    source = replace_once(source, "        # Sample the same trained trajectory",
                          "        eval_seconds += self.sample_after_edit(step, timed_tic, eval_seconds)\n"
                          "        # Sample the same trained trajectory")
    source = replace_once(source, "    if experiment is not None:\n        nonfinite",
                          "    torch.cuda.synchronize()\n"
                          "    self.finish(schedulers, time.perf_counter() - timed_tic - eval_seconds)\n"
                          "    if experiment is not None:\n        nonfinite")
    begin = source.index("        # save checkpoint before updating the model\n")
    end = source.index("        # Turn Gradients into Sparse Tensor", begin)
    source = source[:begin] + source[end:]
    source = replace_once(source, '        camtoworlds = camtoworlds_gt = data["camtoworld"]',
                          '        self.check_camera(step, int(data["image_id"][0]))\n'
                          '        camtoworlds = camtoworlds_gt = data["camtoworld"]')
    namespace = train.__globals__.copy()
    exec(compile(source, inspect.getsourcefile(train), "exec"), namespace)
    return namespace["train"]


def worker_types():
    import numpy as np
    import torch
    from time import perf_counter

    from a05_mip360_worker import BenchmarkRunner
    from gsplat.strategy.budget import BudgetStrategy
    from gsplat.strategy.ops import reset_opa

    class Lineage:
        """Follow Gaussian row changes and group births in 500-update windows."""

        def __init__(self, scene):
            self.scene = scene
            means = scene.splats["means"]
            self.next_id = len(means)
            self.ids = torch.arange(self.next_id, device=means.device)
            self.birth = torch.full_like(self.ids, -1)
            self.step = -1
            self.reasons = None
            self.rows = []

        def record(self, action, birth):
            if not len(birth):
                return
            counts = ((birth // 500) + 1).bincount(minlength=END // 500 + 1).tolist()
            self.rows.extend(dict(step_index=self.step, action=action, birth_window=500 * (i - 1),
                                  count=count) for i, count in enumerate(counts) if count)

        def add(self, count):
            created = torch.arange(self.next_id, self.next_id + count, device=self.ids.device)
            self.next_id += count
            birth = torch.full_like(created, self.step)
            self.ids = torch.cat((self.ids, created))
            self.birth = torch.cat((self.birth, birth))
            self.record("birth", birth)

        def on_duplicate(self, selected):
            self.scene.on_duplicate(selected)
            self.add(len(selected))

        def on_split(self, selected, remaining):
            self.scene.on_split(selected, remaining)
            self.record("split_parent", self.birth[selected])
            self.ids, self.birth = self.ids[remaining], self.birth[remaining]
            self.add(2 * len(selected))

        def on_remove(self, mask):
            self.scene.on_remove(mask)
            if self.reasons is None:
                self.record("recycled_donor", self.birth[mask])
            else:
                for code, cause in enumerate(("opacity", "size", "opacity_and_size"), 1):
                    self.record(cause, self.birth[mask & (self.reasons == code)])
            self.ids, self.birth = self.ids[~mask], self.birth[~mask]

    class StageStrategy(BudgetStrategy):
        def _grow_gs(self, params, optimizers, state, step, scene=None):
            if self.runner.growth or step < FORK:
                return super()._grow_gs(params, optimizers, state, step, scene=scene)
            before = len(params["means"])
            state["growth_history"].append(dict(step=step, before=before, added=0, recycled=0))
            self._clear_window(state)
            return 0, 0

        def _prune_mask(self, params, state, step):
            mask = super()._prune_mask(params, state, step)
            lineage = self.runner.lineage
            if self.record_pruning:
                opacity = params["opacities"].sigmoid().flatten() < self.prune_opa
                size = torch.zeros_like(opacity)
                if step > self.reset_every:
                    size = params["scales"].exp().max(-1).values > self.prune_scale3d * state["scene_scale"]
                    if step < self.refine_scale2d_stop_iter:
                        size |= state["radii"] > self.prune_scale2d
                lineage.reasons = opacity.to(torch.uint8) + 2 * size.to(torch.uint8)
            return mask

        def _prune_gs(self, params, optimizers, state, step, scene=None):
            self.record_pruning = True
            try:
                return super()._prune_gs(params, optimizers, state, step, scene=scene)
            finally:
                self.runner.lineage.reasons = None
                self.record_pruning = False

        def step_post_backward(self, params, optimizers, state, step, info, packed=False, scene=None):
            self.runner.lineage.step = step
            super().step_post_backward(params, optimizers, state, step, info, packed, self.runner.lineage)

        def _apply_refinement(self, params, optimizers, state, step, scene=None):
            if step < FORK:
                super()._apply_refinement(params, optimizers, state, step, scene)
                return
            # Preserve the A06 cadence, statistic clearing and scheduled evidence
            # boundaries. Switch the opacity operation independently of topology.
            if (step > self.refine_start_iter and step % self.refine_every == 0
                    and step % self.reset_every >= self.pause_refine_after_reset):
                self._grow_gs(params, optimizers, state, step, scene=scene)
                self._prune_gs(params, optimizers, state, step, scene=scene)
                state["grad2d"].zero_()
                state["count"].zero_()
                if self.refine_scale2d_stop_iter > 0:
                    state["radii"].zero_()
                torch.cuda.empty_cache()
            if step % self.reset_every == 0 and step > 0:
                self.runner.probe_seconds += self.runner.probe(step, "after_topology")
                if self.runner.resets:
                    reset_opa(params, optimizers, state, value=self.prune_opa * 2.0)
                    self.runner.reset_steps.append(step)

    class StageRunner(BenchmarkRunner):
        train = instrument_train(BenchmarkRunner.train)

        def __init__(self, cfg, phase, spec, prefix_runner_sha256):
            super().__init__(cfg, development_every=8)
            self.prefix = phase == "prefix"
            self.start, self.stop = (0, FORK) if self.prefix else (FORK, END)
            self.resets, self.growth = ARMS["a0" if self.prefix else phase]
            self.spec = spec
            self.prefix_runner_sha256 = prefix_runner_sha256
            self.lineage = Lineage(self.scene)
            self.cfg.strategy.runner = self
            self.cfg.strategy.record_pruning = False
            self.probe_seconds = 0.0
            self.probe_rows = []
            self.reset_steps = []
            self.probe_cameras = (len(self.trainset) // 3, 2 * len(self.trainset) // 3)
            epoch = list(range(len(self.trainset)))
            randomizer = random.Random(cfg.seed + 104729)
            order = []
            while len(order) < END:
                randomizer.shuffle(epoch)
                order.extend(epoch)
            self.order = order[:END]
            self.camera_sha = hashlib.sha256(np.asarray(self.order, dtype="<i8").tobytes()).hexdigest()
            order_path = self.output / "camera_order.json"
            write_json(order_path, self.order[self.start:self.stop])
            self.cfg.camera_sequence_path = str(order_path)
            self.fork_path = self.output.parent / "prefix" / "fork.pt"

        def prepare_fork(self, schedulers):
            self.random_state = None
            if self.prefix:
                return
            receipt = prefix_receipt(self.fork_path.parent, self.spec, self.prefix_runner_sha256)
            if (receipt["camera_sequence_sha256"] != self.camera_sha
                    or receipt["split_sha256"] != sha256(self.output / "development_split.json")):
                raise RuntimeError("Shared fork camera order or split does not match this branch")
            data = load_fork(self.fork_path)
            if data["next_step"] != FORK:
                raise ValueError("Wrong fork step")
            for name, parameter in self.splats.items():
                parameter.data = data["splats"].pop(name).to(self.device)
            for name, optimizer in self.optimizers.items():
                optimizer.load_state_dict(data["optimizers"].pop(name))
            for scheduler, saved in zip(schedulers, data["schedulers"], strict=True):
                scheduler.load_state_dict(saved)
            self.strategy_state = {k: v.to(self.device) if torch.is_tensor(v) else v
                                   for k, v in data["strategy"].items()}
            for key in ("component_index", "ids", "birth"):
                use = self.scene if key == "component_index" else self.lineage
                setattr(use, key, data[key].to(self.device))
            self.lineage.next_id = data["next_id"]
            self.scene.validate()
            self.random_state = data["rng"]

        def check_camera(self, step, index):
            if index != self.order[step]:
                raise RuntimeError(f"Camera order diverged at loop step {step}")

        def restore_random_state(self):
            if self.random_state is None:
                return
            state = self.random_state
            random.setstate(state["python"])
            name, keys, pos, has_gauss, spare = state["numpy"]
            np.random.set_state((name, keys.numpy().astype("uint32"), pos, has_gauss, spare))
            torch.set_rng_state(state["torch"])
            torch.cuda.set_rng_state(state["cuda"], device=self.device)
            self.random_state = None

        @torch.no_grad()
        def probe(self, step, phase):
            torch.cuda.synchronize()
            started = perf_counter()
            seconds = started - self.clock_origin - self.clock_excluded
            for index in self.probe_cameras:
                data = self.trainset[index]
                target = data["image"].to(self.device) / 255.0
                height, width = target.shape[:2]
                mask = data.get("mask")
                if mask is not None:
                    raise ValueError("The frozen Mip-NeRF 360 probe assumes unmasked RGB")
                render, _, _ = self.stage.render(
                    self.scene.id, camtoworlds=data["camtoworld"][None].to(self.device),
                    Ks=data["K"][None].to(self.device), width=width, height=height,
                    sh_degree=3, near_plane=self.cfg.near_plane, far_plane=self.cfg.far_plane,
                )
                residual = render[0].clamp(0, 1) - target
                patches = torch.stack(tuple(
                    torch.stack((tile.square().mean(), 0.5 * (
                        tile.diff(dim=0).square().mean() + tile.diff(dim=1).square().mean()
                    )))
                    for band in residual.tensor_split(4, dim=0) for tile in band.tensor_split(4, dim=1)
                )).tolist()
                name = self.parser.image_names[self.trainset.indices[index]]
                self.probe_rows.extend(dict(step_index=step, phase=phase, camera=name, patch=i,
                                            training_seconds=seconds,
                                            rgb_mse=rgb, gradient_mse=edges)
                                       for i, (rgb, edges) in enumerate(patches))
            torch.cuda.synchronize()
            return perf_counter() - started

        def sample_before_edit(self, step, origin, excluded):
            self.clock_origin, self.clock_excluded = origin, excluded
            if not self.prefix and step in PROBE_EVENTS:
                elapsed = self.probe(step, "before")
                self.clock_excluded += elapsed
                return elapsed
            return 0.0

        def sample_after_edit(self, step, origin, excluded):
            elapsed = self.probe_seconds
            self.probe_seconds = 0.0
            self.clock_origin, self.clock_excluded = origin, excluded + elapsed
            if not self.prefix and step in PROBE_EVENTS:
                return elapsed + self.probe(step, "after")
            if any(step == event + delta for event in PROBE_EVENTS
                   for delta in (*HORIZONS, -75, -50, -25)):
                return elapsed + self.probe(step, "trajectory")
            return elapsed

        def eval(self, step, stage="val", *, save_images=True, train_seconds=None, target_seconds=None):
            root = self.output
            if target_seconds is not None:
                self.output = root / f"time_{target_seconds:04}"
                (self.output / "stats").mkdir(parents=True)
            try:
                super().eval(step, stage, save_images=save_images, train_seconds=train_seconds)
                if target_seconds is not None:
                    self.evaluations[-1]["target_seconds"] = target_seconds
                    write_json(self.output / "snapshot.json", self.evaluations[-1])
            finally:
                self.output = root

        def finish(self, schedulers, elapsed):
            count = len(self.splats["means"])
            if (len(self.lineage.ids) != count or len(self.lineage.birth) != count
                    or not all(torch.isfinite(param).all() for param in self.splats.values())):
                raise RuntimeError("Invalid final parameters or lineage")
            self.lineage.record("live", self.lineage.birth)
            write_csv(self.output / "lineage.csv", self.lineage.rows)
            write_csv(self.output / "probes.csv", self.probe_rows)
            write_json(self.output / "growth.json", self.strategy_state["growth_history"])
            summary = dict(start=self.start, stop=self.stop, elapsed_seconds=elapsed, gaussians=count,
                           camera_sequence_sha256=self.camera_sha, spec=self.spec,
                           split_sha256=sha256(self.output / "development_split.json"),
                           reset_steps=self.reset_steps, evaluations=self.evaluations)
            if self.prefix:
                name, keys, pos, has_gauss, spare = np.random.get_state()
                payload = dict(
                    next_step=self.stop, splats=self.splats.state_dict(),
                    optimizers={k: value.state_dict() for k, value in self.optimizers.items()},
                    schedulers=[value.state_dict() for value in schedulers], strategy=self.strategy_state,
                    component_index=self.scene.component_index, ids=self.lineage.ids,
                    birth=self.lineage.birth, next_id=self.lineage.next_id,
                    rng=dict(python=random.getstate(), numpy=(name, torch.from_numpy(keys.astype("int64")),
                                                             pos, has_gauss, spare),
                             torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(self.device)),
                )
                temporary = self.fork_path.with_suffix(".tmp")
                torch.save(payload, temporary)
                temporary.replace(self.fork_path)
            else:
                torch.save(dict(step=self.stop - 1, splats=self.splats.state_dict(),
                                ids=self.lineage.ids, birth=self.lineage.birth),
                           self.output / "ckpts" / "final_post_update.pt")
            summary["fork_sha256"] = sha256(self.fork_path)
            write_json(self.output / "completed.json", summary)

    return StageStrategy, StageRunner


def plan(scenes):
    protocol_path = A06_ARCHIVE / "protocol.json"
    archive = read_json(protocol_path)
    canonical_path = Path(__file__).with_name("a06_source_hashes_lf.json")
    canonical_sources = read_json(canonical_path)
    if set(canonical_sources) != set(archive["sources"]):
        raise RuntimeError("Cross-platform A06 source manifest does not match the archive")
    for name, digest in archive["sources"].items():
        path = REPO / name
        raw_match = sha256(path) == digest
        normalized = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if not raw_match and normalized != canonical_sources[name]:
            raise RuntimeError(f"Archived A06 source differs at {name}")
    jobs = {}
    for scene in scenes:
        job, = [row for row in archive["jobs"] if row["scene"] == scene]
        run = A06_ARCHIVE / "runs" / job["id"]
        dataset = A06_ARCHIVE / "datasets" / f"{scene}.json"
        manifest = read_json(dataset)
        data = dataset_for(scene)
        if (data / "experiment_split.json").exists():
            raise RuntimeError(f"Unexpected split override in {data}")
        for name, digest in manifest["colmap_sha256"].items():
            if sha256(data / "sparse" / "0" / name) != digest:
                raise RuntimeError(f"COLMAP file differs at {scene}/{name}")
        for view in manifest["views"]:
            if sha256(data / "images" / view["name"]) != view["sha256"]:
                raise RuntimeError(f"Image differs at {scene}/{view['name']}")
        cfg = run / "config.json"
        jobs[scene] = dict(config=str(cfg), config_sha256=sha256(cfg),
                           manifest_sha256=sha256(dataset), data=str(data))
    return dict(archive_sha256=sha256(protocol_path), runner_sha256=sha256(Path(__file__)),
                fork_before_step_index=FORK, final_updates=END, arms={k: list(v) for k, v in ARMS.items()},
                arm_columns=["opacity_resets", "splits_and_recycling"], jobs=jobs,
                development_every=8, elapsed_targets_seconds=list(ELAPSED_TARGETS),
                probe_events=list(PROBE_EVENTS), recovery_horizons=list(HORIZONS))


def resume_registration(root, requested):
    protocol = root / "protocol.json"
    if not protocol.exists():
        return requested, False
    saved = read_json(protocol)
    if saved == requested:
        return requested, False

    legacy = dict(requested, runner_sha256=LEGACY_RUNNER_SHA256)
    if saved == legacy:
        legacy_scenes = []
        for scene in requested["jobs"]:
            folder = root / scene
            if any((folder / arm / "completed.json").exists() for arm in ARMS):
                raise RuntimeError(f"The checkpoint fix cannot migrate completed branches for {scene}")
            if (folder / "prefix" / "completed.json").is_file():
                legacy_scenes.append(scene)
        return dict(requested, legacy_prefix_scenes=legacy_scenes), True

    legacy_scenes = saved.get("legacy_prefix_scenes")
    original = root / "protocol_before_checkpoint_fix.json"
    if (isinstance(legacy_scenes, list) and all(scene in requested["jobs"] for scene in legacy_scenes)
            and saved == dict(requested, legacy_prefix_scenes=legacy_scenes)
            and original.is_file() and read_json(original) == legacy):
        return saved, False
    raise RuntimeError(f"The requested protocol differs from the run in {root}")


def registered_prefix_sha(registration, scene):
    if scene in registration.get("legacy_prefix_scenes", []):
        return LEGACY_RUNNER_SHA256
    return registration["runner_sha256"]


def check_existing_prefixes(root, registration):
    for scene, job in registration["jobs"].items():
        path = root / scene / "prefix"
        if not (path / "completed.json").is_file():
            if scene in registration.get("legacy_prefix_scenes", []):
                raise RuntimeError(f"Missing migrated prefix receipt for {scene}")
            continue
        spec = dict(read_json(path / "completed.json")["spec"], **job)
        spec.update(scene=scene, archive_sha256=registration["archive_sha256"],
                    seed=read_json(Path(job["config"]))["seed"])
        receipt = prefix_receipt(path, spec, registered_prefix_sha(registration, scene))
        data = load_fork(path / "fork.pt")
        if (data["next_step"] != FORK or len(data["splats"]["means"]) != receipt["gaussians"]
                or len(data["ids"]) != receipt["gaussians"]):
            raise RuntimeError(f"Invalid fork payload for {scene}")
        print(f"Verified existing {scene}/prefix at {FORK:,} updates on CPU.", flush=True)


def run_worker(root, scene, phase):
    for directory in (REPO, REPO / "examples"):
        sys.path.insert(0, str(directory))
    import torch
    from a05_mip360_worker import Config

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    strategy_type, runner_type = worker_types()
    registration = read_json(root / "protocol.json")
    job = registration["jobs"][scene]
    output = root / scene / phase
    cfg_file = Path(job["config"])
    if registration["runner_sha256"] != sha256(Path(__file__)) or job["config_sha256"] != sha256(cfg_file):
        raise RuntimeError("The registered runner or config changed")
    config = read_json(cfg_file)
    strategy = strategy_type(**config.pop("strategy"))
    if (config["max_steps"] != END or strategy.refine_stop_iter != 20_001
            or strategy.reset_every != 3000 or strategy.refine_every != 100
            or strategy.compression_schedule or strategy.split_probe_pixels):
        raise RuntimeError("Unexpected archived A06 strategy")
    prefix = phase == "prefix"
    config.update(strategy=strategy, data_dir=job["data"], result_dir=str(output), record_experiment=False,
                  timed_eval_seconds=[] if prefix else list(ELAPSED_TARGETS),
                  eval_steps=[FORK] if prefix else [18_001, 20_001, 25_000, END])
    props = torch.cuda.get_device_properties(0)
    spec = dict(**job, scene=scene, runner_sha256=registration["runner_sha256"],
                archive_sha256=registration["archive_sha256"], seed=config["seed"],
                device=str(props.name), device_uuid=str(props.uuid), torch=str(torch.__version__),
                cuda=torch.version.cuda)
    output.mkdir(parents=True)
    runner = runner_type(Config(**config), phase, spec, registered_prefix_sha(registration, scene))
    try:
        write_json(output / "config.json", asdict(runner.cfg))
        runner.train()
    finally:
        runner.writer.close()


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def recover(prefix, branch, resets):
    samples = {(int(r["step_index"]), r["phase"], r["camera"], int(r["patch"])):
               (float(r["rgb_mse"]), float(r["gradient_mse"]), float(r["training_seconds"]))
               for r in (*prefix, *branch)}
    patches = sorted({(r["camera"], int(r["patch"])) for r in branch})
    if len(samples) != len(prefix) + len(branch) or len(patches) != 32:
        raise RuntimeError("Expected unique samples on two probe cameras with 16 patches each")
    for event in PROBE_EVENTS:
        for camera, patch in patches:
            def get(step, phase):
                return samples[step, phase, camera, patch]

            baseline = [get(event + gap, "trajectory")[:2] for gap in (-75, -50, -25)]
            noise = [max(values) - min(values) for values in zip(*baseline)]
            is_reset = event % 3000 == 0
            interventions = [("topology", "before", "after_topology" if is_reset else "after")]
            if is_reset:
                interventions.append(("opacity_reset", "after_topology", "after"))
            for edit, pre_phase, post_phase in interventions:
                pre, post = get(event, pre_phase), get(event, post_phase)
                limits = [a + n for a, n in zip(pre[:2], noise, strict=True)]
                affected = any(value > limit for value, limit in zip(post[:2], limits, strict=True))
                overlap = edit == "topology" and is_reset and resets
                recovery = None
                # The subsequent reset supersedes a topology-only probe on the same step.
                if affected and not overlap:
                    recovery = next((h for h in HORIZONS if all(
                        value <= limit for value, limit in zip(get(event + h, "trajectory")[:2], limits, strict=True)
                    )), None)
                yield dict(event=event, camera=camera, patch=patch, intervention=edit,
                           rgb_mse_pre=pre[0], rgb_mse_post=post[0], rgb_mse_noise=noise[0],
                           gradient_mse_pre=pre[1], gradient_mse_post=post[1], gradient_mse_noise=noise[1],
                           damaged_above_noise=affected, recovery_updates=recovery,
                           recovery_seconds=(None if recovery is None else
                                             get(event + recovery, "trajectory")[2] - post[2]),
                           status=("within_noise" if not affected else "overlapping_reset"
                                   if overlap else "recovered"
                                   if recovery is not None else "right_censored_90"))


def summarize(root, scenes):
    registration = read_json(root / "protocol.json")
    comparisons, effects, recoveries, survival = [], [], [], []
    for scene in scenes:
        folder = root / scene
        prefix = read_json(folder / "prefix" / "completed.json")
        if prefix["fork_sha256"] != sha256(folder / "prefix" / "fork.pt"):
            raise RuntimeError(f"Shared fork file differs from the receipt for {scene}")
        if prefix["spec"]["runner_sha256"] != registered_prefix_sha(registration, scene):
            raise RuntimeError(f"Unregistered prefix runner for {scene}")
        branch_spec = dict(prefix["spec"], runner_sha256=registration["runner_sha256"])
        initial = {int(row["birth_window"]): int(row["count"])
                   for row in csv_rows(folder / "prefix" / "lineage.csv") if row["action"] == "live"}
        for cohort, size in initial.items():
            if size < 1 or cohort >= FORK:
                raise RuntimeError(f"Invalid fork population in {scene}")
        if sum(initial.values()) != prefix["gaussians"]:
            raise RuntimeError(f"Unbalanced fork ledger in {scene}")
        evaluations = {}
        for arm, (resets, growth) in ARMS.items():
            path = folder / arm
            result = read_json(path / "completed.json")
            if (result["fork_sha256"] != prefix["fork_sha256"] or result["stop"] != END
                    or result["camera_sequence_sha256"] != prefix["camera_sequence_sha256"]
                    or result["split_sha256"] != prefix["split_sha256"] or result["spec"] != branch_spec
                    or result["reset_steps"] != ([15_000, 18_000] if resets else [])):
                raise RuntimeError(f"Unmatched branch {scene}/{arm}")
            events = [e for e in read_json(path / "growth.json") if e["step"] >= FORK]
            if [e["step"] for e in events] != list(range(FORK, 20_001, 100)) or (
                    not growth and any(e["added"] or e["recycled"] for e in events)):
                raise RuntimeError(f"Invalid edit schedule in {scene}/{arm}")
            evaluations[arm] = {(r.get("target_seconds") is not None, r.get("target_seconds", r["updates"])): r
                                for r in result["evaluations"]}
            births, deaths, final = initial.copy(), {}, {}
            for row in csv_rows(path / "lineage.csv"):
                cohort, size = int(row["birth_window"]), int(row["count"])
                action = row["action"]
                ledger = births if action == "birth" else final if action == "live" else deaths
                ledger[cohort] = ledger.get(cohort, 0) + size
            if (sum(final.values()) != result["gaussians"] or not all(
                    births.get(c, 0) - deaths.get(c, 0) == final.get(c, 0)
                    for c in births.keys() | deaths.keys() | final.keys())):
                raise RuntimeError(f"Unbalanced survival accounting in {scene}/{arm}")
            survival.extend(dict(scene=scene, arm=arm, birth_window=cohort, total_observed=size,
                                 final_alive=final.get(cohort, 0), survival=final.get(cohort, 0) / size)
                            for cohort, size in sorted(births.items()))
            recoveries.extend(dict(scene=scene, arm=arm, **row) for row in recover(
                csv_rows(folder / "prefix" / "probes.csv"), csv_rows(path / "probes.csv"), resets))
        common = set.intersection(*(set(v) for v in evaluations.values()))
        if (False, END) not in common:
            raise RuntimeError(f"Missing 30,000-update evaluation for {scene}")
        for key in sorted(common):
            baseline = evaluations["a0"][key]
            for arm, data in evaluations.items():
                row = data[key]
                if not all(math.isfinite(row[metric]) for metric in METRICS):
                    raise RuntimeError(f"Invalid scores for {scene}/{arm}")
                comparisons.append(dict(scene=scene, arm=arm, condition="elapsed" if key[0] else "updates",
                                        target=key[1], **row,
                                        **{f"delta_{metric}_vs_a0": row[metric] - baseline[metric]
                                           for metric in METRICS}))
            for metric in (*METRICS, "gaussians", "training_seconds"):
                a0, a1, a2, a3 = (evaluations[a][key][metric] for a in ARMS)
                effects.append(dict(scene=scene, condition="elapsed" if key[0] else "updates", target=key[1],
                                    metric=metric, reset_effect_with_growth=a0 - a1,
                                    reset_effect_without_growth=a2 - a3, growth_effect_with_reset=a0 - a2,
                                    growth_effect_without_reset=a1 - a3, interaction=a0 - a1 - a2 + a3))
    write_csv(root / "comparisons.csv", comparisons)
    write_csv(root / "factorial_effects.csv", effects)
    write_csv(root / "cohort_survival.csv", survival)
    write_csv(root / "patch_recovery.csv", recoveries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scenes", nargs="+", choices=DEVELOPMENT_SCENES, default=["bonsai"])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify inputs and any completed prefixes on CPU")
    mode.add_argument("--run", action="store_true", help="Train one prefix and four sequential branches per scene")
    mode.add_argument("--worker", nargs=2, metavar=("SCENE", "PHASE"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.out.resolve()
    if args.worker:
        run_worker(root, *args.worker)
        return
    scenes = tuple(dict.fromkeys(args.scenes))
    registration = plan(scenes)
    if args.check:
        registration, _ = resume_registration(root, registration)
        check_existing_prefixes(root, registration)
        print(f"Verified archived A06 code and datasets for {', '.join(scenes)}. No training started.")
        return
    env = os.environ.copy()
    compiler_environment(env)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    for key, default in dict(TORCH_CUDA_ARCH_LIST="7.5", NUM_CHANNELS="3,4", MAX_JOBS="6",
                             OMP_NUM_THREADS="6", TQDM_MININTERVAL="30").items():
        env.setdefault(key, default)
    env.setdefault("TORCH_EXTENSIONS_DIR", str(REPO / ".cache/torch_extensions"))
    env.setdefault("TORCH_HOME", str(REPO / ".cache/torch"))
    with lock(root / ".stage2.lock"):
        protocol_path = root / "protocol.json"
        registration, migrate = resume_registration(root, registration)
        if migrate:
            check_existing_prefixes(root, registration)
            original = root / "protocol_before_checkpoint_fix.json"
            if original.exists():
                if original.read_bytes() != protocol_path.read_bytes():
                    raise RuntimeError(f"Existing protocol backup differs at {original}")
            else:
                temporary = original.with_suffix(".tmp")
                temporary.write_bytes(protocol_path.read_bytes())
                temporary.replace(original)
            write_json(protocol_path, registration)
        elif not protocol_path.exists():
            write_json(protocol_path, registration)
        for scene in scenes:
            for phase in ("prefix", *ARMS):
                destination = root / scene / phase
                if (destination / "completed.json").is_file():
                    print(f"Using completed {scene}/{phase}", flush=True)
                    continue
                if destination.exists():
                    # Keep interrupted artifacts and retry only this phase.
                    if destination.resolve().parent != root / scene or destination.is_symlink():
                        raise RuntimeError(f"Unexpected location for interrupted phase {destination}")
                    destination.rename(destination.with_name(f"{phase}_interrupted_{uuid4().hex[:8]}"))
                print(f"Starting {scene}/{phase}", flush=True)
                command = [sys.executable, "-u", str(Path(__file__).resolve()), str(root),
                           "--worker", scene, phase]
                run_logged(command, env, root / f"{scene}_{phase}.log")
                if not (destination / "completed.json").is_file():
                    raise RuntimeError(f"{scene}/{phase} returned without a completion receipt")
        summarize(root, scenes)


if __name__ == "__main__":
    main()
