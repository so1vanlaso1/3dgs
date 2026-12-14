"""Repeat native A05-Abs replay from a verified Stage 2 result bundle."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
import zipfile

import run_stage2_a6000 as stage


class PilotBundle:
    def __init__(self, archive):
        self.archive = archive
        indexes = [name for name in archive.namelist() if name.endswith("/artifact_sha256.json")]
        if len(indexes) != 1:
            raise ValueError("Expected one Stage 2 artifact index")
        self.prefix = indexes[0].removesuffix("artifact_sha256.json")
        self.files = json.loads(archive.read(indexes[0]))

    def verify(self, name, digest, size):
        expected = self.files[name]
        if digest != expected["sha256"] or size != expected["bytes"]:
            raise ValueError(f"Artifact hash or size mismatch: {name}")

    def read(self, name):
        data = self.archive.read(self.prefix + name)
        self.verify(name, hashlib.sha256(data).hexdigest(), len(data))
        return data

    def unpack_fork(self, directory):
        name = "fork_pre_refine.pt"
        path = directory / "archived_fork.pt"
        with self.archive.open(self.prefix + name) as source, path.open("wb") as dest:
            shutil.copyfileobj(source, dest)
        self.verify(name, stage.sha(path), path.stat().st_size)
        return path


def source_differences(manifest):
    differences = []
    for name, expected in manifest["source_sha256"].items():
        path = stage.REPO / name
        if not path.is_file() or stage.sha(path) != expected:
            if os.name == "nt" and path.is_file():
                normalized = path.read_bytes().replace(b"\r\n", b"\n")
                if hashlib.sha256(normalized).hexdigest() == expected:
                    continue
            differences.append(name)
    return differences


def capture_window(run, fork_step, horizons, validation, *, checkpoint=None):
    golden, trace, losses = {}, [], []
    if checkpoint is None:
        stage.seed_all()
        run.capture_fork = True
        while run.step < fork_step:
            run.update()
        if run.fork is None or run.fork["step"] != fork_step:
            raise RuntimeError(f"The fresh native run did not select the archived fork step {fork_step}")
    else:
        if run.restore(checkpoint) != "before_refinement" or run.step != fork_step:
            raise ValueError("The archived checkpoint is not at the reported pre-refinement step")
        run.replay_fork()
    for horizon in range(max(horizons) + 1):
        if horizon:
            losses.append(run.update())
        trace.append(run.telemetry())
        if horizon in horizons:
            print(f"{run.path.name}: sampling horizon {horizon}", flush=True)
            golden[horizon] = stage.capture_reference(run, validation)
    trace[0]["loss"] = None
    for row, loss in zip(trace[1:], stage.torch.stack(losses).cpu().tolist()):
        row["loss"] = stage.metrics_number(loss)
    stage.write_json(run.path / "trace.json", trace)
    return golden, trace


def compare_window(run, checkpoint, validation, horizons, original_horizons, golden, trace, reference_path):
    print(f"Restoring {run.path.name}", flush=True)
    replay = stage.run_branch(run, checkpoint, validation, None, native=True, golden=golden, horizons=horizons)
    fields = ("step", "camera", "count", "sh_degree", "learning_rates", "parameter_bytes", "adam_bytes")
    schedule_match = len(trace) == len(replay["trace"]) and all(
        a[k] == b[k] for a, b in zip(trace, replay["trace"]) for k in fields)
    losses = [abs(a["loss"] - b["loss"]) for a, b in zip(trace[1:], replay["trace"][1:])
              if a["loss"] is not None and b["loss"] is not None]
    max_loss = max(losses, default=None)
    loss_pass = len(losses) == max(horizons) and max_loss <= stage.TOLERANCES["loss_max_abs"]
    first, last = trace[0]["step"], trace[-1]["step"]
    reference_actions = stage.actions_in_window(reference_path, first, last)
    replay_actions = stage.actions_in_window(run.path, first, last)
    different_steps = sorted({row["step"] for row in reference_actions + replay_actions
                              if row not in reference_actions or row not in replay_actions})
    selection_changes = []
    for step in different_steps:
        split = f"{step:05d}_split.npz"
        if (reference_path / split).is_file() and (run.path / split).is_file():
            with stage.np.load(reference_path / split) as a, stage.np.load(run.path / split) as b:
                left, right = set(a["parent"].tolist()), set(b["parent"].tolist())
            selection_changes.append({"step": step, "reference_only": sorted(left - right),
                                      "replay_only": sorted(right - left)})
    samples = replay["samples"]
    return {
        "scope": "diagnostic native continuation comparison",
        "original_horizons_pass": (replay["valid"] and schedule_match and loss_pass
                                   and reference_actions == replay_actions
                                   and all(row["pass"] for row in samples if row["horizon"] in original_horizons)),
        "trace_exact_fields_match": schedule_match, "maximum_abs_loss_delta": max_loss,
        "loss_pass": loss_pass, "actions_match": reference_actions == replay_actions,
        "different_action_steps": different_steps, "split_parent_changes": selection_changes,
        "first_probed_horizon_with_numeric_difference": next((
            row["horizon"] for row in samples
            if row["render_max_abs"] or any(tensor["max_abs"] for tensor in row["tensors"].values())
        ), None),
        "first_probed_horizon_outside_tolerances": next((row["horizon"] for row in samples if not row["pass"]), None),
        "samples": samples,
        "reference_actions": reference_actions,
        "replay_actions": replay_actions,
    }


def run_diagnostic(args, root, scratch):
    with zipfile.ZipFile(args.pilot_zip) as archive_file:
        archive = PilotBundle(archive_file)
        manifest = json.loads(archive.read("baseline_manifest.json"))
        prior = json.loads(archive.read("replay_report.json"))
        event = json.loads(archive.read("fork_event.json"))
        if not event["qualifies"] and not args.local_check:
            raise ValueError("Expected a Stage 2 pilot with a qualifying fork")
        if manifest["replay_tolerances"] != stage.TOLERANCES:
            raise ValueError("The current replay tolerances differ from the archived protocol")
        saved_env = manifest["environment"]
        if args.gpu or not args.local_check:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu or saved_env["environment"]["CUDA_VISIBLE_DEVICES"] or (
                "GPU-" + saved_env["device_uuid"].removeprefix("GPU-"))
        current = stage.configure_runtime(pilot=not args.local_check)
        env_fields = ("device_uuid", "torch", "torch_cuda", "compute_capability", "packages", "python", "cudnn")
        env_diff = {key: {"pilot": saved_env[key], "current": current[key]} for key in env_fields
                    if saved_env[key] != current[key]}
        for key in ("TORCH_CUDA_ARCH_LIST", "NUM_CHANNELS", "CUBLAS_WORKSPACE_CONFIG"):
            if saved_env["environment"][key] != current["environment"][key]:
                env_diff[key] = {"pilot": saved_env["environment"][key], "current": current["environment"][key]}
        source_diff = source_differences(manifest)
        glm_revision = stage.command("git", "-C", str(stage.REPO / "gsplat/cuda/csrc/third_party/glm"),
                                     "rev-parse", "HEAD")
        settings = manifest["protocol"]
        proto = stage.Protocol(**{**settings, "horizons": tuple(settings["horizons"])})
        diagnostic_horizons = {1, proto.refine_every - 1}
        horizons = tuple(sorted(set(proto.horizons) | {h for h in diagnostic_horizons if 0 < h < max(proto.horizons)}))
        settings = {}
        source = args.data_dir or stage.REPO / "data/bonsai_factor4"
        _, views, _, optimization, validation = stage.prepare_inputs(
            source.resolve(), proto, root, settings, audit_exposure=False)
        input_fields = ("cameras_sha256", "split_sha256", "files_sha256")
        input_diff = [key for key in input_fields if manifest["inputs"][key] != settings["inputs"][key]]
        provenance = {
            "archive_name": args.pilot_zip.name, "archive_fork_sha256": archive.files["fork_pre_refine.pt"]["sha256"],
            "archive_revision": manifest["revision"], "diagnostic_revision": stage.command("git", "rev-parse", "HEAD"),
            "environment_differences": env_diff, "source_differences": source_diff, "input_differences": input_diff,
            "current_environment": current, "python_executable": sys.executable, "local_check": args.local_check,
            "glm_revision": {"pilot": manifest["glm_revision"], "current": glm_revision},
            "fork": event, "original_horizons": proto.horizons, "probe_horizons": horizons,
            "tolerances": stage.TOLERANCES, "prior_native_replay_pass": prior["native_replay_pass"],
        }
        stage.write_json(root / "provenance.json", provenance)
        changed_model_sources = set(source_diff) - {"scripts/run_stage2_a6000.py"}
        if not args.local_check and (input_diff or changed_model_sources or glm_revision != manifest["glm_revision"]):
            raise ValueError("The replay input data or model sources differ. See provenance.json.")
        if env_diff:
            print("The environment differs from the archived pilot. See provenance.json.", flush=True)
        order = json.loads(archive.read("camera_orders.json"))["reserved"]
        if len(order) != proto.updates or not set(order) <= set(optimization):
            raise ValueError("The archived camera order does not match the optimization pool")
        with (scratch / "initial_splats.pt").open("wb") as stream:
            stream.write(archive.read("initial_splats.pt"))
        initial = stage.torch.load(scratch / "initial_splats.pt", map_location="cpu", weights_only=True)
        init = manifest["initializer"]
        if stage.tensor_sha(initial) != init["sha256"]:
            raise ValueError("The initializer tensor hash differs from the baseline manifest")
        optimizer_specs = {name: (spec["lr"], spec["defaults"]) for name, spec in init["optimizers"].items()}
        identity = {"initial_sha256": init["sha256"], "cameras_sha256": manifest["inputs"]["cameras_sha256"],
                    "camera_orders_sha256": manifest["camera_orders_sha256"], "view_pool": "reserved", "strategy": "a05"}
        archived_fork = archive.unpack_fork(scratch)

    def new_run(path):
        return stage.Run(path, proto, initial, optimizer_specs, views, order, init["scene_scale"], True, identity)

    results = {}
    fresh = new_run(scratch / "fresh_reference")
    print(f"Running the first {event['step'] + max(horizons) + 1} updates for an uninterrupted reference", flush=True)
    golden, trace = capture_window(fresh, event["step"], horizons, validation)
    fresh_fork = fresh.path.parent / "fork_pre_refine.pt"
    stage.write_json(root / "fresh_fork_event.json", fresh.fork)
    shutil.copyfile(fresh.path / "trace.json", root / "fresh_reference_trace.json")
    fresh.lineage.run = None
    ref_path = fresh.path
    del fresh
    replay = new_run(root / "fresh_restore")
    results["fresh_reference_vs_restored_fresh_fork"] = compare_window(
        replay, fresh_fork, validation, horizons, proto.horizons, golden, trace, ref_path)
    replay.lineage.run = None
    del replay, golden, trace

    reference = new_run(root / "archived_restore_1")
    print("Repeating the original saved fork", flush=True)
    golden, trace = capture_window(reference, event["step"], horizons, validation, checkpoint=archived_fork)
    reference.lineage.run = None
    ref_path = reference.path
    del reference
    for index in (2, 3):
        replay = new_run(root / f"archived_restore_{index}")
        results[f"archived_restore_1_vs_{index}"] = compare_window(
            replay, archived_fork, validation, horizons, proto.horizons, golden, trace, ref_path)
        replay.lineage.run = None
        del replay
    stage.write_json(root / "diagnosis.json", results)
    return {name: data["original_horizons_pass"] for name, data in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_zip", type=Path, help="Original Stage 2 result ZIP on this machine")
    parser.add_argument("--gpu", help="NVIDIA UUID or device index. Defaults to the GPU recorded in the pilot.")
    parser.add_argument("--data-dir", type=Path, help="Existing prepared Bonsai directory")
    parser.add_argument("--output", type=Path, help="New directory for the diagnostic and its ZIP")
    parser.add_argument("--local-check", action="store_true", help="Allow a different device and environment for wiring checks")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = (args.output or stage.REPO / "results" / f"stage2_replay_diagnostic_{stamp}").resolve()
    if Path(f"{root}.zip").exists():
        raise FileExistsError(f"{root}.zip")
    root.mkdir(parents=True)
    try:
        with tempfile.TemporaryDirectory(prefix="stage2-replay-", dir=root.parent) as directory:
            outcomes = run_diagnostic(args, root, Path(directory))
        status, exit_code = {"status": "completed", "comparisons_pass": outcomes, "local_check": args.local_check}, 0
    except (Exception, KeyboardInterrupt):
        failure = traceback.format_exc()
        (root / "failure.log").write_text(failure, encoding="utf-8")
        print(failure, flush=True)
        status, exit_code = {"status": "failed", "detail": "failure.log"}, 1
    stage.write_json(root / "status.json", status)
    stage.bundle(root)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
