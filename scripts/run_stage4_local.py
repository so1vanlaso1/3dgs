"""Benchmark exploratory Stage 4 selectors against the immutable Stage 3 archive."""

import argparse
import gc
import math
import os
from pathlib import Path
import time

os.environ["GSPLAT_ORDERED_RASTER_BACKWARD"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

import run_stage2_a6000 as s2
from stage3_inputs import EVENTS, HORIZONS, context_for, new_run, read_json
from stage3_experiment import apply_edit, freeze_masks, free_run, make_plan, verified_restore


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def prepare(event, folder, receipt, plan, context, proto, fork):
    # Rebuild the archived proposal pool. Charge the common machinery to every level.
    root = folder / "setup"
    root.mkdir()
    initial = new_run(root / "fork", context, proto)
    native = new_run(root / "native", context, proto)
    verified_restore(initial, fork)
    verified_restore(native, fork)
    native.replay_fork()
    start = now()
    rebuilt = make_plan(initial, native, receipt, context, fork.parent)
    regions = [key for key, spec in rebuilt["comparisons"].items() if spec["type"] == "b" and spec["scale"] == 16]
    assert len(regions) == 2
    for key in regions:
        assert rebuilt["comparisons"][key] == plan["comparisons"][key]
        for action in plan["comparisons"][key]["candidates"]:
            assert rebuilt["branches"][action] == plan["branches"][action]
    proposal_seconds = now() - start
    start = now()
    selected = {k: rebuilt["masks"][k] for k in regions}
    views = {k: plan["views"][k] for k in ("dev_a", "dev_b")}
    freeze_masks(initial, dict(masks=selected, views=views), root)
    masks = {key: {} for key in regions}
    with np.load(root / "masks.npz") as fresh, np.load(event / "registration/masks.npz") as archive:
        for index in sum(views.values(), []):
            h, w = context["views"][index][0].shape[1:3]
            for key in regions:
                name = f"{index}_{key}"
                if not np.array_equal(fresh[name], archive[name]):
                    raise ValueError(f"Changed selection mask {name}")
                valid = np.unpackbits(fresh[name], count=h*w).reshape(h, w).astype(bool)
                if valid.any():
                    masks[key][index] = torch.from_numpy(valid).cuda()
    mask_seconds = now() - start
    free_run(initial)
    free_run(native)
    return regions, masks, proposal_seconds, mask_seconds


@torch.no_grad()
def score(run, masks, views):
    output = {}
    for fold, cameras in views.items():
        errors, counts = [], []
        for index in cameras:
            if index not in masks:
                continue
            rgb, _, _ = run.render(index)
            # Same arithmetic and camera pooling as the archived selection metric.
            target = run.views[index][0][0].float() / 255
            values = (rgb[0].clamp(0, 1) - target).square().mean(-1)[masks[index]]
            errors.append(values.mean())
            counts.append(values.numel())
        output[fold] = math.fsum(a*b for a, b in zip(torch.stack(errors).tolist(), counts)) / sum(counts)
    return output


def branch(path, context, proto, fork, plan, region, masks, level, action):
    from stage4_local import LocalAdam, audit, forward, neighbor_ids

    stats = {}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = now()
    run = new_run(path, context, proto)
    verified_restore(run, fork)
    stats["restore"] = now() - start
    start = now()
    ids = neighbor_ids(run, plan["masks"][region]) if level != "L0" else None
    next_id = run.lineage.next_id
    apply_edit(run, plan["branches"][action])
    local = LocalAdam(run, ids, next_id) if ids is not None else None
    stats["edit_and_neighborhood"] = now() - start
    views = {k: plan["views"][k] for k in ("dev_a", "dev_b")}
    audit_camera = max(masks, key=lambda i: int(masks[i].sum()))
    initial_digest = local.frozen_digest() if local else None
    audits, scores, rects = {}, {}, []
    stats.update(optimization=0., selection_render=0.)
    peak = {k: 0 for k in s2.gpu_peaks()}

    def collect_peak():
        for key, val in s2.gpu_peaks().items():
            peak[key] = max(peak[key], val)

    for step in range(101):
        if step:
            start = now()
            if level == "L0":
                run.update(frozen=True)
            else:
                run.step += 1
                index = run.order[run.step]
                _, rect, loss = forward(run, index, local, level)
                if loss is not None:
                    loss.backward()
                local.step()
                if level == "L2":
                    image = run.views[index][0]
                    coverage = 0. if rect is None else (rect[2]-rect[0])*(rect[3]-rect[1])/image[0].numel()*3
                    rects.append({"camera": index, "rectangle": rect, "fraction": coverage})
                del loss, _
            stats["optimization"] += now() - start
        if step in HORIZONS:
            start = now()
            scores[step] = score(run, masks, views)
            stats["selection_render"] += now() - start
        collect_peak()
        if level == "L2" and step in (0, 100):
            audits[step] = audit(run, audit_camera, local)
            torch.cuda.reset_peak_memory_stats()
    if local and initial_digest != local.frozen_digest():
        raise ValueError("Frozen parameter or Adam state changed")
    if local and any(int(opt.state[opt.param_groups[0]["params"][0]]["step"].item()) !=
                     int(run.optimizers[n].state[run.splats[n]]["step"].item()) + 100
                     for n, opt in local.optim.items()):
        raise ValueError("Active optimizer clock did not advance by 100")
    output = dict(scores=scores, phases=stats, audits=audits, support=rects, **peak,
                  frozen_sha256=initial_digest, active_count=len(local.rows) if local else len(run.lineage.ids))
    free_run(run)
    s2.write_json(path / "measurements.json", output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=Path("results/stage3_local_20261129"))
    cli.add_argument("--output", type=Path, required=True, help="New directory for this run")
    args = cli.parse_args()
    root, archive = args.output.resolve(), args.archive.resolve()
    root.mkdir(parents=True, exist_ok=False)
    registration = read_json(archive / "registration.json")
    archive_hashes = read_json(archive / "artifact_sha256.json")
    for path in ("registration.json", "interventions.jsonl", "stage3_summary.json"):
        assert s2.sha(archive / path) == archive_hashes[path]["sha256"]
    s2.write_json(root / "environment.json", s2.configure_runtime(pilot=False))
    import fused_ssim  # This pilot requires the archived valid-padding implementation.

    s2.write_json(root / "provenance.json", {str(p): s2.sha(p) for p in (
        Path(__file__), Path(__file__).with_name("stage4_local.py"),
        s2.REPO / "stages_result/STAGE4_PROTOCOL.md", archive / "artifact_sha256.json")})
    for label, scene, seed, _ in EVENTS:
        event, folder = archive / label, root / label
        folder.mkdir()
        for filename, key in (("registration/plan.json", "plan_sha256"), ("input.json", "input_sha256"),
                              ("registration/masks.npz", "masks_sha256")):
            assert s2.sha(event / filename) == registration["events"][label][key]
        receipt, plan = read_json(event / "input.json"), read_json(event / "registration/plan.json")
        context = context_for(root, scene, seed)
        assert s2.sha(context["order_file"]) == receipt["order_sha256"]
        assert context["identity"]["cameras_sha256"] == receipt["camera_sha256"]
        proto = s2.Protocol(**dict(receipt["protocol"], horizons=HORIZONS))
        fork = Path(receipt["checkpoint_location"]) / "fork_pre_refine.pt"
        for name, digest in receipt["files"].items():
            assert s2.sha(fork.parent / name) == digest
        start = now()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        regions, masks, proposals, mask_time = prepare(event, folder, receipt, plan, context, proto, fork)
        s2.write_json(folder / "setup.json", dict(total_seconds=now()-start, proposal_seconds=proposals,
                      mask_seconds=mask_time, **s2.gpu_peaks()))
        for region in regions:
            for level in ("L0", "L1", "L2"):
                for action in plan["comparisons"][region]["candidates"]:
                    path = folder / region / level / action
                    path.parent.mkdir(exist_ok=True, parents=True)
                    branch(path, context, proto, fork, plan, region, masks[region], level, action)
                    print(label, region, level, action, flush=True)
        del context, masks
        gc.collect()


if __name__ == "__main__":
    main()
