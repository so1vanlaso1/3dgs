"""Register edits and replay full-scene CF-001 trajectories."""

from collections import defaultdict
import gc
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from gsplat.relocation import compute_relocation
from gsplat.strategy.ops import remove, split
import run_stage2_a6000 as stage2
from stage3_inputs import (
    EVENTS, HORIZONS, MAX_GROUP_ANCHORS, MAX_REGISTERED_RUNTIME, NATIVE_TIME_LIMIT,
    PROPOSALS, SCALES, TRAIN_EVAL_VIEWS, context_for, new_run, read_json,
)


def experiment_inputs(root, label):
    event = root / label
    receipt = read_json(event / "input.json")
    context = context_for(root, receipt["scene"], receipt["seed"])
    location = Path(receipt["checkpoint_location"])
    for name, checksum in receipt["files"].items():
        if stage2.sha(location / name) != checksum:
            raise ValueError(f"{label}: registered input {name} changed")
    if (stage2.sha(context["order_file"]) != receipt["order_sha256"] or
            context["identity"]["cameras_sha256"] != receipt["camera_sha256"]):
        raise ValueError(f"{label}: registered views or order changed")
    proto = dict(receipt["protocol"])
    proto["horizons"] = tuple(proto["horizons"])
    return event, receipt, context, stage2.Protocol(**proto), location


def verified_restore(run, checkpoint):
    if run.restore(checkpoint) != "before_refinement":
        raise ValueError("CF-001 requires a pre-refinement fork")


def free_run(run):
    run.lineage.run = None


def group_pool(rows, xyz, in_view, native, residual, seed, fold_a, fold_b):
    rng = np.random.default_rng(seed)
    rankings = (np.argsort(-native, kind="stable"), np.argsort(-residual, kind="stable"),
                rng.permutation(len(rows)))
    tree = cKDTree(xyz[rows])
    output = {}
    for size in SCALES:
        used, groups, visited = set(), [], set()
        for rank in zip(*(r[:MAX_GROUP_ANCHORS] for r in rankings)):
            for anchor in rank:
                anchor = int(anchor)
                if anchor in used or anchor in visited:
                    continue
                visited.add(anchor)
                support = in_view[anchor]
                if not (support[fold_a].any() and support[fold_b].any()):
                    continue
                distances, nearby = tree.query(xyz[rows[anchor]], k=min(len(rows), max(128, size * 8)),
                                               distance_upper_bound=.15)
                nearby = nearby[np.isfinite(distances)]
                nearby = [int(i) for i in nearby if i not in used
                          and int((in_view[i] & support).sum()) * 2 >= int(support.sum())
                          and in_view[i, fold_a].any() and in_view[i, fold_b].any()]
                if len(nearby) < size:
                    continue
                chosen = np.array(nearby[:size])
                used.update(chosen)
                groups.append({
                    "name": f"g{len(groups)}", "rows": rows[chosen].tolist(),
                    "anchor_row": int(rows[anchor]),
                    "anchor_views": np.flatnonzero(support).tolist(),
                    "shared_views": np.flatnonzero(in_view[chosen].all(axis=0)).tolist(),
                    "native_score": float(native[chosen].mean()),
                    "residual_score": float(residual[chosen].mean()),
                    "maximum_anchor_distance": float(np.linalg.norm(
                        xyz[rows[chosen]] - xyz[rows[anchor]], axis=1).max()),
                })
                if len(groups) == PROPOSALS:
                    break
            if len(groups) == PROPOSALS:
                break
        output[size] = groups
    return output


def low_opacity_donors(xyz, opacity, eligible, common_prune):
    possible = np.ones(len(xyz), dtype=bool)
    possible[eligible] = False
    possible[common_prune] = False
    possible &= opacity <= np.quantile(opacity[~np.isin(np.arange(len(xyz)), common_prune)], .25)
    donor_rows = np.flatnonzero(possible)
    tree = cKDTree(xyz[donor_rows])

    ranked_donors = donor_rows[np.lexsort((donor_rows, opacity[donor_rows]))]

    def match(recipients, allow_scene_wide=False):
        fallback = iter(ranked_donors)
        distances, neighbors = tree.query(xyz[recipients], k=min(len(donor_rows), 128), distance_upper_bound=.25)
        chosen, used = [], set()
        for depth, indices in zip(distances, neighbors):
            options = (int(row) for row in donor_rows[indices[np.isfinite(depth)]] if row not in used)
            donor = min(options, key=lambda row: (opacity[row], row), default=None)
            if donor is None and allow_scene_wide:
                donor = next((int(row) for row in fallback if row not in used), None)
            if donor is None:
                return None
            used.add(donor)
            chosen.append(donor)
        return chosen

    return match


@torch.no_grad()
def center_visibility(run, rows, views):
    means = run.splats["means"][rows]
    visibility = []
    for index in views:
        image, w2c, K, _ = run.views[index]
        points = means @ w2c[0, :3, :3].T + w2c[0, :3, 3]
        homogeneous = points @ K[0].T
        x, y = (homogeneous[:, :2] / homogeneous[:, 2:]).unbind(-1)
        visibility.append((points[:, 2] > .01) & (x >= 0) & (y >= 0) &
                          (x < image.shape[2]) & (y < image.shape[1]))
    return torch.stack(visibility, dim=1).cpu().numpy()


def make_plan(run, native_run, receipt, context, location):
    event = receipt["event"]
    with np.load(location / "fork_candidates.npz") as data:
        rows = data["row"]
        ids = data["ids"]
        native = data["score"]
        residual = data["error_mass"] / data["score_count"].clip(min=1)
        selected = rows[data["native_selected"]]
    parent_ids = run.lineage.ids.cpu().numpy()
    if not np.array_equal(parent_ids[rows], ids) or len(selected) != event["slots"] or len(rows) != event["eligible"]:
        raise ValueError("Recorded eligibility, lineage or available slots did not match")
    xyz = run.splats["means"].detach().cpu().numpy()
    opacity = run.splats["opacities"].detach().sigmoid().flatten().cpu().numpy()
    actual_parent_ids = native_run.lineage.parents[native_run.lineage.ids >= run.lineage.next_id].cpu().numpy()
    actual_surviving = set(actual_parent_ids.tolist())
    expected_native = set(parent_ids[selected].tolist())
    if not actual_surviving <= expected_native:
        raise ValueError("Native A05 selected unexpected parents on replay")
    with np.load(native_run.path / f"{event['step']:05d}_split.npz") as split_log:
        actual_native = set(split_log["parent"].tolist())
    if actual_native != expected_native:
        raise ValueError("Native A05 replay did not select the registered parents")
    prune_log = native_run.path / f"{event['step']:05d}_prune.npz"
    pruned_ids = []
    if prune_log.is_file():
        with np.load(prune_log) as pruned:
            pruned_ids = pruned["removed"].tolist()
    common_prune = np.flatnonzero(np.isin(parent_ids, pruned_ids)).tolist()
    child_prunes = len(pruned_ids) - len(common_prune)
    safe = ~np.isin(rows, common_prune)
    fold_a, fold_b = context["dev"][::2], context["dev"][1::2]
    training = list(dict.fromkeys(context["order"][event["step"] + 1:]))[:TRAIN_EVAL_VIEWS]
    in_view = center_visibility(run, rows[safe], context["dev"])
    seed = receipt["seed"] * 10000 + event["step"]
    groups = group_pool(rows[safe], xyz, in_view, native[safe], residual[safe], seed,
                        np.arange(0, len(context["dev"]), 2), np.arange(1, len(context["dev"]), 2))
    for proposals in groups.values():
        for proposal in proposals:
            for name in ("anchor_views", "shared_views"):
                proposal[name] = [context["dev"][i] for i in proposal[name]]

    find_donors = low_opacity_donors(xyz, opacity, rows, common_prune)
    plans, branches, masks, infeasible = {}, {}, {}, []

    def mask(name, recipients, donors=()):
        target = masks.setdefault(name, {"recipients": set(), "donors": set()})
        target["recipients"].update(recipients)
        target["donors"].update(donors)

    def branch(name, operation, regions, recipients=(), donors=(), common=()):
        value = {"operation": operation, "recipients": list(recipients), "donors": list(donors),
                 "common_prune": list(common), "regions": sorted(set(regions))}
        if name in branches:
            existing = branches[name]
            if any(value[k] != existing[k] for k in value if k != "regions"):
                raise ValueError(f"Conflicting branch ID {name}")
            existing["regions"] = sorted(set(existing["regions"] + value["regions"]))
        else:
            branches[name] = value
        return name

    def register_comparison(name, kind, scale, candidates, control, keep, target, extras=None):
        plans[name] = {"type": kind, "scale": scale, "candidates": candidates, "control": control,
                       "keep": keep, "target": target, "unrelated": f"unrelated_{target}", **(extras or {})}

    def region_names(target):
        return [target, f"unrelated_{target}"]

    randomizer = np.random.default_rng(seed + 11)
    event_indices = np.flatnonzero(safe & (opacity[rows] * run.strategy.opacity_reduction >= run.strategy.prune_opa))
    n = len(selected)
    if child_prunes or len(event_indices) < n or np.isin(selected, common_prune).any():
        infeasible.append({"comparison": "a_event", "reason": "Native child pruning or insufficient matched parents",
                           "native_child_prunes": child_prunes, "available_event_spares": len(event_indices)})
    else:
        ranked = event_indices[np.argsort(-residual[event_indices], kind="stable")]
        groups["event"] = [
            {"name": "native", "rows": selected.tolist(), "native_score": 1},
            {"name": "residual", "rows": rows[ranked[:n]].tolist(), "native_score": 0},
            {"name": "random", "rows": rows[randomizer.choice(event_indices, n, replace=False)].tolist(),
             "native_score": 0},
        ]

    for scale, proposals in groups.items():
        if len(proposals) < 3:
            infeasible.append({"comparison": f"a_{scale}", "reason": "Fewer than three feasible disjoint proposals",
                               "proposals": len(proposals)})
            continue
        target = f"a_{scale}"
        names = region_names(target)
        common = common_prune if scale == "event" else []
        ids_by_group = {}
        for proposal in proposals:
            ids_by_group[proposal["name"]] = branch(f"split_{scale}_{proposal['name']}", "split", names,
                                                     proposal["rows"], common=common)
            mask(target, proposal["rows"], common)
        if scale == "event":
            policies = {key: ids_by_group[key] for key in ("native", "residual", "random")}
            keep = "keep_event_1"
        else:
            policies = {
                "native": ids_by_group[max(proposals, key=lambda x: x["native_score"])["name"]],
                "residual": ids_by_group[max(proposals, key=lambda x: x["residual_score"])["name"]],
                "random": randomizer.choice(list(ids_by_group.values())).item(),
            }
            keep = "keep_1"
        register_comparison(target, "a", scale, list(ids_by_group.values()), policies["native"], keep, target,
                            {"policies": policies})
        if scale == 1:
            continue

        paired = []
        for proposal in proposals:
            donors = find_donors(proposal["rows"], allow_scene_wide=scale == "event")
            if donors is None:
                infeasible.append({"comparison": f"b_c_{scale}_{proposal['name']}",
                                   "reason": "Could not match unique local low-opacity donors"})
            else:
                distances = np.linalg.norm(xyz[proposal["rows"]] - xyz[donors], axis=1)
                proposal["donor_matching"] = {
                    "local_radius": .25, "beyond_local_radius": int((distances > .25).sum()),
                    "maximum_distance": float(distances.max()), "median_distance": float(np.median(distances)),
                }
                paired.append({**proposal, "donors": donors})
        if scale != "event" and len(paired) >= 2:
            native_group = max(paired, key=lambda x: x["native_score"])
            residual_group = max((p for p in paired if p is not native_group), key=lambda x: x["residual_score"])
            for proposal in (native_group, residual_group):
                group = proposal["name"]
                b_target = f"b_{scale}_{group}"
                names = region_names(b_target)
                recipients, donors = proposal["rows"], proposal["donors"]
                mask(b_target, recipients, donors)
                choices = {
                    "keep": "keep_1",
                    "split": branch(f"split_{scale}_{group}", "split", names, recipients),
                    "prune": branch(f"prune_{scale}_{group}", "prune", names, donors=donors),
                    "relocate": branch(f"relocate_{scale}_{group}", "relocate", names, recipients, donors),
                }
                register_comparison(b_target, "b", scale, list(choices.values()), "keep_1", "keep_1", b_target,
                                    {"policies": choices})
        c_target = f"c_{scale}"
        c_options = ["keep_1"]
        if not paired or not any(f"split_{scale}_{p['name']}" == policies["native"] for p in paired):
            infeasible.append({"comparison": c_target, "reason": "Fixed-count heuristic lacks matched donors"})
            continue
        if len(paired) < 2:
            infeasible.append({"comparison": c_target, "reason": "Fewer than two feasible spatial proposals"})
            continue
        control = None
        donor_by_branch = {}
        for proposal in paired:
            group = proposal["name"]
            recipients, donors = proposal["rows"], proposal["donors"]
            donor_target = f"donor_{scale}_{group}"
            mask(c_target, recipients, donors)
            mask(donor_target, (), donors)
            names = region_names(c_target) + [donor_target]
            relocate = branch(f"relocate_{scale}_{group}", "relocate", names, recipients, donors)
            replace = branch(f"replace_{scale}_{group}", "replace", names, recipients, donors)
            c_options.extend((relocate, replace))
            donor_by_branch.update({relocate: donor_target, replace: donor_target})
            if f"split_{scale}_{group}" == policies["native"]:
                control = replace
        register_comparison(c_target, "c", scale, c_options, control, "keep_1", c_target,
                            {"donor_regions": donor_by_branch})

    regular = set(masks)
    regular.update(f"unrelated_{key}" for key in masks if not key.startswith("donor_"))
    for index in range(1, 4):
        branch(f"keep_{index}", "keep", regular)
        if "a_event" in plans:
            branch(f"keep_event_{index}", "keep", region_names("a_event"), common=common_prune)
    for value in branches.values():
        for key in ("recipients", "donors", "common_prune"):
            value[f"{key}_ids"] = parent_ids[np.array(value[key], dtype=int)].tolist()
    return {
        "event": event, "views": {"dev_a": fold_a, "dev_b": fold_b, "train": training},
        "branches": branches, "comparisons": plans, "infeasible": infeasible,
        "native_audit": {"initial_count": len(parent_ids), "native_after": len(native_run.lineage.ids),
                         "native_selected": parent_ids[selected].tolist(), "pruned_ids": pruned_ids,
                         "child_prunes": child_prunes},
        "groups": groups,
        "masks": {key: {name: sorted(rows) for name, rows in value.items()} for key, value in masks.items()},
    }


@torch.no_grad()
def freeze_masks(run, plan, directory):
    region_by_row = defaultdict(list)
    for region, entries in plan["masks"].items():
        for kind, rows in entries.items():
            for row in rows:
                region_by_row[row].append((region, 5 if kind == "recipients" else 3))
    wanted = np.array(sorted(region_by_row), dtype=np.int64)
    output, coverage = {}, []
    for index in sum(plan["views"].values(), []):
        colors, _, info = run.render(index)
        h, w = colors.shape[1:3]
        valid_mask = run.views[index][3]
        valid = valid_mask[0].cpu().numpy() if valid_mask is not None else np.ones((h, w), dtype=bool)
        masks = {key: np.zeros((h, w), dtype=bool) for key in plan["masks"]}
        projected = info["gaussian_ids"].cpu().numpy()
        hits = np.flatnonzero(np.isin(projected, wanted))
        means = info["means2d"].cpu().numpy()
        radii = info["radii"].cpu().numpy()
        conics = info["conics"].cpu().numpy()
        for hit in hits:
            x, y = means[hit]
            rx, ry = np.broadcast_to(radii[hit], (2,))
            rx, ry = float(rx), float(ry)
            a, b, c = conics[hit]
            destinations = region_by_row[int(projected[hit])]
            for sigma in set(s for _, s in destinations):
                factor = sigma / 3
                x0, x1 = max(0, math.floor(x - rx * factor)), min(w, math.ceil(x + rx * factor))
                y0, y1 = max(0, math.floor(y - ry * factor)), min(h, math.ceil(y + ry * factor))
                if x1 <= x0 or y1 <= y0:
                    continue
                dy, dx = np.ogrid[y0:y1, x0:x1]
                dx, dy = dx + .5 - x, dy + .5 - y
                footprint = a * dx**2 + 2 * b * dx * dy + c * dy**2 <= sigma**2
                for region, size in destinations:
                    if size == sigma:
                        masks[region][y0:y1, x0:x1] |= footprint
        for affected in masks.values():
            affected &= valid
        all_edits = np.logical_or.reduce(list(masks.values()))
        pool = np.random.default_rng(4211 + index).permutation(np.flatnonzero(valid & ~all_edits))
        for key, affected in list(masks.items()):
            if not key.startswith("donor_"):
                unrelated = np.zeros_like(affected)
                unrelated.flat[pool[:int(affected.sum())]] = True
                masks[f"unrelated_{key}"] = unrelated
        for region, mask in masks.items():
            coverage.append({"camera": index, "region": region, "pixels": int(mask.sum())})
            output[f"{index}_{region}"] = np.packbits(mask)
    np.savez_compressed(directory / "masks.npz", **output)
    return coverage


def register(root, events=EVENTS, *, plan_builder=make_plan, extra_sources=()):
    manifest = {"protocol_sha256": stage2.sha(root / "protocol.json"), "events": {},
                "source": {str(path.relative_to(stage2.REPO)): stage2.sha(path) for path in (
                    Path(__file__), Path(__file__).with_name("stage3_inputs.py"),
                    Path(__file__).with_name("run_stage3_local.py"),
                    Path(__file__).with_name("run_stage2_a6000.py"),
                    stage2.REPO / "gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchBwd.cu", *extra_sources)}}
    for label, _, _, _ in events:
        directory, receipt, context, protocol, location = experiment_inputs(root, label)
        if receipt["status"] != "ready":
            manifest["events"][label] = {"status": receipt["status"], "input_sha256": stage2.sha(directory / "input.json")}
            del context
            torch.cuda.empty_cache()
            continue
        temp = directory / "registration"
        if temp.exists():
            temp.rename(directory / f"registration_attempt_{time.time_ns()}")
        temp.mkdir()
        fork = location / "fork_pre_refine.pt"
        run = new_run(temp / "fork", context, protocol)
        verified_restore(run, fork)
        native = new_run(temp / "native", context, protocol)
        verified_restore(native, fork)
        native.replay_fork()
        plan = plan_builder(run, native, receipt, context, location)
        free_run(native)
        del native
        if not plan["comparisons"]:
            raise ValueError(f"{label} has no feasible study comparison")
        plan["coverage"] = freeze_masks(run, plan, temp)
        stage2.write_json(temp / "plan.json", plan)
        manifest["events"][label] = {
            "status": "registered", "input_sha256": stage2.sha(directory / "input.json"),
            "plan_sha256": stage2.sha(temp / "plan.json"), "masks_sha256": stage2.sha(temp / "masks.npz"),
        }
        free_run(run)
        del run, context
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Registered {label}: {len(plan['comparisons'])} comparisons, {len(plan['branches'])} branches",
              flush=True)
    stage2.write_json(root / "registration.json", manifest)


def load_masks(event, context, plan):
    masks = defaultdict(dict)
    with np.load(event / "registration/masks.npz") as saved:
        for row in plan["coverage"]:
            index, region, count = row["camera"], row["region"], row["pixels"]
            if count:
                h, w = context["views"][index][0].shape[1:3]
                mask = np.unpackbits(saved[f"{index}_{region}"], count=h * w).reshape(h, w).astype(bool)
                if mask.sum() != count:
                    raise ValueError("Mask coverage did not match its registration")
                masks[index][region] = torch.from_numpy(mask).cuda()
    return masks



@torch.no_grad()
def apply_edit(run, spec):
    operation = spec["operation"]
    initial = len(run.lineage.ids)
    for key in ("common_prune", "donors", "recipients"):
        if spec[key] and run.lineage.ids[spec[key]].tolist() != spec[f"{key}_ids"]:
            raise ValueError(f"Persistent IDs changed for {key}")
    if set(spec["recipients"]) & set(spec["donors"] + spec["common_prune"]):
        raise ValueError("Recipients overlap removed rows")
    removed = spec["common_prune"] + (spec["donors"] if operation in ("prune", "replace") else [])
    if removed:
        if len(removed) != len(set(removed)):
            raise ValueError("Repeated prune row")
        mask = torch.zeros(initial, dtype=torch.bool, device="cuda")
        mask[removed] = True
        remove(run.splats, run.optimizers, run.state, mask, scene=run.lineage)
    if operation in ("split", "replace"):
        targets = torch.tensor(spec["recipients_ids"], device="cuda")
        mask = torch.isin(run.lineage.ids, targets)
        if int(mask.sum()) != len(targets):
            raise ValueError("The split targets did not survive common pruning")
        split(run.splats, run.optimizers, run.state, mask, scene=run.lineage,
              mode=run.strategy.split_mode, split_distance=run.strategy.split_distance,
              opacity_reduction=run.strategy.opacity_reduction, revised_opacity=run.strategy.revised_opacity)
        if sorted(run.lineage.parents[-2 * len(targets):].tolist()) != sorted(spec["recipients_ids"] * 2):
            raise ValueError("LAS lineage did not match the registered parents")
    elif operation == "relocate":
        donors = torch.tensor(spec["donors"], device="cuda")
        recipients = torch.tensor(spec["recipients"], device="cuda")
        if removed or len(donors) != len(recipients):
            raise ValueError("Relocation requires unique one-to-one donors and recipients")
        binoms = torch.tensor([[1., 0.], [1., 1.]], device="cuda")
        opacity, scales = compute_relocation(run.splats["opacities"][recipients].flatten().sigmoid(),
                                             run.splats["scales"][recipients].exp(),
                                             torch.full_like(recipients, 2), binoms,
                                             min_opacity=run.strategy.prune_opa)
        run.splats["opacities"][recipients] = opacity.logit().reshape_as(run.splats["opacities"][recipients])
        run.splats["scales"][recipients] = scales.log()
        changed = torch.cat((donors, recipients))
        old_ids = run.lineage.ids[donors].clone()
        recipient_ids = run.lineage.ids[recipients]
        new_ids = run.lineage.children(recipient_ids)
        run.lineage.ids[donors], run.lineage.parents[donors] = new_ids, recipient_ids
        for name, parameter in run.splats.items():
            parameter[donors] = parameter[recipients]
            for key, value in run.optimizers[name].state[parameter].items():
                if key != "step":
                    value[changed] = 0
        for value in run.state.values():
            if isinstance(value, torch.Tensor):
                value[changed] = 0
        run.lineage.record("relocate", removed=old_ids, child=new_ids, parent=recipient_ids)
    elif operation not in ("keep", "prune"):
        raise ValueError(f"Unexpected operation {operation}")
    count = len(run.lineage.ids)
    expected = initial - len(removed)
    if operation in ("split", "replace"):
        expected += len(spec["recipients"])
    if count != expected or count > run.proto.cap or len(torch.unique(run.lineage.ids)) != count:
        raise ValueError(f"Invalid realized count for {operation}: {count}, expected {expected}")
    run.strategy.check_sanity(run.splats, run.optimizers)
    return count, max(initial, count)


def measure_branch(run, checkpoint, spec, cameras, masks, hashes):
    verified_restore(run, checkpoint)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    start = run.step
    fixed_count, peak_count = apply_edit(run, spec)
    fixed_ids = run.lineage.ids.clone()
    fixed_parents = run.lineage.parents.clone()
    regions = set(spec["regions"])
    selected_masks = {index: {key: mask for key, mask in masks[index].items() if key in regions}
                      for index in cameras}
    trace, metrics, losses = [], [], []
    for horizon in range(HORIZONS[-1] + 1):
        if horizon:
            losses.append(run.update(frozen=True))
        trace.append(run.telemetry())
        if horizon in HORIZONS:
            values, _ = stage2.evaluate(run, cameras, regions=selected_masks)
            metrics.extend(dict(row, horizon=horizon) for row in values)
    for row, loss in zip(trace[1:], torch.stack(losses).cpu().tolist()):
        row["loss"] = loss
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if (not torch.equal(run.lineage.ids, fixed_ids) or not torch.equal(run.lineage.parents, fixed_parents)
            or any(row["count"] != fixed_count for row in trace)
            or [row["camera"] for row in trace[1:]] != run.order[start + 1:start + HORIZONS[-1] + 1]
            or any(not math.isfinite(row["loss"]) for row in trace[1:])
            or any(row["mse"] is None for row in metrics)
            or not all(torch.isfinite(tensor).all().item() for tensor in run.compare_tensors().values())):
        raise ValueError(f"Nonfinite or invalid branch {run.path.name}")
    stage2.write_json(run.path / "trace.json", trace)
    stage2.write_json(run.path / "distortion.json", metrics)
    stage2.write_json(run.path / "branch.json", {
        "state": "valid", "branch": run.path.name, "fork_step": start, "operation": spec["operation"],
        "count": fixed_count, "peak_count_including_pre_edit": peak_count,
        "parameter_bytes": trace[-1]["parameter_bytes"], "adam_bytes": trace[-1]["adam_bytes"],
        "sh_degrees": [trace[h]["sh_degree"] for h in HORIZONS], "seconds": elapsed,
        **stage2.gpu_peaks(),
        "camera_trace": [row["camera"] for row in trace[1:]], "input_hashes": hashes,
        "final_lineage_sha256": stage2.tensor_sha({"ids": fixed_ids, "parents": fixed_parents}),
        "trace_sha256": stage2.sha(run.path / "trace.json"),
        "distortion_sha256": stage2.sha(run.path / "distortion.json"),
    })


def native_cost(run, checkpoint, masks, cameras, requested):
    verified_restore(run, checkpoint)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = run.step
    started = time.perf_counter()
    scoring_seconds = 0.
    run.replay_fork()
    trace = [run.telemetry()]
    outcomes = {}
    for family, target in sorted(requested.items(), key=lambda pair: pair[1]):
        budget = min(target, NATIVE_TIME_LIMIT)
        while (run.step + 1 < run.proto.updates and
               time.perf_counter() - started - scoring_seconds < budget):
            loss = run.update()
            trace.append(dict(run.telemetry(), loss=loss.item()))
        elapsed = time.perf_counter() - started - scoring_seconds
        peaks = stage2.gpu_peaks()
        score_started = time.perf_counter()
        metrics, _ = stage2.evaluate(run, cameras, regions=masks)
        stage2.write_json(run.path / f"distortion_{family}.json", metrics)
        scoring_seconds += time.perf_counter() - score_started
        if any(row["mse"] is None for row in metrics):
            raise ValueError("Nonfinite native wall-time diagnostic")
        outcomes[family] = {
            "search_seconds": target, "budget_seconds": budget, "training_seconds": elapsed,
            "updates": run.step - start, "ending_step": run.step, "elapsed_ratio": elapsed / target,
            "peak_count": max(row["count"] for row in trace), "count": trace[-1]["count"], **peaks,
        }
    if any(not math.isfinite(row["loss"]) for row in trace[1:]):
        raise ValueError("Nonfinite native wall-time loss")
    stage2.write_json(run.path / "trace.json", trace)
    stage2.write_json(run.path / "cost.json", outcomes)

def read_branch(directory, hashes):
    row = read_json(directory / "branch.json")
    if (row["state"] != "valid" or row["input_hashes"] != hashes
            or row["trace_sha256"] != stage2.sha(directory / "trace.json")
            or row["distortion_sha256"] != stage2.sha(directory / "distortion.json")):
        raise ValueError(f"Branch result does not match registration: {directory}")
    return row


def run_study(root, events=EVENTS):
    started = time.perf_counter()
    manifest = read_json(root / "registration.json")
    for name, checksum in manifest["source"].items():
        if stage2.sha(stage2.REPO / name) != checksum:
            raise ValueError(f"Registered study source changed: {name}")
    if stage2.sha(root / "protocol.json") != manifest["protocol_sha256"]:
        raise ValueError("Protocol changed after registration")
    for label, _, _, _ in events:
        if manifest["events"][label]["status"] != "registered":
            continue
        event, receipt, context, protocol, location = experiment_inputs(root, label)
        registration = manifest["events"][label]
        for file, key in (("registration/plan.json", "plan_sha256"),
                          ("registration/masks.npz", "masks_sha256"), ("input.json", "input_sha256")):
            if stage2.sha(event / file) != registration[key]:
                raise ValueError(f"{label}: registered artifact changed: {file}")
        hashes = dict(fork=receipt["files"]["fork_pre_refine.pt"], order=receipt["order_sha256"],
                      cameras=receipt["camera_sha256"], **{k: v for k, v in registration.items() if k.endswith("sha256")})
        fork = location / "fork_pre_refine.pt"
        plan = read_json(event / "registration/plan.json")
        masks = load_masks(event, context, plan)
        cameras = sum(plan["views"].values(), [])
        branches = event / "branches"
        branches.mkdir(exist_ok=True)
        costs = {}
        order = sorted(plan["branches"], key=lambda name: (not name.startswith("keep"), name))
        for name in order:
            if time.perf_counter() - started > MAX_REGISTERED_RUNTIME:
                raise RuntimeError("Registered run-time budget exhausted")
            path = branches / name
            if not (path / "branch.json").is_file():
                if path.exists():
                    path.rename(event / f"{name}_attempt_{time.time_ns()}")
                run = new_run(path, context, protocol)
                measure_branch(run, fork, plan["branches"][name], cameras, masks, hashes)
                free_run(run)
                del run
            record = read_branch(path, hashes)
            costs[name] = record["seconds"]
            print(f"{label} {name}: {record['count']} splats, {record['seconds']:.2f} s", flush=True)
        native = event / "native_walltime"
        if not (native / "cost.json").exists():
            if native.exists():
                native.rename(event / f"native_walltime_attempt_{time.time_ns()}")
            run = new_run(native, context, protocol)
            family_branches = defaultdict(set)
            for comparison in plan["comparisons"].values():
                names = family_branches[comparison["type"]]
                names.update(comparison["candidates"])
                keep_prefix = comparison["keep"].rsplit("_", 1)[0]
                names.update(f"{keep_prefix}_{i}" for i in range(1, 4))
            budgets = {family: sum(costs[name] for name in sorted(names))
                       for family, names in family_branches.items()}
            native_cost(run, fork, masks, cameras, budgets)
            print(f"{label} native wall-time: step {run.step}", flush=True)
            free_run(run)
            del run
        del masks, context
        gc.collect()
        torch.cuda.empty_cache()

