"""Frozen inputs and native fork capture for the local CF-001 experiments."""

from dataclasses import asdict, replace
import json
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import run_stage2_a6000 as stage2

BASELINE = stage2.REPO / "results/stage2_bonsai_local_ordered_20261129"
EVENTS = (
    ("bonsai42_first", "bonsai", 42, 600),
    ("bonsai42_later", "bonsai", 42, 900),
    ("bonsai43_first", "bonsai", 43, 600),
    ("garden42_first", "garden", 42, 600),
)
FORK_FILES = ("fork_pre_refine.pt", "fork_candidates.npz", "fork_event.json")
HORIZONS = (0, 10, 25, 50, 100)
SCALES = (1, 16, 64)
PRIMARY = 100
PRACTICAL_FRACTION = 0.01
PRACTICAL_ABSOLUTE = 1e-6
DISTORTION_FLOOR = 1e-6
USEFUL_FULL_IMAGE_FRACTION = 0.01
PROPOSALS = 6
MAX_GROUP_ANCHORS = 600
TRAIN_EVAL_VIEWS = 16
NATIVE_TIME_LIMIT = 180
MAX_REGISTERED_RUNTIME = 3600
REGISTRATION = {
    "scene_seeds_and_first_eligible_steps": EVENTS,
    "event_search_end": 2400, "minimum_slots": 64, "premeasurement_amendment": "Event-scale donors only",
    "scales": SCALES, "horizons": HORIZONS, "primary_horizon": PRIMARY,
    "keep_restores": 3, "proposals_per_scale": PROPOSALS, "max_group_anchors_per_scale": MAX_GROUP_ANCHORS,
    "groups": "Disjoint sets anchored in cyclic native/residual/seeded-random order. Nearest eligible neighbors "
              "by 3D Euclidean distance within 0.15 normalized units, sharing at least half the anchor's "
              "projected center views and at least one camera in each development fold.",
    "group_scores": "Mean native fork score, mean residual attribution per observed optimization view, "
                    "or uniform seeded group choice. No distortion measurements enter candidate registration.",
    "development_folds": "Sort structural-validation camera IDs and alternate between A and B.",
    "training_views": "First 16 unique optimization cameras after the fork, used only for diagnostics.",
    "masks": "Pre-edit projected 3-sigma ellipses clipped to the frame and to valid pixels. "
             "For LAS also include a projected 5-sigma parent envelope, clipped to expanded raster bounds "
             "to cover child offsets. Freeze union masks across the comparison pool, and sample equal-sized "
             "unrelated regions outside the union of all edits. Every mask is shared across actions and horizons.",
    "a": "Split proposals use native Long-Axis Split. Event scale includes actual native selection, "
         "residual and random at the same realized split count with the native pre-existing prune set held fixed; "
         "the event-scale KEEP also receives those shared prunes. Exclude first-step child-prune candidates from "
         "alternative event selections; record any native child prunes or resulting count mismatch as infeasible.",
    "b": "First native- and residual-ranked distinct proposals of sizes 16 and 64. For each fixed region compare "
         "KEEP, SPLIT at recipients, PRUNE at donors, and RELOCATE from donors to recipients.",
    "c": "Use the common pool of six recipient groups and paired donors per scale 16 and 64, plus three event-scale "
         "proposals. Compare KEEP with RELOCATE and PRUNE+SPLIT. Baseline heuristic prunes the lowest-opacity "
         "eligible local donors for native-ranked recipients and applies LAS; the oracle can also choose KEEP.",
    "donors": "Unique non-growth-eligible rows in the lowest opacity quartile of surviving rows, nearest "
              "to each recipient within 0.25 normalized units. Among the nearest 128 feasible rows choose "
              "the lowest opacity. For event-scale C only, unmatched recipients use the lowest-opacity unused "
              "scene-wide eligible donor. Register fallback distances and include both regions in the mask. "
              "Infeasible groups are recorded; unavailable policies are never imputed.",
    "relocation": "One donor to one recipient using the repository's two-copy opacity/scale correction; "
                  "coincident copies retain recipient SH and rotation. Reset donor and recipient Adam moments "
                  "and row strategy buffers, with new lineage ID for the moved donor.",
    "metric": "RGB MSE pooled over fixed valid pixels, clamped RGB, positive utility equals KEEP minus action.",
    "noise": "Maximum pairwise absolute pooled MSE difference from three independent KEEP restores on the "
             "same event, mask, horizon and view set. A event-scale uses independent common-prune KEEP restores.",
    "practical_threshold": f"max({PRACTICAL_ABSOLUTE}, {PRACTICAL_FRACTION} * KEEP MSE)",
    "relative_utility_distortion_floor": DISTORTION_FLOOR,
    "material_full_frame_harm": f"max({PRACTICAL_ABSOLUTE}, {USEFUL_FULL_IMAGE_FRACTION} * KEEP full-frame MSE)",
    "oracle": "Choose on each development fold and score on the other. Compare to restricted native or "
              "fixed-count heuristic on held-out folds at equal counts. B uses KEEP as conservative fixed-region "
              "control; count-changing choices must be interpreted with C.",
    "replication_gate": "A decision type advances only if the same scale clears the practical and noise margins "
                        "on both held-out folds, with material positive utility vs KEEP and without material "
                        "full-frame harm, on both Bonsai seed-42 events, Bonsai seed 43 and Garden seed 42. "
                        "Report disagreements and missing replication separately.",
    "equal_wall_time": "Time all measured branch trials per event including horizon scoring but excluding "
                       "artifact writes and registration. Run ordinary native training from the same fork for "
                       "that budget, capped by remaining baseline schedule and 180 seconds. State actual time.",
    "cluster": "Groups and folds from the same event are paired diagnostics, never independent scene replicates.",
    "max_run_seconds": MAX_REGISTERED_RUNTIME,
    "official_test": "Never decode, train on, or render-score official benchmark RGB.",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def registered_inputs(root, scene):
    stage2_settings = read_json(BASELINE / "baseline_manifest.json")
    spec = dict(stage2_settings["protocol"])
    spec["horizons"] = tuple(spec["horizons"])
    protocol = stage2.Protocol(**spec)
    source = stage2.REPO / f"data/{scene}_factor4"
    if scene == "bonsai":
        settings = {}
        parser, views, original, opt, dev = stage2.prepare_inputs(
            source, protocol, root, settings, audit_exposure=False
        )
        for key in ("files_sha256", "cameras_sha256", "split_sha256"):
            if settings["inputs"][key] != stage2_settings["inputs"][key]:
                raise ValueError(f"Bonsai input drift: {key}")
    else:
        parser, views, original, opt, dev = garden_inputs(root, source, protocol)
    return protocol, parser, views, original, opt, dev


def garden_inputs(root, source, protocol):
    """Apply the exact Bonsai resize and split rules to Garden's official factor-4 inputs."""
    description = read_json(source / "dataset_manifest.json")
    parser = stage2.Parser(str(source), factor=1, normalize=True, test_every=8)
    dataset = stage2.Dataset(parser)
    names = list(parser.image_names)
    if description["scene"] != "garden" or len(names) != 185 or names != sorted(set(names)):
        raise ValueError("Unexpected Garden dataset")
    sealed = list(range(0, len(names), 8))
    original = [i for i in range(len(names)) if i not in sealed]
    dev = original[4::8]
    opt = [i for i in original if i not in dev]
    dataset.indices = np.array(original)

    def decode(item):
        index, image = original[item], dataset._load_image(item)
        camera = parser.camera_ids[index]
        height, width = image.shape[:2]
        new_height = min(protocol.height, height)
        new_width = round(width * new_height / height)
        K = np.diag([new_width / width, new_height / height, 1.0]) @ parser.Ks_dict[camera]
        mask = parser.mask_dict[camera]
        if (new_height, new_width) != (height, width):
            image = stage2.cv2.resize(image, (new_width, new_height), interpolation=stage2.cv2.INTER_AREA)
            if mask is not None:
                mask = stage2.cv2.resize(mask.astype("uint8"), (new_width, new_height),
                                         interpolation=stage2.cv2.INTER_NEAREST).astype(bool)
        if image.dtype != np.uint8 or image.shape != (new_height, new_width, 3):
            raise ValueError(f"Unexpected Garden RGB {index}")
        return index, (np.ascontiguousarray(image), K.astype("float32"), mask)

    with ThreadPoolExecutor(max_workers=8) as pool:
        decoded = dict(pool.map(decode, range(len(original))))
        hashes = list(pool.map(stage2.sha, map(Path, parser.image_paths)))
    rows, views = [], {}
    for index, name in enumerate(names):
        camera = parser.camera_ids[index]
        row = {"index": index, "name": name, "colmap_camera_id": int(camera),
               "source_rgb_sha256": hashes[index], "normalized_camtoworld": parser.camtoworlds[index].tolist()}
        if index in decoded:
            image, K, mask = decoded[index]
            image = torch.from_numpy(image)
            c2w = torch.from_numpy(parser.camtoworlds[index].astype("float32")).cuda()
            row.update(height=image.shape[0], width=image.shape[1], K=K.tolist(),
                       prepared_rgb_sha256=stage2.tensor_sha({"image": image}),
                       mask_sha256=stage2.tensor_sha({"mask": torch.from_numpy(mask)}) if mask is not None else None)
            views[index] = (image.cuda()[None], torch.linalg.inv_ex(c2w[None]).inverse,
                            torch.from_numpy(K).cuda()[None],
                            torch.from_numpy(mask).cuda()[None] if mask is not None else None)
        rows.append(row)
    stage2.write_json(root / "cameras.json", rows)
    stage2.write_json(root / "splits.json", {
        "official_test": sealed, "original_training": original, "optimization": opt,
        "structural_validation": dev, "test_used_for_optimization_or_render_scoring": False,
        "scope": "Development views are excluded from this run's optimization. Historical exposure was not audited.",
    })
    return parser, views, original, opt, dev


def seeded_order(original, opt, steps, seed):
    sample = random.Random(seed + 104729)
    order = []
    opt = set(opt)
    while len(order) < steps:
        order.extend(i for i in sample.sample(original, k=len(original)) if i in opt)
    return order[:steps]


def new_run(path, context, protocol=None):
    return stage2.Run(path, protocol or context["protocol"], context["initial"], context["optimizer_specs"],
                      context["views"], context["order"], context["scale"], True, context["identity"])


def context_for(root, scene, seed):
    camera_dir = root / f"inputs_{scene}"
    camera_dir.mkdir(exist_ok=True)
    protocol, parser, views, original, opt, dev = registered_inputs(camera_dir, scene)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    scale = float(parser.scene_scale * 1.1)
    initial_gpu, optimizers = stage2.create_splats_with_optimizers(parser, scene_scale=scale, device="cuda")
    initial = {key: value.detach().cpu() for key, value in initial_gpu.items()}
    specs = {key: (opt.param_groups[0]["lr"], dict(opt.defaults)) for key, opt in optimizers.items()}
    order = seeded_order(original, opt, protocol.updates, seed)
    order_file = camera_dir / f"order_{seed}.json"
    stage2.write_json(order_file, order)
    identity = {"initial_sha256": stage2.tensor_sha(initial),
                "cameras_sha256": stage2.sha(camera_dir / "cameras.json"),
                "camera_orders_sha256": stage2.sha(order_file), "view_pool": "reserved", "strategy": "a05"}
    if (scene, seed) == ("bonsai", 42):
        baseline = read_json(BASELINE / "baseline_manifest.json")
        if (identity["initial_sha256"] != baseline["initializer"]["sha256"]
                or order != read_json(BASELINE / "camera_orders.json")["reserved"]):
            raise ValueError("Verified Bonsai initializer or camera order changed")
        identity["camera_orders_sha256"] = baseline["camera_orders_sha256"]
    return dict(protocol=protocol, views=views, order=order, dev=dev, scale=scale, initial=initial,
                optimizer_specs=specs, identity=identity, order_file=order_file)


def prepare_forks(root, events=EVENTS):
    for label, scene, seed, first in events:
        directory = root / label
        directory.mkdir(exist_ok=True)
        receipt = directory / "input.json"
        if receipt.exists():
            continue
        context = context_for(root, scene, seed)
        protocol = context["protocol"]
        if label == "bonsai42_first":
            location = BASELINE
            checksums = read_json(location / "artifact_sha256.json")
            for file in FORK_FILES:
                if stage2.sha(location / file) != checksums[file]["sha256"]:
                    raise ValueError(f"Stage 2 artifact hash mismatch: {file}")
        else:
            location = directory
            protocol = replace(protocol, event_first=first, event_last=2400)
            run = new_run(directory / "native_prefix", context)
            if label == "bonsai42_later":
                run.restore(BASELINE / FORK_FILES[0])
                run.replay_fork()
            run.proto = protocol
            run.capture_fork = True
            while run.fork is None and run.step < protocol.event_last:
                run.update()
            if run.fork is None:
                raise RuntimeError(f"No recorded fork for {label}")
            run.lineage.run = None
            del run
        event = read_json(location / "fork_event.json")
        stage2.write_json(receipt, {
            "label": label, "scene": scene, "seed": seed, "first_searched_step": first,
            "checkpoint_location": str(location), "protocol": asdict(protocol),
            "files": {file: stage2.sha(location / file) for file in FORK_FILES},
            "camera_sha256": context["identity"]["cameras_sha256"],
            "order_sha256": stage2.sha(context["order_file"]),
            "event": event, "status": "ready" if event["qualifies"] else "infeasible_no_binding_event",
        })
        print(f"Prepared {label}: step {event['step']} with {event['eligible']} eligible and {event['slots']} slots",
              flush=True)
        del context
        torch.cuda.empty_cache()

