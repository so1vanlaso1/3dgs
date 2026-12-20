"""Run the seed-42 Newscan comparison using the registered three-method recipes."""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
from time import time_ns
from unittest.mock import patch

from core import CACHE, FAST, GRAPH, METRICS, ROOT, digest, key, load, need, sha, table, write

METHODS = {"Graphdeco": 30000, "FastGS": 30000, "DRGS": 21000}
SEED = 42
INITIAL = 150_000


def prepare(scan, output, limit=None):
    import numpy as np
    import pycolmap
    from PIL import Image
    from plyfile import PlyData, PlyElement
    from scipy.spatial.transform import Rotation

    from iphone_rescan_alignment import NativeFrames, rgb_depth
    from prepare_newscan import ARCHIVE_SHA256, CAPTURE
    from stray_painter import camera_arrays

    audit = scan / "dataset_audit"
    geometry = scan / "geometry"
    need(load(audit / "archive_sha256.json")["Hash"].lower() == ARCHIVE_SHA256, "wrong archive")
    hashes = {x["file"]: x["Hash"].lower() for x in load(geometry / "sha256.json")}
    for name in ("camera_split.npz", "registered_cloud.ply"):
        need(sha(geometry / name) == hashes[name], f"geometry changed: {name}")
    frozen = load(scan / "splits/frame_split.json")
    fit, heldout = frozen["fit"], frozen["heldout"]
    need(len(fit) == 1815 and len(heldout) == 76 and not set(fit) & set(heldout), "wrong split")
    with np.load(geometry / "camera_split.npz") as cameras:
        calibrated = dict(cameras)
    for role in ("fit", "heldout", "withheld"):
        need(np.array_equal(calibrated[role], frozen[role]), f"camera split changed: {role}")
    size = tuple(load(audit / "preflight.json")["native_rgb_size"])
    need(size == (1920, 1440), "wrong native image size")
    frames = NativeFrames(audit, size)
    need(frames.ids == sorted(fit + heldout), "wrong RGB cache")
    if limit is not None:
        fit, heldout = fit[:limit], heldout[:min(limit, len(heldout))]
    split = {"train": [f"{i:06}.png" for i in fit], "test": [f"{i:06}.png" for i in heldout]}
    rgb = output / "images"
    sparse = output / "sparse/0"
    rgb.mkdir(parents=True)
    sparse.mkdir(parents=True)
    views, ks, _ = (x.cpu().numpy() for x in camera_arrays(calibrated, size))
    target_hashes = {}
    with (sparse / "cameras.txt").open("w") as cameras, (sparse / "images.txt").open("w") as images:
        for camera_id, frame in enumerate(sorted(fit + heldout), 1):
            fx, fy, cx, cy = ks[frame, (0, 1, 0, 1), (0, 1, 2, 2)]
            cameras.write(f"{camera_id} PINHOLE {size[0]} {size[1]} {fx} {fy} {cx} {cy}\n")
            view = views[frame]
            q = Rotation.from_matrix(view[:3, :3]).as_quat(scalar_first=True)
            pose = " ".join(map(str, [*q, *view[:3, 3]]))
            name = f"{frame:06}.png"
            images.write(f"{camera_id} {pose} {camera_id} {name}\n\n")
            pixels = frames[frame]
            target_hashes[name] = digest(pixels.tobytes())
            Image.fromarray(pixels).save(rgb / name, compress_level=1)
            if camera_id % 200 == 0:
                print(f"Exported {camera_id} / {len(fit) + len(heldout)} native frames", flush=True)
    vertices = PlyData.read(geometry / "registered_cloud.ply")["vertex"].data
    sampled = vertices[np.random.default_rng(SEED).choice(len(vertices), INITIAL, replace=False)]
    xyz = np.column_stack([sampled[k] for k in ("x", "y", "z")]).astype(np.float32)
    colors = np.column_stack([sampled[k] for k in ("red", "green", "blue")]).astype(np.uint8)
    with (sparse / "points3D.txt").open("w") as stream:
        for i, (point, color) in enumerate(zip(xyz, colors, strict=True), 1):
            stream.write(f"{i} {' '.join(map(str, point))} {' '.join(map(str, color))} 0\n")
    reconstruction = pycolmap.Reconstruction(str(sparse))
    need(reconstruction.num_reg_images() == len(fit) + len(heldout)
         and reconstruction.num_points3D() == INITIAL, "invalid COLMAP export")
    reconstruction.write_binary(str(sparse))
    # Both baseline loaders use this file directly, including the point colors.
    records = np.zeros(INITIAL, dtype=[(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")]
                       + [(k, "u1") for k in ("red", "green", "blue")])
    for column, name in enumerate(("x", "y", "z")):
        records[name] = xyz[:, column]
    for column, name in enumerate(("red", "green", "blue")):
        records[name] = colors[:, column]
    PlyData([PlyElement.describe(records, "vertex")]).write(sparse / "points3D.ply")
    lows = []
    for frame in fit:
        depth, confidence = rgb_depth(scan / "raw" / CAPTURE, frame)
        valid = depth[(confidence == 2) & (depth >= 50) & (depth <= 5000)]
        if valid.size >= 64:
            lows.append(np.percentile(valid, 1))
    need(len(lows) >= len(fit) / 2, "insufficient fitting depth")
    band = float(np.median(lows)) * 0.0005
    need(band > 0.02, "near band must exceed two centimeters")
    write(output / "protocol.json", dict(
        seed=SEED, archive_sha256=ARCHIVE_SHA256, resolution=size, split=split,
        cameras="recorded ARKit via audited geometry", initialization="fit-only registered LiDAR cloud",
        initial_points=INITIAL, initialization_sha256=sha(sparse / "points3D.ply"),
        initial_xyz_sha256=digest(xyz.tobytes()), band_m=band,
        method_updates=METHODS, fastgs_preset="base Room", rgb_sha256=target_hashes,
        upstream_revisions={"Graphdeco": GRAPH, "FastGS": FAST},
        drgs_recipe_sha256=sha(Path(__file__).with_name("frozen.json")),
        sparse_sha256={p.name: sha(p) for p in sparse.glob("*.bin")}, smoke=limit is not None,
    ))


def adapt_external(scene, sparse, split):
    """Use the frozen split and calibrated principal points with upstream renderers."""
    import numpy as np
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    from scene.dataset_readers import getNerfppNorm
    from utils.camera_utils import loadCam

    calibration = read_intrinsics_binary(str(sparse / "cameras.bin"))
    extrinsics = read_extrinsics_binary(str(sparse / "images.bin"))
    intrinsics = {Path(x.name).stem: calibration[x.camera_id].params for x in extrinsics.values()}
    callback = scene.sceneLoadTypeCallbacks["Colmap"]

    def frozen_split(*args, **kwargs):
        info = callback(*args, **kwargs)
        combined = {Path(c.image_name).stem: c for c in info.train_cameras + info.test_cameras}
        need(len(combined) == sum(map(len, split.values())), "COLMAP loader dropped cameras")
        train, test = ([combined[Path(n).stem] for n in split[role]] for role in ("train", "test"))
        if hasattr(train[0], "is_test"):
            train = [camera._replace(is_test=False) for camera in train]
            test = [camera._replace(is_test=True) for camera in test]
        return info._replace(train_cameras=train, test_cameras=test, nerf_normalization=getNerfppNorm(train))

    def native_cameras(cam_infos, resolution_scale, args, *extra):
        cameras = []
        for i, info in enumerate(cam_infos):
            c = loadCam(args, i, info, resolution_scale, *extra)
            _, _, cx, cy = intrinsics[Path(c.image_name).stem]
            c.projection_matrix[2, 0] = 2 * cx / c.image_width - 1
            c.projection_matrix[2, 1] = 2 * cy / c.image_height - 1
            c.full_proj_transform = c.world_view_transform @ c.projection_matrix
            if getattr(c, "alpha_mask", None) is not None:
                need(np.all(c.alpha_mask.cpu().numpy() == 1), "unexpected alpha mask")
                c.alpha_mask = None
            if hasattr(info, "image"):
                info.image.close()
            cameras.append(c)
        return cameras

    scene.sceneLoadTypeCallbacks["Colmap"] = frozen_split
    scene.cameraList_from_camInfos = native_cameras


def run_drgs(data, protocol, output, device):
    import numpy as np
    import torch
    import internal
    import simple_trainer
    from gsplat import export_splats
    from quality_4ac_official import order_hash, sequence
    from quality_4v_engine import planes
    from scoring import render_project

    a = internal.a
    parser = simple_trainer.Parser
    split = protocol["split"]
    fitting = set(split["train"])

    class ScanParser(parser):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            centers = self.camtoworlds[[name in fitting for name in self.image_names], :3, 3]
            self.scene_scale = np.linalg.norm(centers - centers.mean(0), axis=1).max()

    cfg = load(ROOT / "scripts/a07_quality_config.json")
    strategy, runner = a.stage.worker_types()
    st = strategy(**dict(cfg.pop("strategy"), fused_recycling=True))
    cfg.update(strategy=st, normalize_world_space=False, load_exposure=False, data_dir=str(data),
               result_dir=str(output), record_experiment=False,
               image_cache_workers=int(os.environ["OMP_NUM_THREADS"]))
    with patch.object(simple_trainer, "Parser", ScanParser):
        r = runner(simple_trainer.Config(**cfg), "a0", {"data": str(data)}, None)
    try:
        index = {name: i for i, name in enumerate(r.parser.image_names)}
        r.trainset.indices = np.array([index[name] for name in split["train"]])
        r.valset.indices = np.array([index[name] for name in split["test"]])
        need(r.trainset.images is None and r.valset.images is None, "preloaded on default split")
        initial = r.splats["means"].detach().cpu().numpy()
        need(digest(initial.tobytes()) == protocol["initial_xyz_sha256"], "DRGS initialization changed")
        a.configure(len(r.trainset))
        r.order = sequence(len(r.trainset))
        r.camera_sha = order_hash(r.order)
        r.arm = "fast"
        n = len(r.trainset)
        r.probe_cameras = (n // 3, 2 * n // 3)
        r.phases = a.s.schedule(r.arm, r.order)[:a.g.FORK]
        r.base_lr = {k: opt.param_groups[0]["lr"] for k, opt in r.optimizers.items()}
        r.scheduler = torch.optim.lr_scheduler.ExponentialLR(r.optimizers["means"], 0.01 ** (1 / a.stage.END))
        write(output / "camera_order.json", r.order)
        write(output / "development_split.json", split)
        identity = dict(scene="newscan", seed=SEED, initial=a.s.fingerprint(r.splats),
                        order=r.camera_sha, device=device, band=protocol["band_m"], fit_s=0)
        preload = r.trainset.preload_images

        def preload_once(num_workers):
            if r.trainset.images is None:
                preload(num_workers)

        r.trainset.preload_images = preload_once
        job = dict(scene="newscan", seed=SEED, method="DRGS", protocol="newscan", source=None, new_updates=21000)
        detail = internal.train(job, output, r, identity)
        state = detail["states"][-1]
        model = torch.load(output / state["file"], map_location="cpu", weights_only=True)
        near = planes(identity["band"])[detail["policy"]["decision"]["source"]]
        internal.apply_model(r, output / state["file"], 21000)
        model["near_plane"] = near
        torch.save(model, output / "final.pt")
        export_splats(**model["splats"], save_to=str(output / "scene.ply"))
        views, elapsed, speed, _ = render_project(r, output / "renders", 21000, near)
        return dict(detail, views=views, render_s=elapsed, fps=speed, deployment_near_m=near)
    finally:
        r.writer.close()


def score(output, protocol, detail):
    import numpy as np
    import torch
    from PIL import Image
    from scoring import scorers, tensors

    names = protocol["split"]["test"]
    need([x["name"] for x in detail["views"]] == names, "evaluation view mismatch")
    metrics = scorers()
    results = []
    with torch.no_grad():
        for i, name in enumerate(names):
            path = output / "renders" / f"{i:04}.png"
            with Image.open(path) as image:
                pair = np.asarray(image.convert("RGB"))
            w, h = protocol["resolution"]
            need(pair.shape == (h, 2 * w, 3), "evaluation resolution mismatch")
            reference = digest(pair[:, :w].tobytes())
            need(reference == protocol["rgb_sha256"][name], f"RGB target mismatch: {name}")
            target, pred = tensors(pair)
            values = {metric: fn(pred, target).item() for metric, fn in zip(METRICS, metrics, strict=True)}
            need(all(map(math.isfinite, values.values())), f"nonfinite scores: {name}")
            results.append(dict(frame=name, target_sha256=reference, pair_sha256=sha(path), **values))
    table(output / "per_view.csv", results)
    return {m: mean(x[m] for x in results) for m in METRICS}


def worker(method, data, output):
    import resource
    import torch
    import external

    prop = torch.cuda.get_device_properties(0)
    need("A6000" in prop.name, f"expected RTX A6000, got {prop.name}")
    protocol = load(data / "protocol.json")
    need(not protocol["smoke"], "preparation smoke is ineligible for training")
    for f, h in protocol["sparse_sha256"].items():
        need(sha(data / "sparse/0" / f) == h, f"shared input changed: {f}")
    need(sha(data / "sparse/0/points3D.ply") == protocol["initialization_sha256"], "shared seed changed")
    device = str(prop.uuid)
    job = dict(method=method, scene="newscan", device=device)
    if method == "DRGS":
        detail = run_drgs(data, protocol, output, device)
        ply = output / "scene.ply"
    else:
        if method == "FastGS":
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            if soft < 4096:
                resource.setrlimit(resource.RLIMIT_NOFILE, (4096 if hard < 0 else min(4096, hard), hard))
            need(resource.getrlimit(resource.RLIMIT_NOFILE)[0] >= 2048, "FastGS needs at least 2048 open files")
        detail = external.run(job, output, dict(path=data, split=protocol["split"], preset="room",
                                               initial_xyz_sha256=protocol["initial_xyz_sha256"], adapt=adapt_external))
        ply = output / "model/point_cloud/iteration_30000/point_cloud.ply"
    write(output / "fit.json", detail)
    write(output / "fit_seal.json", dict(
        gpu=device, protocol=key(protocol), artifact_hashes={str(p.relative_to(output)): sha(p)
            for p in (ply, output / "final.pt", output / "fit.json")},
    ))


def score_worker(method, data, output):
    protocol = load(data / "protocol.json")
    fit = load(output / "fit_seal.json")
    detail = load(output / "fit.json")
    check_receipt(output, protocol, fit)
    scores = score(output, protocol, detail)
    write(output / "complete.json", dict(
        method=method, seed=SEED, updates=METHODS[method], **scores,
        gaussians=detail["states"][-1]["count"], train_seconds=detail["training_s"],
        peak_vram_gib=detail["peak_bytes"] / 2**30, render_fps=detail["fps"], gpu=fit["gpu"],
        protocol=fit["protocol"], artifact_hashes={**fit["artifact_hashes"],
                                                    "per_view.csv": sha(output / "per_view.csv")},
    ))


def setup():
    import environment

    environment.packages(require_registered=False)
    for name, revision in (("Graphdeco", GRAPH), ("FastGS", FAST)):
        ready = CACHE / (name + "-libs") / "ready.json"
        check = [sys.executable, str(Path(__file__).with_name("worker.py")), "external_check", name]
        if ready.is_file() and (CACHE / name / ".git").exists() and load(ready)["commit"] == revision:
            tree = subprocess.check_output(["git", "-C", str(CACHE / name), "rev-parse", "HEAD"], text=True).strip()
            if tree == revision and subprocess.run(check).returncode == 0:
                continue
        environment.build(name)


def check_receipt(folder, protocol, receipt):
    need(receipt["protocol"] == key(protocol), f"changed protocol: {folder}")
    for name, expected in receipt["artifact_hashes"].items():
        need(sha(folder / name) == expected, f"changed artifact: {folder / name}")


def run(output, archive, scan, gpus):
    from concurrent.futures import ThreadPoolExecutor
    from prepare_newscan import ARCHIVE_SHA256, prepare as prepare_archive

    need(sha(archive) == ARCHIVE_SHA256, "newscan.zip hash mismatch")
    setup()
    for gpu in gpus:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        with (output / f"gpu-{gpu}-preflight.log").open("w") as log:
            check = ("import torch, worker; prop = torch.cuda.get_device_properties(0); "
                     "print(prop.name, prop.uuid); assert 'A6000' in prop.name; worker.smoke()")
            subprocess.run([sys.executable, "-u", "-c", check], cwd=Path(__file__).parent, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    data = output / "input"
    if not (data / "protocol.json").is_file():
        if not (scan / "geometry/sha256.json").is_file():
            need(not scan.exists(), f"incomplete prepared scan at {scan}; pass a new --scan path")
            staging_scan = scan.with_name(f"{scan.name}-preparing-{time_ns()}")
            prepare_archive(archive, staging_scan)
            geometry = staging_scan / "geometry"
            write(geometry / "sha256.json", [
                {"file": name, "Hash": sha(geometry / name)}
                for name in ("camera_split.npz", "registered_cloud.ply")
            ])
            staging_scan.rename(scan)
        staging = output / f"input-preparing-{time_ns()}"
        prepare(scan, staging)
        staging.rename(data)
    protocol = load(data / "protocol.json")
    need(protocol["archive_sha256"] == ARCHIVE_SHA256 and not protocol["smoke"], "wrong prepared dataset")
    need(protocol["upstream_revisions"] == {"Graphdeco": GRAPH, "FastGS": FAST}
         and protocol["drgs_recipe_sha256"] == sha(Path(__file__).with_name("frozen.json")),
         "prepared protocol has a different method recipe")
    threads = max(1, len(os.sched_getaffinity(0)) // len(gpus))

    def worker_queue(gpu, methods):
        results = []
        for method in methods:
            root = output / method
            root.mkdir(exist_ok=True)
            finished = sorted(root.glob("*/complete.json"))
            if finished:
                path = finished[-1]
                receipt = load(path)
                check_receipt(path.parent, protocol, receipt)
            else:
                trained = sorted(root.glob("*/fit_seal.json"))
                attempt = trained[-1].parent if trained else root / str(time_ns())
                attempt.mkdir(exist_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS=str(threads),
                           OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
                stages = ["score"] if trained else ["worker", "score"]
                for stage in stages:
                    path = attempt / f"{stage}.log"
                    print(f"{method} {stage} on GPU {gpu}. See {path}", flush=True)
                    with path.open("a") as log:
                        result = subprocess.run([sys.executable, "-u", __file__, stage, method,
                                                 str(data), str(attempt)], env=env, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode:
                        print(f"{method} {stage} failed. See {path}", flush=True)
                        break
                path = attempt / "complete.json"
                if not path.is_file():
                    continue
                receipt = load(path)
            results.append(dict(path=path.relative_to(output).as_posix(), **receipt))
        return results

    queues = [list(METHODS)[i::len(gpus)] for i in range(len(gpus))]
    with ThreadPoolExecutor(max_workers=len(gpus)) as workers:
        summaries = [r for group in workers.map(worker_queue, gpus, queues) for r in group]
    summaries.sort(key=lambda row: list(METHODS).index(row["method"]))
    columns = ("method", "seed", "updates", *METRICS, "gaussians", "train_seconds", "peak_vram_gib", "render_fps", "gpu", "path")
    table(output / "comparison.csv", [{k: row[k] for k in columns} for row in summaries])
    write(output / "comparison.json", dict(complete=len(summaries) == len(METHODS), results=summaries,
                                           timing="method-local training time with no matched speedup claim"))
    need(len(summaries) == len(METHODS), f"partial results: {output / 'comparison.json'}")
    print(f"Completed all three methods. {output / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    launch = modes.add_parser("run")
    launch.add_argument("--archive", type=Path, default=ROOT / "newscan.zip")
    launch.add_argument("--scan", type=Path, default=ROOT / "results/iphone_rescan_v2")
    launch.add_argument("--out", type=Path, required=True)
    launch.add_argument("--gpus", nargs="+", default=["0"])
    prep = modes.add_parser("prepare")
    prep.add_argument("scan", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--limit", type=int)
    for stage in ("worker", "score"):
        fit = modes.add_parser(stage)
        fit.add_argument("method", choices=METHODS)
        fit.add_argument("data", type=Path)
        fit.add_argument("out", type=Path)
    opts = parser.parse_args()
    if opts.mode == "worker":
        worker(opts.method, opts.data, opts.out)
    elif opts.mode == "score":
        score_worker(opts.method, opts.data, opts.out)
    elif opts.mode == "prepare":
        prepare(opts.scan, opts.out, opts.limit)
    else:
        import fcntl

        ids = [str(int(gpu)) for gpu in opts.gpus if gpu.isascii() and gpu.isdecimal()]
        need(1 <= len(ids) == len(opts.gpus) <= 2 and len(set(ids)) == len(ids),
             "specify one or two distinct GPU indices")
        output = opts.out.resolve()
        output.mkdir(parents=True, exist_ok=True)
        with (output / "launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(output, opts.archive.resolve(), opts.scan.resolve(), ids)
