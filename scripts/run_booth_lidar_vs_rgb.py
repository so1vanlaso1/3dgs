"""Compare LiDAR-surface and RGB-only initialization on the Newscan booth."""

import argparse
import csv
from hashlib import file_digest
from io import TextIOWrapper
import json
import math
import os
from pathlib import Path
from shutil import copyfile, copyfileobj, which
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

from iphone_rescan_audit import expression_sum, reserve_ranges, write_json
from prepare_newscan import ARCHIVE_SHA256, CAPTURE


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("lidar_surface", "rgb_only")
METRICS = ("psnr_db", "ssim")
NATIVE_SIZE = (1920, 1440)
SEED = 43
COLMAP_POSES = "Fit-only RGB COLMAP, held-out poses from RGB 2D-3D localization"
RECORDED_POSES = "Recorded Stray Scanner poses and intrinsics"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def name(frame):
    return f"{frame:06d}.jpg"


def frozen_split(archive, frame_range):
    with archive.open(f"{CAPTURE}/odometry.csv") as member:
        clocks = [(int(row["frame"]), float(row["timestamp"]))
                  for row in csv.DictReader(TextIOWrapper(member, encoding="utf-8-sig"), skipinitialspace=True)]
    ids, times = np.asarray(clocks).T
    ids = ids.astype(int)
    if not np.array_equal(ids, np.arange(13601)) or not np.all(np.diff(times) > 0):
        raise ValueError("Unexpected Newscan frame IDs or timestamps")
    phase = (times - times[0]) % 4
    withheld = ids[(phase >= 1.6) & (phase < 2.4)]
    fit = ids[(ids % 6 == 0) & ~np.isin(ids, withheld)]
    heldout = [int(block[np.argmin(abs(phase[block] - 2))]) for block in reserve_ranges(withheld)]
    start, stop = frame_range
    return ([int(i) for i in fit if start <= i < stop],
            [i for i in heldout if start <= i < stop])


def frame_filter(fit, heldout):
    ranges = np.split(fit, np.where(np.diff(fit) != 6)[0] + 1)
    fit_windows = expression_sum([f"between(n,{block[0]},{block[-1]})" for block in ranges])
    scores = expression_sum([f"eq(n,{i})" for i in heldout])
    return f"not(mod(n,6))*({fit_windows})+({scores})"


def extract_rgb(archive, out, fit, heldout, size):
    frames = sorted(fit + heldout)
    video = out / "rgb.mp4"
    with archive.open(f"{CAPTURE}/rgb.mp4") as source, video.open("wb") as target:
        copyfileobj(source, target)
    folder = out / "images"
    folder.mkdir()
    width, height = size
    filters = f"select='{frame_filter(fit, heldout)}',scale={width}:{height}:flags=area"
    (out / "decode_filter.txt").write_text(filters, encoding="ascii")
    subprocess.run([
        "ffmpeg", "-v", "error", "-threads", "4", "-ignore_editlist", "1", "-noautorotate",
        "-i", str(video), "-map", "0:v:0", "-nostdin", "-vf", filters, "-filter_threads", "2",
        "-fps_mode", "passthrough", "-frames:v", str(len(frames)), "-q:v", "2", "-start_number", "0",
        str(folder / "selected_%06d.jpg"),
    ], check=True)
    extracted = sorted(folder.glob("selected_*.jpg"))
    if len(extracted) != len(frames):
        raise ValueError(f"Decoded {len(extracted)} RGB images, expected {len(frames)}")
    for path, frame in zip(extracted, frames, strict=True):
        path.rename(folder / name(frame))
    return folder


def extract_features(db, images, frames, threads, device):
    options = pycolmap.FeatureExtractionOptions(num_threads=threads)
    options.sift.max_num_features = 4096
    reader = pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL")
    pycolmap.extract_features(db, images, [name(frame) for frame in frames],
                              pycolmap.CameraMode.SINGLE, reader, options, device)


def map_fit(out, images, fit, args):
    started = perf_counter()
    database = out / "fit.db"
    device = pycolmap.Device.cuda if args.colmap_cuda else pycolmap.Device.cpu
    extract_features(database, images, fit, args.threads, device)
    with pycolmap.Database.open(database) as db:
        if {image.name for image in db.read_all_images()} != {name(frame) for frame in fit}:
            raise ValueError("The fit-only COLMAP database does not match the frozen training images")
    matching = pycolmap.FeatureMatchingOptions(num_threads=args.threads)
    if args.exhaustive:
        pycolmap.match_exhaustive(database, matching, device=device)
    else:
        pairing = pycolmap.SequentialPairingOptions(overlap=args.overlap, quadratic_overlap=True)
        pycolmap.match_sequential(database, matching, pairing, device=device)
    folder = out / "sparse"
    folder.mkdir()
    options = pycolmap.IncrementalPipelineOptions(num_threads=args.threads, random_seed=SEED)
    models = pycolmap.incremental_mapping(database, images, folder, options)
    model_number = max(models, key=lambda i: models[i].num_reg_images(), default=None)
    model = models.get(model_number)
    registered = {} if model is None else {
        int(Path(image.name).stem): image for image in model.images.values() if image.has_pose
    }
    if not set(registered) <= set(fit):
        raise ValueError("A held-out image entered the sparse training reconstruction")
    fraction = len(registered) / len(fit)
    write_json(out / "registration.json", {
        "requested_fit_ids": fit, "registered_fit_ids": sorted(registered),
        "fit_fraction": fraction, "required_fit_fraction": args.min_registration,
        "seconds": perf_counter() - started,
        "largest_model": model_number,
        "models": {str(i): {"images": m.num_reg_images(), "points": m.num_points3D()}
                   for i, m in models.items()},
    })
    if len(registered) < 20 or fraction < args.min_registration or model.num_points3D() < 100:
        raise RuntimeError(f"COLMAP registered {len(registered)}/{len(fit)} fit views in its largest "
                           "model. See registration.json. Both arms require one shared camera map.")
    if len(model.cameras) != 1:
        raise ValueError("Expected one shared COLMAP camera")
    return model, registered, database


def localize(out, images, model, registered, database, heldout, threads):
    query_path = out / "heldout.db"
    extract_features(query_path, images, heldout, threads, pycolmap.Device.cpu)
    camera = next(iter(model.cameras.values()))
    poses, report, cache = {}, {}, {}
    options = pycolmap.AbsolutePoseEstimationOptions()
    options.ransac.max_error = 3.0
    options.ransac.random_seed = SEED
    with pycolmap.Database.open(database) as fit_db, pycolmap.Database.open(query_path) as query_db:
        for query in sorted(query_db.read_all_images(), key=lambda image: image.name):
            frame = int(Path(query.name).stem)
            xy = query_db.read_keypoints(query.image_id)[:, :2].astype(np.float64)
            query_desc = np.ascontiguousarray(query_db.read_descriptors(query.image_id).data,
                                               dtype=np.float32)
            refs = sorted(registered, key=lambda i: (abs(i - frame), i))[:14]
            cache = {ref: cache[ref] for ref in refs if ref in cache}
            proposed = []
            for ref in refs:
                if ref not in cache:
                    image = registered[ref]
                    indices = [i for i, point in enumerate(image.points2D)
                               if point.has_point3D() and model.point3D(point.point3D_id).error <= 2.0]
                    if len(indices) < 10:
                        cache[ref] = None
                    else:
                        desc = np.ascontiguousarray(fit_db.read_descriptors(image.image_id).data[indices],
                                                    dtype=np.float32)
                        points = [image.points2D[i].point3D_id for i in indices]
                        cache[ref] = (desc, cv2.flann_Index(desc, dict(algorithm=1, trees=4)), points)
                if cache[ref] is None or not len(query_desc):
                    continue
                _, search, points = cache[ref]
                indices, distance = search.knnSearch(query_desc, 2, params={"checks": 48})
                for i in np.flatnonzero(distance[:, 0] < .75**2 * distance[:, 1]):
                    proposed.append((distance[i, 0] / distance[i, 1], int(i), points[indices[i, 0]]))
            pairs, used_pixels, used_points = [], set(), set()
            for _, i, point in sorted(proposed):
                if i not in used_pixels and point not in used_points:
                    pairs.append((i, point))
                    used_pixels.add(i)
                    used_points.add(point)
            row = {"correspondences": len(pairs), "inliers": 0}
            if len(pairs) >= 30:
                xyz = np.array([model.point3D(point).xyz for _, point in pairs])
                result = pycolmap.estimate_and_refine_absolute_pose(xy[[i for i, _ in pairs]], xyz,
                                                                   camera, options)
                if result is not None:
                    row["inliers"] = int(result["num_inliers"])
                    if row["inliers"] >= 30:
                        poses[frame] = result["cam_from_world"].matrix()
            report[str(frame)] = row | {"localized": frame in poses}
    write_json(out / "heldout_localization.json", report)
    if not poses:
        raise RuntimeError("No held-out views localized to the fit-only RGB map")
    return poses


def normalize_cameras(fit, heldout, registered, poses):
    extrinsics = [registered[i].cam_from_world().matrix() for i in fit] + [poses[i] for i in heldout]
    views = np.repeat(np.eye(4)[None], len(extrinsics), axis=0)
    views[:, :3] = np.stack(extrinsics)
    centers = np.linalg.inv(views)[:, :3, 3]
    origin = centers[:len(fit)].mean(axis=0)
    radius = np.linalg.norm(centers[:len(fit)] - origin, axis=1).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("COLMAP fit cameras have no translation baseline")
    factor = 3.0 / radius
    centers = (centers - origin) * factor
    views[:, :3, 3] = -np.einsum("nij,nj->ni", views[:, :3, :3], centers)
    return views, centers, origin, factor


def rectification(camera, size):
    k = camera.calibration_matrix().copy()
    k[0] *= size[0] / camera.width
    k[1] *= size[1] / camera.height
    cv_k = k.copy()
    cv_k[:2, 2] -= .5
    distortion = np.array([camera.params[-1], 0., 0., 0.])
    maps = cv2.initUndistortRectifyMap(cv_k, distortion, None, cv_k, size, cv2.CV_32FC1)
    return k, cv_k, maps


def rgb_cloud(model, origin, factor, requested):
    points = [p for _, p in sorted(model.points3D.items()) if p.track.length() >= 3
              and p.error <= 2 and np.isfinite(p.xyz).all()]
    if len(points) < 100:
        raise ValueError(f"Only {len(points)} fit-only tracks meet the seeding filter")
    rng = np.random.default_rng(SEED)
    if len(points) > requested:
        points = [points[i] for i in rng.choice(len(points), requested, replace=False)]
    return (np.array([p.xyz - origin for p in points]) * factor,
            np.array([p.color for p in points], dtype=np.float32) / 255.)


def make_seeds(points, colors):
    distances, _ = cKDTree(points).query(points, k=4)
    radii = np.sqrt(np.mean(distances[:, 1:] ** 2, axis=1)).clip(.001, .12)
    quats = np.zeros((len(points), 4), dtype=np.float32)
    quats[:, 0] = 1.
    return {"points": points.astype(np.float32), "rgb": colors.astype(np.float32),
            "scales": np.repeat(radii[:, None], 3, axis=1).astype(np.float32), "quats": quats}


def lidar_scale(archive, fit, centers):
    with archive.open(f"{CAPTURE}/odometry.csv") as member:
        rows = list(csv.DictReader(TextIOWrapper(member, encoding="utf-8-sig"), skipinitialspace=True))
    target = np.array([[float(rows[i][key]) for key in ("x", "y", "z")] for i in fit])
    center0, target0 = centers - centers.mean(axis=0), target - target.mean(axis=0)
    left, singular, right = np.linalg.svd(center0.T @ target0)
    sign = np.ones(3)
    sign[-1] = np.linalg.det(left @ right)
    scale = float(singular @ sign / np.square(center0).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Fit-only odometry did not yield a valid metre scale for LiDAR fusion")
    rotation = (left * sign) @ right
    residuals = np.linalg.norm(scale * center0 @ rotation - target0, axis=1)
    return scale, np.percentile(residuals, [50, 90]).tolist()


def depth_image(archive, frame, maps=None):
    depth, confidence = [
        cv2.imdecode(np.frombuffer(archive.read(f"{CAPTURE}/{kind}/{frame:06d}.png"), np.uint8),
                     cv2.IMREAD_UNCHANGED)
        for kind in ("depth", "confidence")
    ]
    if (depth is None or confidence is None or depth.shape != (192, 256)
            or confidence.shape != depth.shape or depth.dtype != np.uint16 or confidence.dtype != np.uint8):
        raise ValueError(f"Invalid depth/confidence at frame {frame}")
    valid = (depth >= 250) & (depth <= 5000) & (confidence == 2)
    depth = np.where(valid, depth, 0).astype(np.uint16)
    return cv2.remap(depth, *maps, cv2.INTER_NEAREST) if maps is not None else depth


def lidar_cloud(archive, out, fit, images, camera, views, centers, count, *, recorded_depth_ks=None):
    import open3d as o3d

    started = perf_counter()
    size = (256, 192)
    if recorded_depth_ks is None:
        scale, residuals = lidar_scale(archive, fit, centers[:len(fit)])
        _, k, maps = rectification(camera, size)
        intrinsics = [o3d.core.Tensor(k)] * len(fit)
        source = "High-confidence fit-view iPhone depth fused using shared RGB-only COLMAP poses"
        scale_receipt = {"metres_per_colmap_unit": scale, "odometry_similarity_residual_median_p90_m": residuals}
    else:
        scale, maps = 1., None
        intrinsics = [o3d.core.Tensor(k) for k in recorded_depth_ks]
        source = "High-confidence fit-view iPhone depth fused using recorded Stray Scanner poses"
        scale_receipt = {"metres_per_world_unit": scale}
    f32 = o3d.core.Dtype.Float32
    volume = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(f32, f32, f32),
        attr_channels=((1,), (1,), (3,)), voxel_size=.01, block_resolution=16, block_count=2048,
        device=o3d.core.Device("CPU:0"),
    )
    used = []
    for index, (frame, intrinsic) in enumerate(zip(fit, intrinsics, strict=True)):
        depth = depth_image(archive, frame, maps)
        if not depth[::4, ::4].any():
            continue
        bgr = cv2.imread(str(images / name(frame)), cv2.IMREAD_COLOR)
        color = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        if maps is not None:
            color = cv2.remap(color, *maps, cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        metric_depth = o3d.t.geometry.Image(depth.astype(np.float32) * .001)
        color_image = o3d.t.geometry.Image(rgb)
        view = views[index].copy()
        view[:3, 3] *= scale
        extrinsic = o3d.core.Tensor(view)
        blocks = volume.compute_unique_block_coordinates(metric_depth, intrinsic, extrinsic, 1., 5.001, 4.)
        volume.integrate(blocks, metric_depth, color_image, intrinsic, intrinsic, extrinsic, 1., 5.001, 4.)
        used.append(frame)
        if len(used) % 200 == 0:
            print(f"Fused {len(used)} fit-view LiDAR frames", flush=True)
    mesh = volume.extract_triangle_mesh(weight_threshold=1.5).to_legacy()
    indices = np.asarray(mesh.triangles)
    if len(indices) == 0:
        raise ValueError("Fit-only LiDAR fusion produced an empty surface")
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) / scale)
    np.clip(np.asarray(mesh.vertex_colors), 0, 1, out=np.asarray(mesh.vertex_colors))
    if not o3d.io.write_triangle_mesh(str(out / "lidar_seed_surface.ply"), mesh):
        raise OSError("Could not write LiDAR seed mesh")
    vertices = np.asarray(mesh.vertices)
    triangles = vertices[indices]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    if not np.isfinite(areas).all() or areas.sum() <= 0 or not mesh.has_vertex_colors():
        raise ValueError("LiDAR mesh has invalid areas or missing colors")
    rng = np.random.default_rng(SEED)
    selected = rng.choice(len(indices), count, p=areas / areas.sum())
    u, v = rng.random((2, count))
    u = np.sqrt(u)
    weights = np.column_stack([1. - u, u * (1. - v), u * v])
    points = np.einsum("ni,nij->nj", weights, triangles[selected])
    colors = np.einsum("ni,nij->nj", weights, np.asarray(mesh.vertex_colors)[indices[selected]])
    write_json(out / "lidar_fusion.json", {
        **scale_receipt,
        "voxel_metres": .01, "triangles": len(indices), "integrated_fit_ids": used,
        "seconds": perf_counter() - started,
        "source": source,
    })
    return points, colors


def prepare(args, out):
    archive_sha = sha(args.archive)
    if archive_sha != ARCHIVE_SHA256:
        raise ValueError(f"{args.archive} does not match the audited newscan.zip (SHA-256 {archive_sha})")
    size = (args.width, args.width * 3 // 4)
    shared = out / "shared"
    shared.mkdir()
    with ZipFile(args.archive) as archive:
        requested_fit, requested_heldout = frozen_split(archive, args.frame_range)
        if len(requested_fit) < 20 or not requested_heldout:
            raise ValueError("The frame range needs at least 20 fit views and one held-out view")
        print(f"Decoding {len(requested_fit)} fit frames and {len(requested_heldout)} held-out frames", flush=True)
        images = extract_rgb(archive, shared, requested_fit, requested_heldout, size)
        model, registered, database = map_fit(shared, images, requested_fit, args)
        return build_inputs(args, out, archive, archive_sha, size, images, model, registered,
                            database, requested_fit, requested_heldout)


def build_inputs(args, out, archive, archive_sha, size, images, model, registered,
                 database, requested_fit, requested_heldout):
    shared = out / "shared"
    poses = localize(shared, images, model, registered, database, requested_heldout, args.threads)
    fit, heldout = sorted(registered), sorted(poses)
    print(f"Using {len(fit)} shared fit cameras and {len(heldout)} shared held-out cameras", flush=True)
    views, centers, origin, factor = normalize_cameras(fit, heldout, registered, poses)
    points, colors = rgb_cloud(model, origin, factor, args.initial_gaussians)
    arm_seeds = {"rgb_only": make_seeds(points, colors)}
    camera = next(iter(model.cameras.values()))
    arm_seeds["lidar_surface"] = make_seeds(
        *lidar_cloud(archive, shared, fit, images, camera, views, centers, len(points)))
    k, _, maps = rectification(camera, size)
    all_frames = fit + heldout
    rgb = np.lib.format.open_memmap(shared / "rgb.npy", mode="w+", dtype=np.uint8,
                                   shape=(len(all_frames), size[1], size[0], 3))
    for index, frame in enumerate(all_frames):
        image = cv2.imread(str(images / name(frame)), cv2.IMREAD_COLOR)
        rgb[index] = cv2.cvtColor(cv2.remap(image, *maps, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    rgb.flush()
    del rgb
    ks = np.repeat(k[None], len(all_frames), axis=0)
    return save_prepared(out, archive_sha, size, fit, heldout, views, ks, centers, arm_seeds,
                         requested_fit, requested_heldout)


def save_prepared(out, archive_sha, size, fit, heldout, views, ks, centers, arm_seeds,
                  requested_fit, requested_heldout, *, pose_source=COLMAP_POSES, depth_ks=None,
                  source_path=Path(__file__)):
    shared = out / "shared"
    seed_count = len(arm_seeds["rgb_only"]["points"])
    camera_fields = {"depth_ks": depth_ks.astype(np.float32)} if depth_ks is not None else {}
    np.savez(shared / "cameras.npz", fit=np.arange(len(fit)), heldout=np.arange(len(fit), len(fit) + len(heldout)),
             views=views.astype(np.float32), ks=ks.astype(np.float32), positions_m=centers.astype(np.float32),
             **camera_fields)
    common_hashes = {filename: sha(shared / filename) for filename in ("rgb.npy", "cameras.npz")}
    for arm in ARMS:
        folder = out / arm / "prepared"
        folder.mkdir(parents=True)
        for filename in common_hashes:
            try:
                os.link(shared / filename, folder / filename)
            except OSError:
                copyfile(shared / filename, folder / filename)
        np.savez_compressed(folder / "seeds.npz", **arm_seeds[arm])
        write_json(folder / "inputs.json", {
            "archive_sha256": archive_sha, "fit_frame_ids": fit, "heldout_frame_ids": heldout,
            "seed_count": seed_count, "shared_sha256": common_hashes, "pose_source": pose_source,
            "initialization": ("Fit-view LiDAR TSDF mesh" if arm == "lidar_surface"
                               else ("Fit-view RGB points triangulated with recorded poses" if depth_ks is not None
                                     else "Fit-view RGB COLMAP sparse points")),
        })
    write_json(out / "prepared.json", {
        "archive_sha256": archive_sha, "rgb_size": size, "seed_count": seed_count,
        "pose_source": pose_source,
        "fit_views": len(fit), "heldout_views": len(heldout),
        "requested_fit_views": len(requested_fit), "requested_heldout_views": len(requested_heldout),
        "seed_sha256": {arm: sha(out / arm / "prepared/seeds.npz") for arm in ARMS},
        "source_sha256": sha(source_path),
    })
    return seed_count


def verify_prepared(root):
    receipt = read_json(root / "prepared.json")
    common = {filename: sha(root / "shared" / filename) for filename in ("rgb.npy", "cameras.npz")}
    records = {}
    for arm in ARMS:
        folder = root / arm / "prepared"
        metadata = read_json(folder / "inputs.json")
        if (metadata["shared_sha256"] != common or metadata["seed_count"] != receipt["seed_count"]
                or metadata["archive_sha256"] != receipt["archive_sha256"]
                or any(not (folder / filename).samefile(root / "shared" / filename)
                       and sha(folder / filename) != digest for filename, digest in common.items())
                or sha(folder / "seeds.npz") != receipt["seed_sha256"][arm]):
            raise ValueError(f"Prepared inputs changed for {arm}")
        records[arm] = metadata
    for key in ("fit_frame_ids", "heldout_frame_ids"):
        if records[ARMS[0]][key] != records[ARMS[1]][key]:
            raise ValueError(f"Prepared arms have different {key}")
    return receipt


def train_worker(prepared, model, count, steps, headroom):
    import torch

    from iphone_rescan_a05 import train

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    train(prepared, model, count, steps, quality=True, posed_rgb=True, growth_headroom_mib=headroom)
    protocol_path = model / "protocol.json"
    protocol = read_json(protocol_path)
    protocol["sampling"] = read_json(prepared / "inputs.json")["initialization"]
    write_json(protocol_path, protocol)


def train_arms(args, out, prepared, receipt):
    for arm in ARMS:
        folder = out / arm
        model = folder / "model"
        model.mkdir(parents=True)
        command = [
            sys.executable, "-u", str(Path(__file__).resolve()), "_train",
            str(prepared / arm / "prepared"), str(model), str(receipt["seed_count"]),
            str(args.steps), str(args.growth_headroom_mib),
        ]
        print(f"Training {arm} for {args.steps:,} updates", flush=True)
        with (folder / "training.log").open("w", encoding="utf-8", buffering=1) as log, \
                subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace") as task:
            for line in task.stdout:
                log.write(line)
                print(line, end="", flush=True)
            if task.wait():
                raise RuntimeError(f"{arm} training failed. See {folder / 'training.log'}")
    schedules = [np.load(out / arm / "model/training_sequence.npy") for arm in ARMS]
    if not np.array_equal(*schedules) or len(schedules[0]) != args.steps:
        raise ValueError("The two training camera schedules differ")


def write_panel(path, images, title, *, crop=None):
    from PIL import Image, ImageDraw

    tile_width = 520
    if crop is not None:
        left, top, right, bottom = crop
        images = [image[top:bottom, left:right] for image in images]
    panels = [Image.fromarray(image).transpose(Image.Transpose.ROTATE_270) for image in images]
    tile_height = round(tile_width * panels[0].height / panels[0].width)
    canvas = Image.new("RGB", (3 * tile_width, tile_height + 48), "#182028")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 5), title, fill="white")
    for i, (caption, image) in enumerate(zip(("Recorded RGB", "LiDAR surface", "RGB only"), panels, strict=True)):
        draw.text((i * tile_width + 10, 26), caption, fill="white")
        canvas.paste(image.resize((tile_width, tile_height), Image.Resampling.LANCZOS), (i * tile_width, 48))
    canvas.save(path, quality=94)


def poster_crop(box, camera, size):
    left, top, right, bottom = box
    corners = np.array([[left, top], [right, top], [left, bottom], [right, bottom]], dtype=np.float64)
    corners *= np.array(size) / NATIVE_SIZE
    if camera is not None:
        _, k, _ = rectification(camera, size)
        distortion = np.array([camera.params[-1], 0., 0., 0.])
        corners = cv2.undistortPoints(corners[:, None, :], k, distortion, P=k)[:, 0]
    lower = np.maximum(np.floor(corners.min(axis=0)), [0, 0]).astype(int)
    upper = np.minimum(np.ceil(corners.max(axis=0)), size).astype(int)
    if np.any(upper <= lower):
        raise ValueError("Poster crop lies outside the rectified image")
    return (*lower, *upper)


def evaluate(args, out, prepared):
    import torch
    from skimage.metrics import structural_similarity

    from iphone_rescan_a05 import ARM, load_posed
    from stray_painter import render
    from stray_quality_evaluate import export_checkpoint

    with torch.inference_mode(), ZipFile(args.archive) as archive:
        size, images, split, views, ks = load_posed(prepared / "rgb_only/prepared")
        inputs = read_json(prepared / "rgb_only/prepared/inputs.json")
        depth_size = (256, 192)
        fusion = read_json(prepared / "shared/lidar_fusion.json")
        if "depth_ks" in split:
            camera, maps = None, None
            scale, depth_ks = fusion["metres_per_world_unit"], split["depth_ks"]
        else:
            scale = fusion["metres_per_colmap_unit"]
            source_model = read_json(prepared / "shared/registration.json")["largest_model"]
            map_model = pycolmap.Reconstruction(prepared / "shared/sparse" / str(source_model))
            camera = next(iter(map_model.cameras.values()))
            depth_k, _, maps = rectification(camera, depth_size)
            depth_ks = np.broadcast_to(depth_k, (len(ks), 3, 3)).copy()
        depth_ks = torch.as_tensor(depth_ks, dtype=ks.dtype, device=ks.device)
        poster = read_json(ROOT / "scripts/newscan_evaluation_regions.json")["poster_native_xyxy"]
        checkpoints, models, results, pairs = {}, {}, {}, []
        for arm in ARMS:
            checkpoints[arm] = out / arm / f"model/checkpoints/{ARM}_{args.steps}.pt"
            state = torch.load(checkpoints[arm], map_location="cuda", weights_only=True)
            models[arm] = (tuple(state[key] for key in ("means", "quats", "scales", "opacities", "sh")),
                           state["sh_degree"])
            (out / arm / "renders").mkdir()
            results[arm] = []
        del state
        comparison = out / "comparisons"
        comparison.mkdir()
        for index, frame in zip(split["heldout"], inputs["heldout_frame_ids"], strict=True):
            target_u8 = np.array(images.native[index])
            target = target_u8.astype(np.float32) / 255.
            measured = depth_image(archive, frame, maps).astype(np.float32) / 1000.
            valid = measured > 0
            previews = [target_u8]
            for arm in ARMS:
                state, degree = models[arm]
                pixels, _ = render(state, views[index], ks[index], *size, degree)
                predicted = pixels[0].clamp(0., 1.).cpu().numpy()
                rendered_depth, alpha = render(state, views[index], depth_ks[index], *depth_size, degree, depth=True)
                depth = rendered_depth[0, :, :, 3].cpu().numpy() * scale
                hit = valid & (alpha[0, :, :, 0].cpu().numpy() >= .5) & np.isfinite(depth) & (depth > 0)
                errors = np.abs(depth[hit] - measured[hit])
                results[arm].append({
                    "frame": frame, "psnr_db": -10 * math.log10(max(float(np.mean((predicted - target) ** 2)), 1e-12)),
                    "ssim": float(structural_similarity(target, predicted, channel_axis=2, data_range=1.,
                                                        gaussian_weights=True, win_size=11)),
                    "lidar_eligible": int(valid.sum()), "lidar_covered": int(hit.sum()),
                    "lidar_within_50mm": int((errors <= .05).sum()),
                    "lidar_median_abs_mm_on_covered": float(1000 * np.median(errors)) if len(errors) else None,
                })
                image = np.rint(255 * predicted).astype(np.uint8)
                previews.append(image)
                render_path = out / arm / "renders" / f"{frame:06d}.png"
                if not cv2.imwrite(str(render_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                    raise OSError(f"Could not write {render_path}")
            whole = f"comparisons/{frame:06d}.jpg"
            write_panel(out / whole, previews, f"Held-out frame {frame:06d}")
            detail = None
            if str(frame) in poster:
                detail = f"comparisons/{frame:06d}_poster.jpg"
                write_panel(out / detail, previews, f"Poster crop in frame {frame:06d}",
                            crop=poster_crop(poster[str(frame)], camera, size))
            pairs.append({"frame": frame, "image": whole, "poster": detail})
        del models, state
        torch.cuda.empty_cache()

    summary = {}
    for arm in ARMS:
        rows = results[arm]
        with (out / arm / "heldout.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        eligible = sum(row["lidar_eligible"] for row in rows)
        summary[arm] = {key: float(np.mean([row[key] for row in rows])) for key in METRICS}
        for key in ("lidar_covered", "lidar_within_50mm"):
            summary[arm][f"{key}_fraction"] = (sum(row[key] for row in rows) / eligible) if eligible else None
        summary[arm]["training"] = read_json(out / arm / "model/training.json")
        summary[arm]["export"] = export_checkpoint(checkpoints[arm], out / arm / "scene.ply")
    return summary, pairs


def compare_html(out, receipt, summary, pairs, steps):
    rows = []
    for arm, caption in zip(ARMS, ("LiDAR surface", "RGB only"), strict=True):
        scores = summary[arm]
        coverage = scores["lidar_covered_fraction"]
        accurate = scores["lidar_within_50mm_fraction"]
        depth = f"<td>{coverage:.1%}</td><td>{accurate:.1%}</td>" if coverage is not None else "<td>n/a</td><td>n/a</td>"
        rows.append(f'<tr><th>{caption}</th><td>{scores["psnr_db"]:.2f}</td><td>{scores["ssim"]:.4f}</td>'
                    f'{depth}<td>{scores["training"]["gaussians"]:,}</td>'
                    f'<td><a href="{arm}/scene.ply">PLY</a> · <a href="{arm}/heldout.csv">Per-view scores</a></td></tr>')
    figures = []
    for pair in pairs:
        for path in (pair["image"], pair["poster"]):
            if path:
                figures.append(f'<figure><a href="{path}"><img src="{path}" loading="lazy" '
                               f'alt="Recorded RGB, LiDAR surface and RGB-only render for frame {pair["frame"]}"></a></figure>')
    psnr_delta = summary["lidar_surface"]["psnr_db"] - summary["rgb_only"]["psnr_db"]
    recorded = receipt.get("pose_source") == RECORDED_POSES
    fit_verb, heldout_verb = ("used", "used") if recorded else ("registered", "localized")
    camera_description = "recorded Stray Scanner cameras" if recorded else "RGB-estimated cameras"
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Newscan booth initialization comparison</title>
<style>
body{{font:16px system-ui,sans-serif;color:#182028;background:#f6f8fa;max-width:1200px;margin:24px auto;padding:0 16px}}
table{{width:100%;border-collapse:collapse;background:white}}th,td{{text-align:left;padding:8px;border-bottom:1px solid #cbd5e1}}
figure{{margin:20px 0}}img{{width:100%;height:auto}}.table{{overflow-x:auto}}
</style>
<main><h1>Newscan booth</h1>
<p>{receipt["fit_views"]}/{receipt["requested_fit_views"]} fit cameras {fit_verb} ·
{len(pairs)}/{receipt["requested_heldout_views"]} held-out views {heldout_verb} ·
{receipt["seed_count"]:,} initial Gaussians per arm · {steps:,} RGB training updates</p>
<div class="table"><table><thead><tr><th>Initialization</th><th>PSNR (dB)</th><th>SSIM</th>
<th>Depth coverage</th><th>Within 50 mm</th><th>Final Gaussians</th><th>Files</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p>LiDAR-surface minus RGB-only PSNR is {psnr_delta:+.2f} dB. Depth columns use all eligible
held-out iPhone LiDAR pixels as the denominator. Coverage requires valid rendered depth and opacity
of at least 0.5. Both models use the same {camera_description}.</p>
{''.join(figures)}</main></html>
"""
    (out / "comparison.html").write_text(html, encoding="utf-8")


def run(args, *, prepare_inputs=prepare, pose_source=COLMAP_POSES):
    archive, out, prepared = args.archive, args.output, args.prepared or args.output
    if not archive.is_file():
        raise SystemExit(f"Archive not found at {archive}. Place newscan.zip at the path you pass.")
    if args.prepared is None and which("ffmpeg") is None:
        raise SystemExit("Install FFmpeg and place ffmpeg on PATH.")
    if args.colmap_cuda and not pycolmap.has_cuda:
        raise SystemExit("This PyCOLMAP build lacks CUDA. Omit --colmap-cuda to run COLMAP on CPU.")
    if args.prepared is not None:
        cached_source = read_json(prepared / "prepared.json").get("pose_source", COLMAP_POSES)
        if cached_source != pose_source:
            raise SystemExit(f"Prepared inputs use {cached_source}. This runner requires {pose_source}.")
    if not args.prepare_only:
        import fused_ssim  # noqa: F401
        import plyfile  # noqa: F401
        import skimage  # noqa: F401
        import torch

        if not torch.cuda.is_available() or which("nvidia-smi") is None:
            raise SystemExit("Training needs CUDA PyTorch and nvidia-smi on PATH.")
        print("Checking the gsplat CUDA extension before preprocessing", flush=True)
        from gsplat.cuda._backend import _C

        if _C is None:
            raise SystemExit("gsplat CUDA extension is unavailable. Check CUDA_HOME, nvcc and the Git submodules.")
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(SEED)
    started = perf_counter()
    with (out / "experiment_log.md").open("w", encoding="utf-8", buffering=1) as log:
        log.write("# Newscan booth LiDAR versus RGB initialization\n\n")
        try:
            if args.prepared is None:
                log.write(f"Preparing both initializations with {pose_source}.\n\n")
                prepare_inputs(args, out)
            elif sha(archive) != ARCHIVE_SHA256:
                raise ValueError("Prepared reuse requires the audited newscan.zip for held-out depth evaluation")
            receipt = verify_prepared(prepared)
            log.write(f"Prepared {receipt['fit_views']} fit views, {receipt['heldout_views']} held-out views, "
                      f"and {receipt['seed_count']:,} initial Gaussians per arm.\n\n")
            if args.prepare_only:
                print(f"Preparation complete: {out / 'prepared.json'}", flush=True)
                return
            log.write(f"Training both arms sequentially for {args.steps:,} updates each.\n\n")
            train_arms(args, out, prepared, receipt)
            log.write("Matched schedules verified. Evaluating the final checkpoints.\n\n")
            summary, pairs = evaluate(args, out, prepared)
            write_json(out / "summary.json", receipt | {
                "steps_per_arm": args.steps, "sources": str(prepared), "models": summary,
                "heldout": pairs, "wall_seconds": perf_counter() - started,
                "lidar_fusion": read_json(prepared / "shared/lidar_fusion.json"),
            })
            compare_html(out, receipt, summary, pairs, args.steps)
            log.write(f"Completed in {perf_counter() - started:.1f} s. "
                      "[Side-by-side comparison](comparison.html) · [Metrics](summary.json)\n")
            print(f"Open {out / 'comparison.html'}", flush=True)
        except (Exception, KeyboardInterrupt) as error:
            log.write(f"Run stopped with {type(error).__name__}. {error}\n")
            raise


def main(*, prepare_inputs=prepare, pose_source=COLMAP_POSES):
    parser = argparse.ArgumentParser(description=f"Compare Newscan booth initializations. Cameras: {pose_source}.")
    parser.add_argument("archive", type=Path, help="Audited newscan.zip")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--steps", type=int, default=20_000, help="Updates per arm (default 20000)")
    parser.add_argument("--initial-gaussians", type=int, default=150_000,
                        help="Maximum shared seed count, limited by triangulated RGB points (default 150000)")
    parser.add_argument("--width", type=int, default=960, help="Landscape image width (default 960)")
    if pose_source == COLMAP_POSES:
        parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
        parser.add_argument("--overlap", type=int, default=18, help="Sequential matching overlap (default 18)")
        parser.add_argument("--min-registration", type=float, default=.8, help="Required fit fraction (default 0.8)")
        parser.add_argument("--colmap-cuda", action="store_true",
                            help="Run fit-image SIFT extraction and matching with a CUDA-enabled PyCOLMAP build")
        parser.add_argument("--exhaustive", action="store_true", help="Match all RGB pairs instead of sequential pairs")
    else:
        parser.set_defaults(colmap_cuda=False)
    parser.add_argument("--frame-range", type=int, nargs=2, default=(0, 13601), metavar=("START", "STOP"),
                        help="Restrict the experiment to this half-open original frame range")
    parser.add_argument("--growth-headroom-mib", type=int, default=0, help="Optional per-arm CUDA growth guard")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Build the cameras and seeds without training")
    mode.add_argument("--prepared", type=Path, help="Reuse a completed preparation from an earlier run")
    args = parser.parse_args()
    if args.width < 320 or args.width % 8:
        parser.error("--width must be at least 320 and divisible by eight")
    if pose_source == COLMAP_POSES and (min(args.threads, args.overlap) < 1 or not 0 < args.min_registration <= 1):
        parser.error("Provide positive thread and overlap counts and registration in (0, 1]")
    if args.initial_gaussians < 100 or args.steps < 2 or args.growth_headroom_mib < 0:
        parser.error("Provide at least 100 initial Gaussians, two training updates and nonnegative headroom")
    if not 0 <= args.frame_range[0] < args.frame_range[1] <= 13601:
        parser.error("--frame-range must be within [0, 13601)")
    args.archive = args.archive.resolve()
    args.output = args.output.resolve()
    args.prepared = args.prepared.resolve() if args.prepared else None
    run(args, prepare_inputs=prepare_inputs, pose_source=pose_source)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_train":
        _, _, prepared, model, count, steps, headroom = sys.argv
        train_worker(Path(prepared), Path(model), int(count), int(steps), int(headroom))
    else:
        main()
