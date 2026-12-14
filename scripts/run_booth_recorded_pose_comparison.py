"""Compare RGB and LiDAR seed points with fixed Stray Scanner booth cameras."""

import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from run_booth_lidar_vs_rgb import (
    ARCHIVE_SHA256, CAPTURE, NATIVE_SIZE, RECORDED_POSES, extract_rgb, frozen_split,
    lidar_cloud, main, make_seeds, name, save_prepared, sha,
)


def recorded_cameras(archive, frames, size):
    with archive.open(f"{CAPTURE}/odometry.csv") as member:
        rows = list(csv.DictReader(TextIOWrapper(member, encoding="utf-8-sig"), skipinitialspace=True))
    columns = ("x", "y", "z", "qx", "qy", "qz", "qw", "fx", "fy", "cx", "cy")
    data = np.array([[float(rows[frame][key]) for key in columns] for frame in frames])
    if not np.isfinite(data).all() or np.any(data[:, 7:9] <= 0):
        raise ValueError("Recorded poses or camera intrinsics are invalid")
    centers = data[:, :3]
    rotations = Rotation.from_quat(data[:, 3:7]).as_matrix().transpose(0, 2, 1)
    views = np.repeat(np.eye(4)[None], len(frames), axis=0)
    views[:, :3, :3] = rotations
    views[:, :3, 3] = -np.einsum("nij,nj->ni", rotations, centers)

    # Match stray_painter.camera_arrays: calibrate at the depth raster, then
    # scale its half-pixel centers for RGB rendering.
    depth_size = np.array([256, 192])
    fx, fy, cx, cy = (data[:, 7:] * np.tile(depth_size / NATIVE_SIZE, 2)).T
    depth_cv_ks = np.repeat(np.eye(3)[None], len(frames), axis=0)
    depth_cv_ks[:, 0, 0], depth_cv_ks[:, 1, 1] = fx, fy
    depth_cv_ks[:, 0, 2], depth_cv_ks[:, 1, 2] = cx, cy
    depth_ks = depth_cv_ks.copy()
    depth_ks[:, :2, 2] += .5
    ks = depth_ks.copy()
    ks[:, :2] *= (np.array(size) / depth_size)[None, :, None]
    return views, ks, centers, depth_ks, depth_cv_ks


def prepare_recorded(args, out):
    from run_dl3dv_a05 import triangulate

    archive_sha = sha(args.archive)
    if archive_sha != ARCHIVE_SHA256:
        raise ValueError(f"{args.archive} does not match the audited newscan.zip (SHA-256 {archive_sha})")
    size = (args.width, args.width * 3 // 4)
    shared = out / "shared"
    shared.mkdir()
    with ZipFile(args.archive) as archive:
        fit, heldout = frozen_split(archive, args.frame_range)
        if len(fit) < 20 or not heldout:
            raise ValueError("The frame range needs at least 20 fit views and one held-out view")
        frames = fit + heldout
        views, ks, centers, depth_ks, depth_cv_ks = recorded_cameras(archive, frames, size)
        print(f"Decoding {len(fit)} fit frames and {len(heldout)} held-out frames", flush=True)
        images = extract_rgb(archive, shared, fit, heldout, size)
        rgb = np.lib.format.open_memmap(shared / "rgb.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(frames), size[1], size[0], 3))
        for index, frame in enumerate(frames):
            image = cv2.imread(str(images / name(frame)), cv2.IMREAD_COLOR)
            rgb[index] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb.flush()

        print("Triangulating RGB seed points with fixed recorded cameras", flush=True)
        rgb_seeds = triangulate(rgb, views, ks, np.arange(len(fit)), offsets=(1, 2, 4, 8, 16),
                                max_points=args.initial_gaussians)
        del rgb
        count = len(rgb_seeds["points"])
        print(f"Fusing the LiDAR surface to match {count:,} RGB seeds", flush=True)
        lidar_points, lidar_colors = lidar_cloud(archive, shared, fit, images, None, views, centers, count,
                                                recorded_depth_ks=depth_cv_ks[:len(fit)])
    seeds = {"rgb_only": make_seeds(rgb_seeds["points"], rgb_seeds["rgb"]),
             "lidar_surface": make_seeds(lidar_points, lidar_colors)}
    return save_prepared(out, archive_sha, size, fit, heldout, views, ks, centers, seeds, fit, heldout,
                         pose_source=RECORDED_POSES, depth_ks=depth_ks, source_path=Path(__file__))


if __name__ == "__main__":
    main(prepare_inputs=prepare_recorded, pose_source=RECORDED_POSES)
