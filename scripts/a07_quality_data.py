"""Prepare read-only Mip-NeRF 360 inputs and register a dataset-only A07 experiment."""

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from a07_quality_engine import CONFIG, CONTRAST
from run_a05_mip360 import INDOOR, REPO, read_json, sha256, write_json

ORDER = (
    "bicycle",
    "garden",
    "room",
    "flowers",
    "treehill",
    "counter",
    "stump",
    "kitchen",
    "bonsai",
)


def locate(data, scene):
    factor = 2 if scene in INDOOR else 4
    prepared = data / f"{scene}_factor{factor}"
    if prepared.is_dir():
        return prepared, "images"
    return data / scene, f"images_{factor}"


def prepare(root, data, scene):
    import pycolmap
    from PIL import Image

    base, folder = locate(data, scene)
    images = base / folder
    sparse = base / "sparse/0"
    if not images.is_dir() or not sparse.is_dir():
        raise FileNotFoundError(
            f"Need {images} and {sparse} or prepared {scene}_factor{2 if scene in INDOOR else 4}"
        )
    rec = pycolmap.Reconstruction(str(sparse))
    paths = {}
    for f in images.iterdir():
        if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
            if f.stem in paths:
                raise ValueError(f"Duplicate stem {f.stem}")
            paths[f.stem] = f
    dims = {}
    views = []
    for idx in rec.reg_image_ids():
        im = rec.images[idx]
        src = paths[Path(im.name).stem]
        with Image.open(src) as pixels:
            if dims.setdefault(im.camera_id, pixels.size) != pixels.size:
                raise ValueError(f"Inconsistent camera dimensions at {src}")
        if folder == "images" and (
            im.name != src.name
            or dims[im.camera_id]
            != (rec.cameras[im.camera_id].width, rec.cameras[im.camera_id].height)
        ):
            raise ValueError(f"Prepared COLMAP names or dimensions differ at {src}")
        im.name = src.name
        views.append({"name": src.name, "sha256": sha256(src)})
    if len(views) < 10 or len({v["name"] for v in views}) != len(views):
        raise ValueError("Invalid registered image set")
    views.sort(key=lambda v: v["name"])
    manifest = {
        "scene": scene,
        "views": views,
        "folder": folder,
        "colmap": {f.name: sha256(f) for f in sorted(sparse.glob("*.bin"))},
    }
    if not {"images.bin", "cameras.bin", "points3D.bin"} <= manifest["colmap"].keys():
        raise ValueError(f"Missing COLMAP binaries at {sparse}")
    inputs = root / "inputs"
    target = inputs / scene
    inputs.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with TemporaryDirectory(dir=inputs) as tmp:
            stage = Path(tmp) / scene
            (stage / "images").mkdir(parents=True)
            dest = stage / "sparse/0"
            dest.mkdir(parents=True)
            for view in views:
                src = images / view["name"]
                try:
                    os.link(src, stage / "images" / src.name)
                except OSError:
                    shutil.copyfile(src, stage / "images" / src.name)
            if folder == "images":
                # Keep the prepared reconstruction byte-for-byte, including point order.
                for name in manifest["colmap"]:
                    shutil.copyfile(sparse / name, dest / name)
            else:
                for cid, (width, height) in dims.items():
                    rec.cameras[cid].rescale(width, height)
                rec.write(str(dest))
            write_json(stage / "source.json", manifest)
            stage.rename(target)
    if read_json(target / "source.json") != manifest:
        raise ValueError(f"Dataset changed at {scene}. Use a new output.")
    for v in views:
        if sha256(target / "images" / v["name"]) != v["sha256"]:
            raise ValueError(f"Cached image changed at {scene}")
    manifest["prepared"] = {f.name: sha256(f) for f in sorted((target / "sparse/0").glob("*.bin"))}
    path = inputs / "datasets" / f"{scene}.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError(f"Prepared model changed at {scene}")
    write_json(path, manifest)
    print(f"{scene}: {len(views)} registered images from {images}", flush=True)
    return {"data": str(target), "config": str(CONFIG), "manifest": sha256(path)}


def sources():
    files = [
        CONFIG,
        *REPO.glob("scripts/a07*.py"),
        *REPO.glob("scripts/probe_a07*.py"),
        REPO / "scripts/a05_mip360_worker.py",
        REPO / "scripts/run_a05_mip360.py",
        *REPO.glob("examples/*.py"),
        *REPO.glob("examples/datasets/*.py"),
    ]
    files.extend(
        f
        for f in (REPO / "gsplat").rglob("*")
        if f.suffix in {".py", ".cpp", ".cu", ".cuh", ".h"} and "third_party" not in f.parts
    )
    return {
        f.relative_to(REPO).as_posix(): hashlib.sha256(
            f.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for f in sorted(files)
    }


def register(root, data, scenes, devices):
    requested = scenes or [s for s in ORDER if locate(data, s)[0].is_dir()]
    if not requested or len(set(requested)) != len(requested):
        raise ValueError(f"No Mip-NeRF 360 scenes or duplicate names in {data}")
    if not scenes:
        print("Absent scenes:", [s for s in ORDER if s not in requested], flush=True)
    jobs = {}
    for i, scene in enumerate(requested):
        jobs[scene] = {**prepare(root, data, scene), "device": devices[i % len(devices)]}
    return {
        "jobs": jobs,
        "sources": sources(),
        "contrasts": CONTRAST,
        "seed": 42,
        "criterion": "clipped EMA must beat both A0 planes on PSNR, SSIM, VGG and reach 2x per scene",
    }
