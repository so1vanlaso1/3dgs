"""Run the Bonsai CounterfactualGS Stage 2 pilot and export an evidence ZIP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback
import zipfile

import torch


REPO = Path(__file__).resolve().parents[1]
SEED = 42
SCALES = (1, 16, 64)
TOLERANCES = {
    "loss_max_abs": 1e-4,
    "render_rmse": 5e-4,
    "render_max_abs": 2e-2,
    "distortion_max_abs": 1e-4,
    "state_scaled_rmse": 1e-3,
    "state_rms_floor": 1e-6,
}


@dataclass(frozen=True)
class Protocol:
    updates: int = 7000
    height: int = 480
    cap: int = 250_000
    refine_start: int = 500
    refine_stop: int = 6000
    refine_every: int = 100
    reset_every: int = 3000
    score_every: int = 10
    absgrad_threshold: float = 0.0008
    event_first: int = 600
    event_last: int = 5800
    minimum_slots: int = 64
    horizons: tuple = (0, 10, 25, 50, 100)
    keep_restores: int = 3
    sh_interval: int = 1000
    smoke: bool = False


def command(*args):
    return subprocess.check_output(args, cwd=REPO, text=True, errors="replace").strip()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_row(path, data):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")


def save_state(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def tensor_sha(tensors):
    digest = hashlib.sha256()
    for key, tensor in sorted(tensors.items()):
        digest.update(str((key, tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def metrics_number(value):
    return value if math.isfinite(value) else None


def environment(require_a6000):
    import importlib.metadata as versions

    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    inventory = command("nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.used",
                        "--format=csv").splitlines()
    if require_a6000 and ("RTX A6000" not in props.name or (props.major, props.minor) != (8, 6)):
        raise RuntimeError(f"Expected an Ampere RTX A6000 on cuda:0, found {props.name}")
    return {
        "python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "device": props.name, "device_uuid": str(getattr(props, "uuid", "")),
        "compute_capability": [props.major, props.minor],
        "free_bytes_at_start": free, "total_gpu_bytes": total, "nvidia_smi": inventory,
        "precision": "FP32 parameters, rasterization and fused Adam. TF32 disabled.",
        "torch_config": torch.__config__.show(), "cudnn": torch.backends.cudnn.version(),
        "environment": {key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "TORCH_EXTENSIONS_DIR",
            "MAX_JOBS", "NUM_CHANNELS", "CUBLAS_WORKSPACE_CONFIG", "GSPLAT_ORDERED_RASTER_BACKWARD")},
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "packages": {package: versions.version(package) for package in (
            "numpy", "pycolmap", "Pillow", "imageio", "scikit-learn", "scipy", "piexif")},
    }


def ensure_dependencies(pilot):
    import importlib

    required = {
        "cv2": "opencv-python-headless", "imageio": "imageio", "jaxtyping": "jaxtyping",
        "matplotlib": "matplotlib", "ninja": "ninja", "numpy": "numpy>=2,<3", "nvtx": "nvtx",
        "piexif": "piexif", "PIL": "Pillow", "pycolmap": "pycolmap>=3.10",
        "requests": "requests", "rich": "rich>=12", "scipy": "scipy",
        "sklearn": "scikit-learn", "tqdm": "tqdm",
    }
    missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
    if missing:
        print("Installing missing Stage 2 Python dependencies into the active environment", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
        importlib.invalidate_caches()
    if pilot and importlib.util.find_spec("fused_ssim") is None:
        print("Installing the repository's pinned fused SSIM CUDA extension", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "setuptools", "wheel"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation",
                        "git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38"],
                       check=True)
        importlib.invalidate_caches()


@contextmanager
def sample_gpu(root, device_uuid):
    with (root / "gpu_samples.csv").open("w", encoding="utf-8") as log:
        fields = "timestamp,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw"
        args = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv", "-l", "2"]
        if device_uuid:
            args.append(f"--id=GPU-{device_uuid.removeprefix('GPU-')}")
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            yield
        finally:
            process.terminate()
            process.wait()


def prepare_inputs(source, proto, root, settings, *, audit_exposure=True):
    if not (source / "dataset_manifest.json").is_file():
        raise FileNotFoundError(f"Expected a prepared Bonsai dataset at {source}")
    description = json.loads((source / "dataset_manifest.json").read_text(encoding="utf-8"))
    if description.get("scene") != "bonsai":
        raise ValueError(f"Expected Bonsai, got {description.get('scene')}")
    parser = Parser(str(source), factor=1, normalize=True, test_every=8)
    dataset = Dataset(parser)
    names = [str(name) for name in parser.image_names]
    indices = list(range(len(names)))
    if names != sorted(set(names)) or len(names) != 292:
        raise ValueError("Expected 292 unique filename-sorted registered Bonsai cameras")
    if any(Path(path).name != name or path != str(source / "images" / name)
           for name, path in zip(names, parser.image_paths)):
        raise ValueError("Bonsai COLMAP names and prepared RGB filenames do not match")
    sealed = indices[::8]
    original = [index for index in indices if index not in sealed]
    validation = original[4::8]
    optimization = [index for index in original if index not in validation]
    if (len(sealed), len(original), len(validation)) != (37, 255, 32):
        raise ValueError("Unexpected Bonsai split counts")
    if proto.smoke:
        optimization = optimization[::18][:12]
        validation = validation[::8][:4]
        original = sorted(optimization + validation)
    dataset.indices = np.array(original)

    def decode(item):
        index, image = original[item], dataset._load_image(item)
        camera = parser.camera_ids[index]
        height, width = image.shape[:2]
        height_out = min(proto.height, height)
        width_out = round(width * height_out / height)
        K = np.diag([width_out / width, height_out / height, 1.0]) @ parser.Ks_dict[camera]
        mask = parser.mask_dict[camera]
        if (height_out, width_out) != (height, width):
            image = cv2.resize(image, (width_out, height_out), interpolation=cv2.INTER_AREA)
            if mask is not None:
                mask = cv2.resize(mask.astype("uint8"), (width_out, height_out),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
        if image.dtype != np.uint8 or image.shape != (height_out, width_out, 3):
            raise ValueError(f"Expected uint8 RGB for {names[index]}")
        return index, (np.ascontiguousarray(image), K.astype("float32"),
                       parser.camtoworlds[index].astype("float32"), mask)

    print("Freezing cameras and decoding the original training views", flush=True)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        decoded = dict(pool.map(decode, range(len(original))))
        file_hashes = list(pool.map(sha, map(Path, parser.image_paths)))
    split = {index: "official_test_sealed" for index in sealed}
    split.update(dict.fromkeys(optimization, "optimization"))
    split.update(dict.fromkeys(validation, "structural_validation"))
    if audit_exposure:
        exposures = exposure_audit(source, names, decoded, split, fetch_remote=not proto.smoke)
        write_json(root / "exposure_audit.json", exposures)
    rows, views = [], {}
    for index, name in enumerate(names):
        camera = parser.camera_ids[index]
        row = {
            "index": index, "name": name, "colmap_camera_id": int(camera),
            "role": split.get(index, "smoke_unused"),
            "source_rgb_sha256": file_hashes[index],
            "normalized_camtoworld": parser.camtoworlds[index].tolist(),
            "undistorted_source_K": parser.Ks_dict[camera].tolist(),
        }
        if index in decoded:
            image, K, c2w, mask = decoded[index]
            image = torch.from_numpy(image)
            row.update(height=image.shape[0], width=image.shape[1], K=K.tolist(),
                       prepared_rgb_sha256=tensor_sha({"image": image}),
                       mask_sha256=tensor_sha({"mask": torch.from_numpy(mask)}) if mask is not None else None)
            views[index] = (
                image.cuda()[None],
                torch.linalg.inv_ex(torch.from_numpy(c2w).cuda()[None]).inverse,
                torch.from_numpy(K).cuda()[None],
                torch.from_numpy(mask).cuda()[None] if mask is not None else None,
            )
        rows.append(row)
    write_json(root / "cameras.json", rows)
    write_json(root / "splits.json", {
        "protocol": "Filename-sorted registered cameras; every eighth from index 0 is sealed. "
                    "Reserve every eighth from index 4 of the remaining training cameras.",
        "official_test": sealed, "original_training": original,
        "optimization": optimization, "structural_validation": validation,
        "shared_initializer": "Official COLMAP points and camera normalization use the full reconstruction.",
        "test_used_for_optimization_or_render_scoring": False,
    })
    manifest_files = [source / "dataset_manifest.json", *(source / "sparse" / "0").glob("*")]
    settings["inputs"] = {
        "dataset": description, "cache_bytes": sum(t.numel() * t.element_size()
            for view in views.values() for t in view if t is not None),
        "files_sha256": {str(path.relative_to(source)): sha(path) for path in sorted(manifest_files) if path.is_file()},
        "cameras_sha256": sha(root / "cameras.json"), "split_sha256": sha(root / "splits.json"),
        "exposure_audit_sha256": sha(root / "exposure_audit.json") if audit_exposure else None,
    }
    return parser, views, original, optimization, validation


def exposure_audit(source, names, decoded, split, fetch_remote):
    from PIL import Image

    def exif_fields(image):
        fields = image.getexif()
        photo = fields.get_ifd(34665)
        values = {}
        for tag, key in ((33434, "seconds"), (33437, "f_number"), (34855, "iso")):
            value = photo.get(tag, fields.get(tag))
            if value is not None:
                numeric = float(value)
                if math.isfinite(numeric) and numeric > 0:
                    values[key] = numeric
        return values

    rows = []
    for index, name in enumerate(names):
        original = source / "source" / "images" / name
        path = original if original.is_file() else source / "images" / name
        with Image.open(path) as image:
            fields = exif_fields(image)
        row = {"index": index, "name": name, "role": split.get(index, "smoke_unused"),
               "exif": fields, "exif_source": str(path.relative_to(source)) if fields else None}
        if index in decoded:
            image, _, _, mask = decoded[index]
            pixels = image.reshape(-1, 3) if mask is None else image[mask]
            luma = pixels[:, 0] * .2126 + pixels[:, 1] * .7152 + pixels[:, 2] * .0722
            row["rgb_audit"] = {"mean_luma_8bit": float(luma.mean()),
                                "dark_fraction_le_5": float(np.mean(luma <= 5)),
                                "bright_fraction_ge_250": float(np.mean(luma >= 250))}
        rows.append(row)
    missing = [row for row in rows if len(row["exif"]) < 3]
    archive_lookup = {"requested": 0, "jpeg_headers_read": 0, "error": None}
    if missing and fetch_remote:
        archive_lookup["requested"] = len(missing)
        print(f"Looking up original JPEG exposure metadata for {len(missing)} cameras", flush=True)
        try:
            source_exifs = official_exif([row["name"] for row in missing], exif_fields)
            archive_lookup["jpeg_headers_read"] = len(source_exifs)
            for row in missing:
                fields = source_exifs.get(row["name"], {})
                row["original_archive_header_read"] = row["name"] in source_exifs
                if len(fields) > len(row["exif"]):
                    row.update(exif=fields, exif_source="official archive bonsai/images/" + row["name"])
        except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile, requests.RequestException) as exc:
            print(f"Original JPEG exposure lookup incomplete: {exc}", flush=True)
            archive_lookup["error"] = str(exc)
    for row in rows:
        data = row["exif"]
        row["log2_relative_exposure"] = (
            math.log2(data["seconds"] * data["iso"] / data["f_number"] ** 2)
            if len(data) == 3 else None
        )
    role_summary = {}
    for role in sorted(set(split.values())):
        group = [row for row in rows if row["role"] == role]
        luma = [row["rgb_audit"]["mean_luma_8bit"] for row in group if "rgb_audit" in row]
        exif_values = [row["log2_relative_exposure"] for row in group if row["log2_relative_exposure"] is not None]
        role_summary[role] = {
            "view_count": len(group), "complete_exif_count": len(exif_values),
            "exif_log2_relative_exposure_p10_p50_p90": np.percentile(exif_values, [10, 50, 90]).tolist() if exif_values else None,
            "render_input_mean_luma_p10_p50_p90": np.percentile(luma, [10, 50, 90]).tolist() if luma else None,
        }
    return {"applied_to_training": False, "original_archive_lookup": archive_lookup, "by_role": role_summary,
            "sealed_rgb_statistics_computed": False, "views": rows}


def official_exif(names, extract):
    """Fetch the beginning of original JPEGs by ZIP entry offset, keeping RGB sealed."""
    import importlib
    import io
    import struct
    import zlib
    from PIL import Image

    downloader = importlib.import_module("download-room-small")
    with downloader.RemoteZip(downloader.URL) as remote, zipfile.ZipFile(remote) as archive:
        entries = [archive.getinfo("bonsai/images/" + name) for name in names]

    def fetch(entry):
        first = entry.header_offset
        # The EXIF APP1 JPEG segment has a 16-bit length. Allow extra headroom.
        last = min(remote.size - 1, first + 262_143)
        try:
            response = requests.get(downloader.URL, headers={"Range": f"bytes={first}-{last}"},
                                    timeout=30, stream=True)
            with response:
                if (response.status_code != 206 or response.headers.get("Content-Range") !=
                    f"bytes {first}-{last}/{remote.size}"):
                    return entry.filename, None
                data = response.content
            if data[:4] != b"PK\x03\x04":
                return entry.filename, None
            name_bytes, extra_bytes = struct.unpack_from("<HH", data, 26)
            payload = data[30 + name_bytes + extra_bytes:][:entry.compress_size]
            if entry.compress_type == zipfile.ZIP_DEFLATED:
                payload = zlib.decompressobj(-15).decompress(payload, 262_144)
            elif entry.compress_type != zipfile.ZIP_STORED:
                return entry.filename, None
            with Image.open(io.BytesIO(payload)) as image:
                return entry.filename, extract(image)
        except (OSError, ValueError, ZeroDivisionError, struct.error, zlib.error, requests.RequestException):
            return entry.filename, None

    with ThreadPoolExecutor(max_workers=8) as pool:
        return {Path(name).name: fields for name, fields in pool.map(fetch, entries) if fields is not None}


def camera_orders(original, optimization, steps):
    randomizer = random.Random(SEED + 104729)
    full, reserved = [], []
    use_for_optimization = set(optimization)
    while len(reserved) < steps:
        order = randomizer.sample(original, k=len(original))
        full.extend(order)
        reserved.extend(index for index in order if index in use_for_optimization)
    return {"all": full[:steps], "reserved": reserved[:steps]}


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def capture_rng():
    name, keys, pos, has_gauss, spare = np.random.get_state()
    return {"python": random.getstate(), "numpy": (name, torch.from_numpy(keys.astype("int64")),
                                                   pos, has_gauss, spare),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state()}


def set_rng(state):
    random.setstate(state["python"])
    name, keys, pos, has_gauss, spare = state["numpy"]
    np.random.set_state((name, keys.numpy().astype("uint32"), pos, has_gauss, spare))
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"])


def strategy_for(proto, a05):
    schedule = dict(refine_start_iter=proto.refine_start, refine_stop_iter=proto.refine_stop,
                    refine_every=proto.refine_every, reset_every=proto.reset_every)
    if a05:
        return BudgetStrategy(
            **schedule, cap_max=proto.cap, absgrad=True, grow_grad2d=proto.absgrad_threshold,
            score_every=proto.score_every, error_weight=1.0, edge_weight=0.25,
            split_mode="long_axis", clone_policy="split", split_distance=0.45,
            opacity_reduction=0.6,
        )
    return DefaultStrategy(**schedule)


class Lineage:
    """Mirror the native edit callbacks in parameter row order."""

    def __init__(self, run):
        self.run = run
        n = len(run.splats["means"])
        self.ids = torch.arange(n, device="cuda")
        self.parents = torch.full_like(self.ids, -1)
        self.next_id = n

    def children(self, parents):
        start = self.next_id
        self.next_id += len(parents)
        return torch.arange(start, self.next_id, device="cuda")

    def on_growth_selection(self, step, target, candidates, score, duplicate_mask, split_mask):
        self.run.on_growth_selection(step, target, candidates, score, duplicate_mask, split_mask)

    def record(self, action, **arrays):
        row = dict(step=self.run.step, action=action, count=len(self.ids))
        if arrays:
            name = f"{self.run.step:05d}_{action}.npz"
            np.savez_compressed(self.run.path / name, **{key: value.cpu().numpy() for key, value in arrays.items()})
            row["ids_file"] = name
        append_row(self.run.path / "actions.jsonl", row)

    def on_duplicate(self, selected):
        parents = self.ids[selected]
        children = self.children(parents)
        self.ids = torch.cat((self.ids, children))
        self.parents = torch.cat((self.parents, parents))
        self.record("clone", child=children, parent=parents)

    def on_split(self, selected, remaining):
        parents = self.ids[selected].repeat(2)
        children = self.children(parents)
        self.ids = torch.cat((self.ids[remaining], children))
        self.parents = torch.cat((self.parents[remaining], parents))
        self.record("split", child=children, parent=parents)

    def on_remove(self, mask):
        removed = self.ids[mask]
        self.ids, self.parents = self.ids[~mask], self.parents[~mask]
        self.record("prune", removed=removed)


class Run:
    def __init__(self, path, proto, initial, optimizer_specs, views, order, scale, a05, identity):
        self.path = path
        path.mkdir()
        self.proto, self.views, self.order = proto, views, order
        self.a05, self.identity = a05, identity
        self.optimizer_specs = optimizer_specs
        self.strategy = strategy_for(proto, a05)
        self.state = self.strategy.initialize_state(scene_scale=scale)
        self.build_optimizers(initial)
        self.lineage = Lineage(self)
        self.step = -1
        self.fork = None
        self.capture_fork = False
        self.projection_stats = None

    def build_optimizers(self, weights):
        self.splats = torch.nn.ParameterDict({name: torch.nn.Parameter(value.to("cuda", copy=True))
                                              for name, value in weights.items()})
        self.optimizers = {
            name: torch.optim.Adam(
                [{"params": self.splats[name], "lr": lr, "name": name}], **defaults,
            )
            for name, (lr, defaults) in self.optimizer_specs.items()
        }
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizers["means"], gamma=0.01 ** (1 / self.proto.updates))
        self.strategy.check_sanity(self.splats, self.optimizers)

    def sh(self):
        return min(3, max(0, self.step) // self.proto.sh_interval)

    def lr(self):
        return {name: optimizer.param_groups[0]["lr"] for name, optimizer in self.optimizers.items()}

    def render(self, index, training=False):
        image, viewmat, K, _ = self.views[index]
        return rasterization(
            means=self.splats["means"], quats=self.splats["quats"],
            scales=self.splats["scales"].exp(), opacities=self.splats["opacities"].sigmoid(),
            colors=torch.cat((self.splats["sh0"], self.splats["shN"]), dim=1),
            viewmats=viewmat, Ks=K, width=image.shape[2], height=image.shape[1],
            near_plane=0.01, far_plane=1e10, packed=True, sh_degree=self.sh(),
            absgrad=self.a05 and training, rasterize_mode="classic",
        )

    def update(self, frozen=False):
        self.step += 1
        index = self.order[self.step]
        image, _, _, mask = self.views[index]
        pixels = image.float() / 255
        colors, _, info = self.render(index, training=True)
        self.strategy.step_pre_backward(self.splats, self.optimizers, self.state, self.step, info)
        if self.a05:
            self.strategy.observe_image(self.splats, self.state, self.step, info, colors, pixels, mask)
        if mask is not None:
            l1 = l1_loss(colors[mask], pixels[mask]).mean()
            colors, pixels = colors * mask[..., None], pixels * mask[..., None]
        else:
            l1 = l1_loss(colors, pixels).mean()
        dssim = ssim_loss(colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2))
        loss = torch.lerp(l1, dssim, .2)
        loss.backward()
        for optimizer in self.optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        self.projection_stats = {
            "projected_splats": len(info["gaussian_ids"]),
            "gaussian_tile_intersections": info["flatten_ids"].numel(),
        }
        if frozen:
            if self.step < self.strategy.refine_stop_iter:
                self.strategy._update_state(self.splats, self.state, info, packed=True)
        else:
            self.strategy.step_post_backward(
                self.splats, self.optimizers, self.state, self.step, info, packed=True, scene=self.lineage)
            if 0 < self.step < self.strategy.refine_stop_iter and self.step % self.strategy.reset_every == 0:
                self.lineage.record("opacity_reset")
        return loss.detach()

    def on_growth_selection(self, step, target, candidates, score, duplicate_mask, split_mask):
        before = len(self.splats["means"])
        slots = max(0, target - before)
        in_window = self.proto.event_first <= step <= self.proto.event_last
        qualifies = (in_window and step % self.proto.reset_every != 0
                     and len(candidates) > slots >= self.proto.minimum_slots)
        row = {"step": step, "before": before, "target": target, "slots": slots,
               "eligible": len(candidates), "strictly_binding": len(candidates) > slots,
               "in_window": in_window, "qualifies": qualifies}
        append_row(self.path / "event_search.jsonl", row)
        fallback = step == self.proto.event_last
        if not self.capture_fork or self.fork is not None or not (qualifies or fallback):
            return
        if duplicate_mask.any().item() or int(split_mask.sum()) != min(len(candidates), slots):
            raise RuntimeError("The fork did not select its expected number of native LAS parents")
        rank_score = score[candidates] if score is not None else torch.zeros_like(candidates, dtype=torch.float32)
        ordered = rank_score.argsort(descending=True, stable=True)
        ranked = candidates[ordered]
        selected = ranked[split_mask[ranked]]
        self.fork = row
        self.save(self.path.parent / "fork_pre_refine.pt", "before_refinement")
        np.savez_compressed(self.path.parent / "fork_candidates.npz",
                            row=ranked.cpu().numpy(), ids=self.lineage.ids[ranked].cpu().numpy(),
                            parents=self.lineage.parents[ranked].cpu().numpy(),
                            score=rank_score[ordered].cpu().numpy(), native_selected=split_mask[ranked].cpu().numpy(),
                            visibility_count=self.state["count"][ranked].cpu().numpy(),
                            grad2d_sum=self.state["grad2d"][ranked].cpu().numpy(),
                            score_count=self.state["score_count"][ranked].cpu().numpy(),
                            error_mass=self.state["error_mass"][ranked].cpu().numpy(),
                            edge_mass=self.state["edge_mass"][ranked].cpu().numpy(),
                            region_parent_ids=self.lineage.ids[selected[:max(SCALES)]].cpu().numpy())
        write_json(self.path.parent / "fork_event.json", {
            **row, "selected": len(selected), "gaussian_tile_workload": self.projection_stats,
            "selection": "first qualifying binding event" if qualifies else "predeclared replay-only fallback",
            "native_score_evaluated": score is not None,
            "step_convention": "zero-based trainer step; optimizer update step + 1 already applied",
            "region_rank_ties": "stable candidate row order within actually selected native parents",
        })
        print(f"Fork at step {step}: {len(candidates)} eligible, {slots} slots, qualifying={qualifies}", flush=True)

    def telemetry(self):
        params = self.splats.values()
        parameter_bytes = sum(t.numel() * t.element_size() for t in params)
        adam_bytes = sum(t.numel() * t.element_size() for optimizer in self.optimizers.values()
                         for t in optimizer.state.get(optimizer.param_groups[0]["params"][0], {}).values()
                         if isinstance(t, torch.Tensor))
        return {"step": self.step, "updates": self.step + 1, "camera": self.order[self.step],
                "sh_degree": self.sh(), "count": len(self.splats["means"]),
                "learning_rates": self.lr(), "parameter_bytes": parameter_bytes, "adam_bytes": adam_bytes,
                **(self.projection_stats or {})}

    def save(self, path, phase):
        if len(self.lineage.ids) != len(self.splats["means"]) or any(
            parameter.grad is not None for parameter in self.splats.values()
        ):
            raise RuntimeError("Invalid checkpoint boundary")
        save_state(path, {
            "format": 1, "identity": self.identity, "protocol": asdict(self.proto),
            "step": self.step, "phase": phase, "next_update_step": self.step + 1,
            "sh_degree": self.sh(), "next_sh_degree": min(3, (self.step + 1) // self.proto.sh_interval),
            "camera_order": self.order, "camera_cursor": self.step + 1,
            "splats": self.splats.state_dict(),
            "adam": {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
            "scheduler": self.scheduler.state_dict(), "strategy_settings": asdict(self.strategy),
            "strategy_state": self.state, "rng": capture_rng(), "auxiliary_training_state": {},
            "ids": self.lineage.ids, "parents": self.lineage.parents, "next_id": self.lineage.next_id,
        })

    def restore(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["format"] != 1 or saved["identity"] != self.identity or
            saved["camera_order"] != self.order or saved["protocol"] != asdict(self.proto) or
            saved["strategy_settings"] != asdict(self.strategy) or
            saved["step"] + 1 != saved["camera_cursor"] or
            saved["next_update_step"] != saved["camera_cursor"] or
            saved["auxiliary_training_state"]):
            raise ValueError("Checkpoint does not match the frozen run protocol")
        self.step = saved["step"]
        if saved["sh_degree"] != self.sh() or saved["next_sh_degree"] != min(3, (self.step + 1) // self.proto.sh_interval):
            raise ValueError("Checkpoint SH schedule does not match")
        self.build_optimizers(saved["splats"])
        for name, state in saved["adam"].items():
            self.optimizers[name].load_state_dict(state)
        self.scheduler.load_state_dict(saved["scheduler"])
        self.state = {name: value.cuda() if isinstance(value, torch.Tensor) else value
                      for name, value in saved["strategy_state"].items()}
        self.lineage.ids = saved["ids"].cuda()
        self.lineage.parents = saved["parents"].cuda()
        self.lineage.next_id = saved["next_id"]
        set_rng(saved["rng"])
        return saved["phase"]

    def replay_fork(self):
        # The optimizer and statistics for this camera already ran before the checkpoint.
        self.strategy._apply_refinement(self.splats, self.optimizers, self.state, self.step, scene=self.lineage)

    def compare_tensors(self):
        tensors = dict(self.splats.state_dict())
        tensors.update(ids=self.lineage.ids, parents=self.lineage.parents)
        for name, optimizer in self.optimizers.items():
            parameter = optimizer.param_groups[0]["params"][0]
            tensors.update({f"adam.{name}.{key}": value for key, value in optimizer.state[parameter].items()})
        tensors.update({f"strategy.{name}": value for name, value in self.state.items()
                        if isinstance(value, torch.Tensor)})
        return tensors


@torch.no_grad()
def freeze_regions(run, validation, root):
    with np.load(root / "fork_candidates.npz") as candidates:
        parent_ids = candidates["region_parent_ids"]
        selected_rows = candidates["row"][candidates["native_selected"]][:max(SCALES)]
    maps, report, output = {}, [], {}
    for index in validation:
        colors, _, info = run.render(index)
        height, width = colors.shape[1:3]
        _, _, _, mask = run.views[index]
        valid = mask[0].cpu().numpy() if mask is not None else np.ones((height, width), dtype=bool)
        rows = info["gaussian_ids"].cpu().numpy()
        positions = {int(row): i for i, row in enumerate(rows)}
        means = info["means2d"].cpu().numpy()
        radii = info["radii"].cpu().numpy()
        conics = info["conics"].cpu().numpy()
        footprints = {}
        union = np.zeros((height, width), dtype=bool)
        for ordinal, row in enumerate(selected_rows):
            if row in positions:
                slot = positions[row]
                x, y = means[slot]
                rx, ry = np.broadcast_to(radii[slot], (2,))
                x0, x1 = max(0, math.floor(x - rx)), min(width, math.ceil(x + rx))
                y0, y1 = max(0, math.floor(y - ry)), min(height, math.ceil(y + ry))
                if x1 > x0 and y1 > y0:
                    dy, dx = np.ogrid[y0:y1, x0:x1]
                    dx, dy = dx + 0.5 - x, dy + 0.5 - y
                    a, b, c = conics[slot]
                    union[y0:y1, x0:x1] |= a * dx**2 + 2 * b * dx * dy + c * dy**2 <= 9
            if ordinal + 1 in SCALES:
                footprints[ordinal + 1] = union & valid
        shuffled = np.random.default_rng(SEED + index).permutation(np.flatnonzero(valid))
        maps[index] = {}
        for scale, affected in footprints.items():
            unrelated_order = shuffled[~affected.flat[shuffled]]
            unrelated = np.zeros_like(affected)
            unrelated.flat[unrelated_order[:int(affected.sum())]] = True
            for kind, region in (("affected", affected), ("unrelated", unrelated)):
                region_name = f"{kind}_{scale}"
                px = int(region.sum())
                report.append({"camera": index, "region": region_name, "pixels": px})
                output[f"{index}_{region_name}"] = region
                if px:
                    maps[index][region_name] = torch.from_numpy(region).cuda()
    np.savez_compressed(root / "regions.npz", **output)
    write_json(root / "regions.json", {
        "rule": "Union of native-selected pre-edit projected 3-sigma Gaussian ellipses within rasterizer bounds. "
                "For each scale, unrelated pixels come from outside that fixed union and are clipped to available valid pixels.",
        "parent_ids": parent_ids.tolist(), "rows": report,
        "supported_affected_scales": [
            scale for scale in SCALES if any(r["region"] == f"affected_{scale}" and r["pixels"] for r in report)],
        "supported_unrelated_scales": [
            scale for scale in SCALES if any(r["region"] == f"unrelated_{scale}" and r["pixels"] for r in report)],
    })
    return maps


@torch.no_grad()
def evaluate(run, validation, regions=None, capture=False, previews=None):
    from PIL import Image

    rows, renders, values = [], {}, []
    for index in validation:
        colors, _, _ = run.render(index)
        image, _, _, mask = run.views[index]
        colors = colors[0].clamp(0, 1)
        target = image[0].float() / 255
        squared = (colors - target).square().mean(-1)
        masks = {"full": mask[0] if mask is not None else None}
        masks.update((regions or {}).get(index, {}))
        for region, keep in masks.items():
            selected = squared if keep is None else squared[keep]
            if selected.numel():
                values.append(selected.mean())
                rows.append({"camera": index, "region": region, "pixels": selected.numel()})
        if capture:
            renders[index] = colors.cpu()
        if previews is not None and index in validation[:3]:
            pair = torch.cat((target, colors), dim=1)
            Image.fromarray((255 * pair).round().byte().cpu().numpy()).save(previews / f"{index:03}.png")
    for row, value in zip(rows, torch.stack(values).cpu().tolist()):
        row["mse"] = metrics_number(value)
        row["psnr_db"] = -10 * math.log10(max(value, 1e-12)) if row["mse"] is not None else None
    return rows, renders


def training_summary(run, path, validation, started, losses, telemetry):
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    telemetry = [{**row, "loss": metrics_number(float(loss))} for row, loss in zip(telemetry, torch.stack(losses).cpu())]
    write_json(path / "training_trace.json", telemetry)
    if any(row["loss"] is None for row in telemetry):
        raise RuntimeError(f"Non-finite training loss in {path.name}")
    memory = gpu_peaks()
    tensors = run.compare_tensors()
    finite = all(torch.stack([value.isfinite().all() for value in tensors.values()]).cpu().tolist())
    if not finite:
        raise RuntimeError(f"Non-finite final state in {path.name}")
    run.save(path / "final_full_state.pt", "after_update")
    if run.a05:
        write_json(path / "growth_history.json", run.state["growth_history"])
    previews = path / "validation_previews"
    previews.mkdir()
    rows, _ = evaluate(run, validation, previews=previews)
    write_json(path / "validation.json", rows)
    if any(row["mse"] is None for row in rows):
        raise RuntimeError(f"Non-finite validation render in {path.name}")
    result = {
        **telemetry[-1], **memory, "training_wall_seconds": seconds,
        "updates_per_second_including_training_instrumentation": run.proto.updates / seconds,
        "validation_mean_psnr_db": float(np.mean([row["psnr_db"] for row in rows])),
        "validation_role": "in-sample (part of optimizer camera pool)" if "all" == run.identity["view_pool"]
                           else "reserved from camera sampling",
        "final_state_sha256": sha(path / "final_full_state.pt"),
    }
    write_json(path / "summary.json", result)
    return result


def gpu_peaks():
    return {"peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()}


def run_training(run, validation, pilot_snapshots):
    seed_all()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    losses, rows, golden = [], [], {}
    for _ in run.order:
        loss = run.update()
        losses.append(loss)
        rows.append(run.telemetry())
        if run.fork is not None:
            horizon = run.step - run.fork["step"]
            if horizon in run.proto.horizons:
                golden[horizon] = capture_reference(run, validation)
        if pilot_snapshots and (run.step + 1) in (500, 1000, 2000, 3000, 5000):
            run.save(run.path / f"post_{run.step + 1:04}.pt", "after_update")
        if run.step == 0 or (run.step + 1) % 500 == 0:
            print(f"{run.path.name}: {run.step + 1}/{run.proto.updates}, {len(run.lineage.ids):,} splats, "
                  f"loss={loss.item():.6f}", flush=True)
    return training_summary(run, run.path, validation, started, losses, rows), golden


def capture_reference(run, validation):
    metrics, renders = evaluate(run, validation, capture=True)
    return {
        "renders": renders, "distortion": metrics,
        "state": {key: value.detach().to("cpu", copy=True) for key, value in run.compare_tensors().items()},
        "history": [dict(row) for row in run.state["growth_history"]],
        "scheduler": run.scheduler.state_dict(),
        "next_id": run.lineage.next_id,
    }


def compare_renders(reference, replay):
    errors = []
    for index, colors in reference.items():
        diff = colors - replay[index]
        errors.append((float(diff.abs().max()), float(diff.square().mean())))
    return {"render_max_abs": metrics_number(max(error[0] for error in errors)),
            "render_rmse": metrics_number(math.sqrt(max(error[1] for error in errors)))}


def compare_state(run, golden):
    reference, current = golden["state"], run.compare_tensors()
    checks = {"shapes_equal": reference.keys() == current.keys() and all(
        reference[key].shape == value.shape for key, value in current.items() if key in reference)}
    checks["ids_equal"] = torch.equal(reference["ids"], run.lineage.ids.cpu())
    checks["parents_equal"] = torch.equal(reference["parents"], run.lineage.parents.cpu())
    checks["next_id_equal"] = golden["next_id"] == run.lineage.next_id
    checks["growth_history_equal"] = golden["history"] == run.state["growth_history"]
    checks["scheduler_equal"] = golden["scheduler"] == run.scheduler.state_dict()
    results = {}
    for key in sorted(current.keys() & reference.keys()):
        a, b = current[key], reference[key]
        if a.shape == b.shape and a.is_floating_point():
            b = b.to(a.device)
            diff = a - b
            scale = b.square().mean().sqrt().clamp_min(TOLERANCES["state_rms_floor"])
            error = torch.stack((diff.square().mean().sqrt() / scale, diff.abs().max(),
                                 a.isfinite().all() & b.isfinite().all())).cpu().tolist()
            results[key] = {"scaled_rmse": metrics_number(error[0]),
                            "max_abs": metrics_number(error[1]), "finite": bool(error[2])}
    checks["numeric_state_within_tolerance"] = bool(results) and all(
        row["finite"] and row["scaled_rmse"] is not None and
        row["scaled_rmse"] <= TOLERANCES["state_scaled_rmse"] for row in results.values())
    return {"checks": checks, "tensors": results}


def run_branch(run, fork_path, validation, regions, native, golden=None, *, horizons=None):
    phase = run.restore(fork_path)
    if phase != "before_refinement":
        raise ValueError(f"Expected before_refinement, found {phase}")
    start = run.step
    fixed_count = len(run.lineage.ids)
    original_ids, original_parents = run.lineage.ids, run.lineage.parents
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if native:
        run.replay_fork()
    horizons = run.proto.horizons if horizons is None else horizons
    rows, samples, metric_rows, losses, fixed_ids = [], [], [], [], []
    for horizon in range(max(horizons) + 1):
        if horizon:
            losses.append(run.update(frozen=not native))
        rows.append(run.telemetry())
        if horizon not in horizons:
            continue
        metrics, renders = evaluate(run, validation, regions, capture=native)
        metric_rows.extend({"horizon": horizon, **row} for row in metrics)
        if native:
            reference = golden[horizon]
            replay_full = [row["mse"] for row in metrics if row["region"] == "full"]
            reference_full = [row["mse"] for row in reference["distortion"]]
            differences = [abs(a - b) for a, b in zip(reference_full, replay_full)
                           if a is not None and b is not None]
            sample = {"horizon": horizon, **compare_renders(reference["renders"], renders),
                      "distortion_max_abs": max(differences, default=None)
                          if len(differences) == len(validation) else None,
                      **compare_state(run, reference)}
            sample["pass"] = all(sample["checks"].values()) and all(
                sample[key] is not None and sample[key] <= TOLERANCES[key]
                for key in ("render_max_abs", "render_rmse", "distortion_max_abs"))
            samples.append(sample)
        else:
            fixed_ids.append(torch.equal(run.lineage.ids, original_ids) and
                             torch.equal(run.lineage.parents, original_parents))
    torch.cuda.synchronize()
    timing = {"wall_seconds": time.perf_counter() - started, **gpu_peaks()}
    rows[0]["loss"] = None
    for row, loss in zip(rows[1:], torch.stack(losses).cpu().tolist()):
        row["loss"] = metrics_number(loss)
    write_json(run.path / "trace.json", rows)
    write_json(run.path / "distortion.json", metric_rows)
    valid = (all(row["loss"] is not None for row in rows[1:]) and
             all(row["mse"] is not None for row in metric_rows) and
             all(run.splats[key].isfinite().all().item() for key in run.splats))
    if not native:
        valid &= all(fixed_ids) and all(row["count"] == fixed_count for row in rows)
    return {"fork_step": start, "trace": rows, "samples": samples, "metrics": metric_rows,
            "valid": valid, **timing}


def keep_noise(branches):
    # Maximum across all pairings. Record both weighted pooled and worst view deltas.
    maps = [{(row["horizon"], row["region"], row["camera"]): row for row in branch["metrics"]}
            for branch in branches]
    groups = sorted({key[:2] for table in maps for key in table})
    output = []
    for horizon, region in groups:
        by_pair = []
        for i, j in combinations(range(len(maps)), 2):
            left = {key: row for key, row in maps[i].items() if key[:2] == (horizon, region)}
            right = {key: row for key, row in maps[j].items() if key[:2] == (horizon, region)}
            matching = (left.keys() == right.keys() and all(
                row["pixels"] == right[key]["pixels"] and row["mse"] is not None and right[key]["mse"] is not None
                for key, row in left.items()))
            if not matching or not left:
                continue
            deltas = [(row["mse"] - right[key]["mse"], row["pixels"]) for key, row in left.items()]
            pixels = sum(n for _, n in deltas)
            by_pair.append(dict(restores=[i + 1, j + 1], views=len(deltas), pixels=pixels,
                                pooled_mse_delta=abs(sum(v * n for v, n in deltas) / pixels),
                                worst_view_mse_delta=max(abs(v) for v, _ in deltas)))
        output.append({"horizon": horizon, "region": region, "pairs": by_pair,
                       "max_pooled_mse_delta": max((p["pooled_mse_delta"] for p in by_pair), default=None),
                       "max_view_mse_delta": max((p["worst_view_mse_delta"] for p in by_pair), default=None)})
    return output


def actions_in_window(path, first, last):
    history = path / "actions.jsonl"
    if not history.is_file():
        return []
    actions = []
    for line in history.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if first <= row["step"] <= last:
            if "ids_file" in row:
                with np.load(path / row.pop("ids_file")) as arrays:
                    row["ids"] = {key: hashlib.sha256(arrays[key].tobytes()).hexdigest() for key in arrays.files}
            actions.append(row)
    return actions


def report(root, proto, arms, fork, native, keep, region_report):
    trace = json.loads((root / "a05_reserved" / "training_trace.json").read_text(encoding="utf-8"))
    reference = trace[fork["step"]:fork["step"] + max(proto.horizons) + 1]
    replay = native["trace"]
    exact_keys = ("step", "camera", "count", "sh_degree", "learning_rates", "parameter_bytes", "adam_bytes")
    aligned = len(reference) == len(replay) and all(
        a[key] == b[key] for a, b in zip(reference, replay) for key in exact_keys)
    differences = [abs(a["loss"] - b["loss"]) for a, b in zip(reference[1:], replay[1:])
                   if a["loss"] is not None and b["loss"] is not None]
    max_loss = max(differences, default=None)
    loss_pass = len(differences) == max(proto.horizons) and max_loss <= TOLERANCES["loss_max_abs"]
    for branch in keep:
        branch["valid"] &= all(a["camera"] == b["camera"] and a["learning_rates"] == b["learning_rates"]
                               and a["sh_degree"] == b["sh_degree"] for a, b in zip(reference, branch["trace"]))
    noise = keep_noise(keep)
    keep_complete = all(branch["valid"] for branch in keep) and all(
        len(row["pairs"]) == math.comb(len(keep), 2) for row in noise)
    topology_match = actions_in_window(root / "a05_reserved", reference[0]["step"], reference[-1]["step"]) == (
        actions_in_window(root / "native_replay", reference[0]["step"], reference[-1]["step"]))
    replay_pass = (native["valid"] and aligned and loss_pass and topology_match and
                   all(row["pass"] for row in native["samples"]))
    region_ready = (region_report["supported_affected_scales"] == list(SCALES) and
                    region_report["supported_unrelated_scales"] == list(SCALES))
    stage_pass = replay_pass and keep_complete and region_ready and fork["qualifies"] and not proto.smoke
    summary = {
        "status": "smoke" if proto.smoke else ("pass" if stage_pass else "requires_review"),
        "stage2_exit_pass": stage_pass, "native_replay_pass": replay_pass,
        "keep_measurements_complete": keep_complete, "all_region_scales_covered": region_ready,
        "cf001a_binding_event_verified": fork["qualifies"] and not proto.smoke,
        "fork": fork, "tolerances": TOLERANCES, "native_trace_exact_fields_match": aligned,
        "native_actions_exact_match": topology_match,
        "native_loss_max_abs": max_loss, "native_loss_pass": loss_pass,
        "native_samples": native["samples"],
        "native_resources": {key: native[key] for key in ("wall_seconds", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes")},
        "keep_runs": [{key: branch[key] for key in ("valid", "wall_seconds",
                     "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes")} for branch in keep],
        "keep_noise": noise, "arms": arms,
    }
    write_json(root / "replay_report.json", summary)
    text = [
        "# Bonsai Stage 2 replay report", "",
        f"Stage 2 status **{summary['status']}**",
        f"Native replay through {max(proto.horizons)} updates **{'pass' if replay_pass else 'fail'}**",
        f"All {len(keep)} independent KEEP restores valid **{keep_complete}**",
        f"CF-001A binding event verified **{summary['cf001a_binding_event_verified']}**",
        f"Stage 2 exit criteria met **{stage_pass}**", "",
        f"Fork trainer step {fork['step']} had {fork['eligible']:,} eligible parents and {fork['slots']:,} growth slots.",
        "The native replay repeats the selected event and the subsequent native refinement schedule. "
        "KEEP skips the fork edits and pauses later topology changes and opacity resets for the measured branch.",
        "", "| Arm | Validation exposure | PSNR (dB) | Final Gaussians | Updates/s | Peak allocated GiB |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, values in arms.items():
        text.append(f"| {arm} | {values['validation_role']} | {values['validation_mean_psnr_db']:.4f} | "
                    f"{values['count']:,} | {values['updates_per_second_including_training_instrumentation']:.2f} | "
                    f"{values['peak_gpu_allocated_bytes'] / 1024**3:.2f} |")
    text.extend(("", "The benchmark test cameras were sealed from optimization and scoring. "
                 "The all-view arms saw the structural-validation RGB during training, so their structural PSNR "
                 "is an exposure diagnostic. The release-quality comparison awaits a sealed evaluation.",
                 "", "| Horizon | IDs equal | Count and schedule | Render RMSE (worst view) | Pass |",
                 "| ---: | --- | --- | ---: | --- |"))
    for row in native["samples"]:
        text.append(f"| {row['horizon']} | {row['checks']['ids_equal']} | {aligned} | "
                    f"{row['render_rmse']} | {row['pass']} |")
    text.extend(("", "KEEP noise is the maximum pairwise absolute MSE difference per fixed pixel region and horizon. "
                 "The JSON includes pixel-weighted pooled and worst-view differences, all pairings, and coverage.",
                 "", "| Horizon | Region | Pooled MSE noise | Worst-view MSE noise |",
                 "| ---: | --- | ---: | ---: |"))
    for row in noise:
        text.append(f"| {row['horizon']} | {row['region']} | {row['max_pooled_mse_delta']} | {row['max_view_mse_delta']} |")
    text.extend(("", "See `baseline_manifest.json`, `splits.json`, `exposure_audit.json`, "
                 "`fork_event.json`, `regions.json` and `artifact_sha256.json` for provenance and review.",
                 ""))
    (root / "replay_report.md").write_text("\n".join(text), encoding="utf-8")
    return summary


def configure_runtime(*, pilot):
    # Force the checkout's code to be imported even if another gsplat is installed.
    global Parser, Dataset, create_splats_with_optimizers, BudgetStrategy
    global DefaultStrategy, rasterization, ssim_loss, l1_loss, cv2, np, requests
    sys.path[:0] = [str(REPO), str(REPO / "examples")]
    if os.environ.get("GSPLAT_ORDERED_RASTER_BACKWARD") == "1":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch environment and a visible NVIDIA GPU are required")
    capability = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = ".".join(map(str, capability))
    os.environ.setdefault("NUM_CHANNELS", "3,4")
    cuda_home = Path("/usr/local") / f"cuda-{torch.version.cuda}"
    if not os.environ.get("CUDA_HOME") and cuda_home.is_dir():
        os.environ["CUDA_HOME"] = str(cuda_home)
        os.environ["PATH"] = str(cuda_home / "bin") + os.pathsep + os.environ["PATH"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    ensure_dependencies(pilot=pilot)
    import cv2
    import numpy as np
    import requests

    cv2.setNumThreads(1)
    hardware = environment(require_a6000=pilot)
    print(f"Stage 2 using {hardware['device']} with {hardware['free_bytes_at_start']/1024**3:.1f} GiB free", flush=True)
    if not (REPO / "gsplat/cuda/csrc/third_party/glm/glm/glm.hpp").is_file():
        subprocess.run(["git", "submodule", "update", "--init", "--",
                        "gsplat/cuda/csrc/third_party/glm"], cwd=REPO, check=True)
    from datasets.colmap import Dataset, Parser
    from gsplat.losses import l1_loss, ssim_loss
    from gsplat.rendering import rasterization
    from gsplat.strategy import BudgetStrategy, DefaultStrategy
    from splat_initialization import create_splats_with_optimizers
    return hardware


def study(args, root, proto):
    import importlib.util

    hardware = configure_runtime(pilot=not proto.smoke and not args.audit_only and not args.local)

    revision = command("git", "rev-parse", "HEAD")
    source_paths = [Path(name) for name in command("git", "ls-files", "gsplat", "examples").splitlines()]
    source_paths = sorted(set(source_paths + [Path("examples/splat_initialization.py"),
                                              Path("scripts/run_stage2_a6000.py"),
                                              Path("scripts/download-room-small.py")]))
    # CUDA source provenance includes files tracked in the checkout. Submodule revisions are separate.
    source_hashes = {path.as_posix(): sha(REPO / path) for path in source_paths
                     if (REPO / path).is_file()}
    settings = {
        "revision": revision, "source_git_status": command("git", "status", "--short", "--", "gsplat", "examples", "scripts"),
        "source_sha256": source_hashes,
        "glm_revision": command("git", "-C", str(REPO / "gsplat/cuda/csrc/third_party/glm"), "rev-parse", "HEAD"),
        "protocol": asdict(proto), "seed": SEED, "environment": hardware,
        "strides": {"benchmark_holdout": 8, "validation_stride": 8, "validation_offset": 4},
        "event_registration": {
            "bounds": "inclusive, zero-based trainer steps", "skip_opacity_reset_events": True,
            "qualifying_rule": "first event with eligible > available slots >= minimum_slots",
            "fallback_rule": "use the final registered event for replay only if no event qualifies",
        },
        "setup": {"batch_size": 1, "packed": True, "optimizer": "fused Adam",
                  "sh_degree": 3, "rasterize_mode": "classic", "near_plane": .01,
                  "far_plane": 1e10, "ssim_weight": .2, "background": "black",
                  "camera_pixels": "GPU-resident uint8, normalized to FP32 per update",
                  "exposure_pose_appearance_depth_surface_auxiliaries": "disabled",
                  "fused_ssim_available": importlib.util.find_spec("fused_ssim") is not None,
                  "sampler": "seeded shuffled epochs; reserved order filters the corresponding all-view epochs",
                  "resizing": "undistort at prepared resolution, then INTER_AREA to target height and rescale K",
                  "timing": "synchronized training loop with telemetry, native horizon probes, checkpoint I/O and first-use JIT if needed"},
        "a05_strategy": asdict(strategy_for(proto, True)),
        "adc_strategy": asdict(strategy_for(proto, False)),
        "replay_tolerances": TOLERANCES,
    }
    write_json(root / "baseline_manifest.json", settings)
    source = args.data_dir or REPO / "data/bonsai_factor4"
    if args.data_dir is None and not (source / "dataset_manifest.json").is_file():
        print("Preparing official Bonsai from the Mip-NeRF 360 archive", flush=True)
        subprocess.run([sys.executable, "-u", str(REPO / "scripts/download-room-small.py"),
                        "--scene", "bonsai", "--image-factor", "4", "--output-dir", str(source)],
                       cwd=REPO, check=True)
    parser, views, original, optimization, validation = prepare_inputs(
        source.resolve(), proto, root, settings, audit_exposure=args.reuse_audit is None
    )
    if args.reuse_audit is not None:
        audit_dir = args.reuse_audit.resolve()
        previous = json.loads((audit_dir / "baseline_manifest.json").read_text(encoding="utf-8"))["inputs"]
        audit = (audit_dir / "exposure_audit.json").read_bytes()
        if (any(previous[key] != settings["inputs"][key]
                for key in ("cameras_sha256", "split_sha256", "files_sha256")) or
                hashlib.sha256(audit).hexdigest() != previous["exposure_audit_sha256"]):
            raise ValueError("The prior exposure audit does not match the frozen inputs")
        if json.loads(audit)["original_archive_lookup"]["jpeg_headers_read"] != len(parser.image_names):
            raise ValueError("The prior exposure audit is missing original JPEG headers")
        (root / "exposure_audit.json").write_bytes(audit)
        settings["inputs"]["exposure_audit_sha256"] = previous["exposure_audit_sha256"]
        settings["inputs"]["exposure_audit_source"] = str(audit_dir)
        print(f"Reused the verified exposure audit from {audit_dir}", flush=True)
    if proto.smoke:
        subset = np.random.default_rng(SEED).choice(len(parser.points), 12_000, replace=False)
        parser.points, parser.points_rgb = parser.points[subset], parser.points_rgb[subset]
    seed_all()
    scene_scale = float(parser.scene_scale * 1.1)
    initial_gpu, initial_optimizers = create_splats_with_optimizers(parser, scene_scale=scene_scale, device="cuda")
    initial = {key: value.detach().cpu() for key, value in initial_gpu.items()}
    optimizer_specs = {name: (opt.param_groups[0]["lr"], dict(opt.defaults))
                       for name, opt in initial_optimizers.items()}
    settings["initializer"] = {"sha256": tensor_sha(initial), "count": len(initial["means"]),
                               "scene_scale": scene_scale,
                               "metadata": "Shared simple_trainer SfM initializer and optimizer settings",
                               "optimizers": {name: {"lr": lr, "defaults": defaults}
                                              for name, (lr, defaults) in optimizer_specs.items()}}
    if len(initial["means"]) > proto.cap:
        raise ValueError("Bonsai initializer exceeds the registered cap")
    for key, tensor in initial.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Bonsai initializer contains non-finite {key}")
    del initial_gpu, initial_optimizers
    order = camera_orders(original, optimization, proto.updates)
    write_json(root / "camera_orders.json", order)
    settings["camera_orders_sha256"] = sha(root / "camera_orders.json")
    write_json(root / "baseline_manifest.json", settings)
    seeds_path = root / "initial_splats.pt"
    save_state(seeds_path, initial)
    if args.audit_only:
        return {"status": "input_audit", "stage2_exit_pass": False}
    identity = {"initial_sha256": settings["initializer"]["sha256"],
                "cameras_sha256": settings["inputs"]["cameras_sha256"],
                "camera_orders_sha256": settings["camera_orders_sha256"]}

    def new_run(name, a05, pool):
        return Run(root / name, proto, initial, optimizer_specs, views, order[pool], scene_scale, a05,
                   {**identity, "view_pool": pool, "strategy": "a05" if a05 else "adc"})

    with sample_gpu(root, hardware["device_uuid"]):
        return conduct_runs(root, proto, validation, args.pilot_snapshots, new_run)


def conduct_runs(root, proto, validation, pilot_snapshots, new_run):
    arms = {}
    print("Starting the instrumented native A05-Abs arm", flush=True)
    run = new_run("a05_reserved", True, "reserved")
    run.capture_fork = True
    arms["a05_reserved"], golden = run_training(run, validation, pilot_snapshots)
    fork = run.fork
    run.lineage.run = None
    del run
    if fork is None or sorted(golden) != list(proto.horizons):
        raise RuntimeError("Missing native baseline fork or horizon snapshots")
    fork_path = root / "fork_pre_refine.pt"
    native_run = new_run("native_replay", True, "reserved")
    native_run.restore(fork_path)
    regions = freeze_regions(native_run, validation, root)
    region_report = json.loads((root / "regions.json").read_text(encoding="utf-8"))
    print(f"Restoring the native event and measuring the {max(proto.horizons)}-update replay window", flush=True)
    native = run_branch(native_run, fork_path, validation, regions, native=True, golden=golden)
    native_run.lineage.run = None
    del native_run, golden
    write_json(root / "native_replay" / "comparisons.json", native["samples"])
    keep = []
    for index in range(1, proto.keep_restores + 1):
        print(f"Restoring KEEP {index}/{proto.keep_restores}", flush=True)
        run = new_run(f"keep_{index}", True, "reserved")
        keep.append(run_branch(run, fork_path, validation, regions, native=False))
        run.lineage.run = None
        del run
    for name, a05, pool in (("a05_all", True, "all"), ("adc_reserved", False, "reserved"),
                            ("adc_all", False, "all")):
        print(f"Starting {name}", flush=True)
        run = new_run(name, a05, pool)
        arms[name], _ = run_training(run, validation, False)
        run.lineage.run = None
        del run
    return report(root, proto, arms, fork, native, keep, region_report)


def bundle(root):
    files = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix != ".tmp")
    write_json(root / "artifact_sha256.json", {
        path.relative_to(root).as_posix(): {"sha256": sha(path), "bytes": path.stat().st_size}
        for path in files})
    archive_path = Path(f"{root}.zip")
    temporary = Path(f"{archive_path}.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in files + [root / "artifact_sha256.json"]:
            archive.write(path, root.name + "/" + path.relative_to(root).as_posix())
    temporary.replace(archive_path)
    print(f"Exported {archive_path} ({archive_path.stat().st_size / 1024**2:.1f} MiB)", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, help="New result directory (default: results/stage2_bonsai_<UTC timestamp>)")
    cli.add_argument("--data-dir", type=Path, help="Prepared official Bonsai directory (default: download factor 4 as needed)")
    cli.add_argument("--pilot-snapshots", action="store_true", help="Save additional post-update A05 states")
    cli.add_argument("--gpu", help="CUDA device index or NVIDIA GPU UUID to expose to this job")
    cli.add_argument("--smoke", action="store_true", help="Short CUDA wiring test, never Stage 2 evidence")
    cli.add_argument("--audit-only", action="store_true", help="Export inputs and initializer without training")
    cli.add_argument("--local", action="store_true", help="Allow the full pilot on a local CUDA GPU")
    cli.add_argument("--ordered-backward", action="store_true", help="Use fixed-order raster gradient accumulation")
    cli.add_argument("--reuse-audit", type=Path, help="Reuse a complete exposure audit with matching input hashes")
    args = cli.parse_args()
    if args.ordered_backward:
        os.environ["GSPLAT_ORDERED_RASTER_BACKWARD"] = "1"
    if args.gpu:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = "smoke" if args.smoke else "pilot"
    root = (args.output or REPO / "results" / f"stage2_bonsai_{label}_{stamp}").resolve()
    if Path(f"{root}.zip").exists():
        raise FileExistsError(f"{root}.zip")
    root.mkdir(parents=True)
    proto = Protocol() if not args.smoke else Protocol(
        updates=16, height=160, cap=12_256, refine_start=0, refine_stop=12, refine_every=2,
        reset_every=6, score_every=1, absgrad_threshold=0.0, event_first=2, event_last=8,
        minimum_slots=1, horizons=(0, 1, 2, 4, 6), sh_interval=4, smoke=True)
    write_json(root / "status.json", {"status": "running"})
    print(f"Results directory {root}", flush=True)
    try:
        summary = study(args, root, proto)
        status = {"status": "completed", "study_outcome": summary["status"],
                  "stage2_exit_pass": summary["stage2_exit_pass"]}
        result = 0
    except (Exception, KeyboardInterrupt):
        failure = traceback.format_exc()
        (root / "failure.log").write_text(failure, encoding="utf-8")
        print(failure, file=sys.stderr, flush=True)
        status, result = {"status": "failed", "detail": "failure.log"}, 1
    write_json(root / "status.json", status)
    log = ["# Stage 2 experiment log", "", f"Run status **{status['status']}**.",
           f"Profile **{label}**. Seed **{SEED}**.",
           f"Output of the registered protocol is in `baseline_manifest.json`, `splits.json`, "
           "`exposure_audit.json` and `replay_report.md` when the corresponding phase completes.",
           "See `status.json` for the outcome and `failure.log` for an execution failure.", ""]
    (root / "experiment_log.md").write_text("\n".join(log), encoding="utf-8")
    bundle(root)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
