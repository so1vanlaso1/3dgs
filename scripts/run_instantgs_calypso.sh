#!/usr/bin/env bash
set -euo pipefail

# Usage: bash run_instantgs_calypso.sh [Mip-NeRF360 root] [both|default|quality]
# --newscan [Mip-NeRF360 root] [newscan.zip] runs both presets on existing data.
# --newscan-only [newscan.zip] runs one preset per GPU without Mip-NeRF 360.
export INSTANTGS_SCAN_ONLY=0
if [[ "${1:-}" == --newscan-only ]]; then
    export INSTANTGS_SCAN_ONLY=1
    set -- --newscan auto "${2:-auto}"
fi
launch_dir="$PWD"
export INSTANTGS_SCAN=""
if [[ "${1:-}" == --newscan ]]; then
    shift
    export INSTANTGS_SCAN="${2:-auto}"
    if [[ "$INSTANTGS_SCAN" != auto ]]; then
        INSTANTGS_SCAN="$(realpath "$INSTANTGS_SCAN")"
    fi
    set -- "${1:-auto}" both
fi
work_dir="${INSTANTGS_WORK_DIR:-$HOME/instantgs-calypso}"
revision=e2a14b9df502f1dc5222d28f2b1e26707de389a2
preset="${2:-both}"
case "$preset" in both|default|quality) ;; *) echo 'Expected both, default or quality'; exit 2;; esac
mkdir -p "$work_dir"
work_dir="$(realpath "$work_dir")"
repo="$work_dir/InstantGS"
env_dir="$work_dir/conda-env"
dataset="${1:-$work_dir/data/mipnerf360}"
if [[ "$dataset" != auto ]]; then
    dataset="$(realpath -m "$dataset")"
fi
export INSTANTGS_LAUNCH_DIR="$launch_dir"
exec 9>"$work_dir/launch.lock"
flock -n 9 || { echo "Another InstantGS launcher is active"; exit 1; }

echo 'GPU preflight'
nvidia-smi
mapfile -t gpu_ids < <(nvidia-smi --query-gpu=uuid,name,driver_version,compute_cap --format=csv,noheader,nounits |
    awk -F ', *' '$2 == "NVIDIA RTX A6000" && $3+0 >= 575 && $4+0 >= 8.0 {print $1}')
if ((${#gpu_ids[@]} != 2)); then
    echo 'Expected two RTX A6000 GPUs with NVIDIA driver >=575.' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${gpu_ids[0]},${gpu_ids[1]}"
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS="$(nproc)"
echo "Compiler jobs: $MAX_JOBS"

if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi

if [[ ! -d "$repo/.git" ]]; then
    git clone https://github.com/jonggul2/InstantGS.git "$repo"
    git -C "$repo" checkout --detach "$revision"
fi
if [[ "$(git -C "$repo" rev-parse HEAD)" != "$revision" ]] ||
   [[ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]]; then
    echo "Expected clean upstream revision $revision at $repo" >&2
    exit 1
fi
cd "$repo"
# Conda compiler hooks read optional variables such as ADDR2LINE before setting them.
set +u
if [[ ! -e "$env_dir" ]] && conda activate instantgs 2>/dev/null; then
    env_dir="$CONDA_PREFIX"
elif [[ ! -f "$env_dir/.instantgs-build-complete" ]]; then
    if [[ -e "$env_dir" ]]; then
        echo "An incomplete environment exists at $env_dir. Inspect the build error before retrying." >&2
        exit 1
    fi
    conda env create --prefix "$env_dir" --file environment.yml
    touch "$env_dir/.instantgs-build-complete"
fi
conda activate "$env_dir"
set -u
echo "Shared environment: $CONDA_PREFIX"
if [[ -n "$INSTANTGS_SCAN" ]] && ! command -v ffmpeg >/dev/null; then
    python -m pip install imageio-ffmpeg
fi
python - <<'PY'
import torch
import instantgs, instantgs_cuda_context, instantgs_image_loader
assert torch.cuda.device_count() == 2
for index in range(2):
    assert torch.cuda.get_device_capability(index) == (8, 6)
    tensor = torch.ones(1, device=f"cuda:{index}")
    assert tensor.item() == 1
    print(torch.cuda.get_device_name(index), torch.cuda.get_device_properties(index).total_memory)
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
PY

if [[ "$INSTANTGS_SCAN_ONLY" == 0 && ( $# -eq 0 || -z "${1:-}" ) ]]; then
    mkdir -p "$dataset" "$work_dir/downloads"
    for archive in 360_v2.zip 360_extra_scenes.zip; do
        if [[ ! -f "$work_dir/downloads/$archive.extracted" ]]; then
            wget -c "https://storage.googleapis.com/gresearch/refraw360/$archive" -O "$work_dir/downloads/$archive"
            unzip -nq "$work_dir/downloads/$archive" -d "$dataset"
            touch "$work_dir/downloads/$archive.extracted"
        fi
    done
fi

# Prime the official LPIPS weights once before the two render workers start.
python -c 'from lpipsPyTorch import LPIPS; LPIPS()'

output="$(mktemp -d "$work_dir/benchmark-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
echo "Output: $output"
nvidia-smi -q > "$output/nvidia-smi.txt"
conda list --explicit > "$output/conda-packages.txt"
python -u - "$dataset" "$output" "$preset" "$revision" "${gpu_ids[@]}" <<'PY'
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from full_eval import training_settings
import shutil
import tempfile
import zipfile
import hashlib
import struct
import io
import numpy as np
from PIL import Image
from utils.colmap import qvec2rotmat

dataset, output = map(Path, sys.argv[1:3])
preset, revision, *gpus = sys.argv[3:]
presets = ("default", "quality") if preset == "both" else (preset,)
cpus = sorted(os.sched_getaffinity(0))
if len(cpus) < 2:
    raise RuntimeError("Need at least two available CPU cores")
cpu_sets = (cpus[::2], cpus[1::2])
fields = ("PSNR", "SSIM", "LPIPS", "train_time_sec", "test_fps",
          "gaussian_number", "peak_memory_bytes", "structure_tensor_time_sec")


def expression_sum(terms):
    if len(terms) == 1:
        return terms[0]
    half = len(terms) // 2
    return f"({expression_sum(terms[:half])}+{expression_sum(terms[half:])})"


def prepare_scan(archive, cache):
    expected = "ea5f874767dea37a950a8accaca69b3c6caff186f6149fb3feb38aaff63e35a6"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected Newscan archive: {archive}")
    if (cache / "test_ids.json").exists():
        return
    print("Preparing 640x480 Newscan from", archive)
    with tempfile.TemporaryDirectory(dir=cache.parent) as temp, zipfile.ZipFile(archive) as scan:
        root = Path(temp)
        scene = root / "newscan"
        images = scene / "images"
        sparse = scene / "sparse/0"
        images.mkdir(parents=True)
        sparse.mkdir(parents=True)
        prefix = "e1cfcfffe4/"
        rows = list(csv.DictReader(scan.read(prefix + "odometry.csv").decode().splitlines(),
                                   skipinitialspace=True))
        times = np.array([float(row["timestamp"]) for row in rows])
        ids = np.arange(len(rows))
        phase = (times - times[0]) % 4
        reserved = ids[(phase >= 1.6) & (phase < 2.4)]
        blocks = np.split(reserved, np.where(np.diff(reserved) > 1)[0] + 1)
        test = [int(block[np.argmin(abs(phase[block] - 2))]) for block in blocks]
        fit = ids[(ids % 6 == 0) & ~np.isin(ids, reserved)].tolist()
        if (len(fit), len(test)) != (1815, 76):
            raise ValueError("Incorrect Newscan frame split")
        selected = sorted(fit + test)
        video = root / "rgb.mp4"
        with scan.open(prefix + "rgb.mp4") as source, video.open("wb") as target:
            shutil.copyfileobj(source, target)
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        exclude = expression_sum([f"between(n,{b[0]},{b[-1]})" for b in blocks])
        score = expression_sum([f"eq(n,{frame})" for frame in test])
        selector = f"not(mod(n,6))*not({exclude})+{score}"
        filters = f"select='{selector}',scale=640:480:flags=area"
        help_text = subprocess.check_output([ffmpeg, "-hide_banner", "-h", "full"], text=True,
                                            errors="replace")
        timing = ["-fps_mode", "passthrough"] if "-fps_mode" in help_text else ["-vsync", "0"]
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-ignore_editlist", "1",
                        "-noautorotate", "-i", str(video), "-vf", filters, *timing,
                        "-compression_level", "1", str(images / "%06d.png")], check=True)
        if len(list(images.glob("*.png"))) != len(selected):
            raise ValueError("Newscan decoded frame count mismatch")
        rng = np.random.default_rng(42)
        points = []
        with (sparse / "cameras.bin").open("wb") as cams, (sparse / "images.bin").open("wb") as poses:
            for stream in (cams, poses):
                stream.write(struct.pack("<Q", len(selected)))
            for index, frame in enumerate(selected, 1):
                row = rows[frame]
                assert int(row["frame"]) == frame
                xyz = np.array([float(row[k]) for k in ("x", "y", "z")])
                q = np.array([float(row[k]) for k in ("qw", "qx", "qy", "qz")])
                q /= np.linalg.norm(q)
                rotation = qvec2rotmat(q)
                q[1:] *= -1
                fx, fy, cx, cy = [float(row[k]) / 3 for k in ("fx", "fy", "cx", "cy")]
                cams.write(struct.pack("<iiQQ4d", index, 1, 640, 480, fx, fy, cx, cy))
                poses.write(struct.pack("<i7di", index, *q, *(-rotation.T @ xyz), index))
                name = f"{index:06}.png"
                poses.write(name.encode() + bytes(9))
                if frame in test:
                    continue
                def plane(folder):
                    raw = scan.read(f"{prefix}{folder}/{frame:06}.png")
                    return np.asarray(Image.open(io.BytesIO(raw)))
                depth = plane("depth")
                y, x = np.where((plane("confidence") == 2) & (depth >= 50) & (depth <= 5000))
                choice = rng.choice(len(x), min(96, len(x)), replace=False)
                x, y = x[choice], y[choice]
                z = depth[y, x].astype(float) / 1000
                u = (x + .5) * 640 / depth.shape[1]
                v = (y + .5) * 480 / depth.shape[0]
                local = np.column_stack(((u-cx)*z/fx, (v-cy)*z/fy, z))
                colors = np.asarray(Image.open(images / name).convert("RGB"))[v.astype(int), u.astype(int)]
                points.extend(zip(local @ rotation.T + xyz, colors))
        with (sparse / "points3D.bin").open("wb") as stream:
            chosen = rng.choice(len(points), 100000, replace=False)
            stream.write(struct.pack("<Q", len(chosen)))
            for index, sample in enumerate(chosen, 1):
                point, rgb = points[sample]
                stream.write(struct.pack("<Q3d3BdQ", index, *point, *rgb, 0., 0))
        (scene / "frames.json").write_text(json.dumps(selected))
        (scene / "test_ids.json").write_text(json.dumps([selected.index(i)+1 for i in test]))
        scene.rename(cache)


def run_worker(index, jobs, iterations, destination):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[index], OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    prefix = ["taskset", "-c", ",".join(map(str, cpu_sets[index])), sys.executable, "-u"]
    train = prefix + [str(code / "train.py")]
    render = prefix + [str(code / "render.py")]
    for scene, flags in jobs:
        model = str(destination / scene)
        train += ["--scene", "-s", str(sources[scene]), "-m", model, "--eval",
                  "--iterations", str(iterations), *flags]
        render += ["--scene", "-m", model, "--iteration", str(iterations)]
    for phase, command in (("train", train), ("render", render)):
        log_path = destination / f"gpu{index}-{phase}.log"
        print(f"GPU {index}: {phase} {', '.join(scene for scene, _ in jobs)} -> {log_path}", flush=True)
        with log_path.open("w") as log:
            print(json.dumps(command), file=log, flush=True)
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def read_result(destination, scene, iterations, index):
    model = destination / scene
    metrics = json.loads((model / "results.json").read_text())[f"ours_{iterations}"]
    row = {"scene": scene, "gpu_uuid": gpus[index]}
    for field in fields:
        value = float(metrics[field])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {scene} {field}: {value}")
        row[field] = value
    if not (model / "per_view.json").is_file():
        raise FileNotFoundError(model / "per_view.json")
    if not (model / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply").is_file():
        raise FileNotFoundError(f"{scene}: missing trained PLY")
    return row


scan_arg = os.environ["INSTANTGS_SCAN"]
roots = [Path(os.environ["INSTANTGS_LAUNCH_DIR"]), Path.home() / "3dgs-a07", Path.home()]
scan_only = os.environ.get("INSTANTGS_SCAN_ONLY") == "1"
if scan_arg == "auto" or (not scan_only and str(dataset) == "auto"):
    for folder, directories, files in os.walk(Path.home()):
        directories[:] = sorted(d for d in directories if not d.startswith(".") and
                                d not in {"miniconda3", "conda-env", "node_modules"})
        if not scan_only and ("bicycle" in directories or "bicycle_factor4" in directories):
            roots.append(Path(folder))
        if scan_arg == "auto":
            for name in files:
                if name.lower() == "newscan.zip" and (Path(folder) / name).is_file() and (Path(folder) / name).stat().st_size == 798949584:
                    scan_arg = str(Path(folder) / name)
                    break
        if scan_only and scan_arg != "auto":
            break
if str(dataset) != "auto":
    roots = [dataset]
sources = {}
code = Path.cwd()
if scan_arg:
    if scan_arg == "auto":
        raise FileNotFoundError("Place the audited newscan.zip under your home directory")
    cache = output.parent / "newscan-640-v1"
    sources["newscan"] = cache
    # A run-local reader preserves the timestamp split only for the scan.
    code = output / "runner"
    shutil.copytree("scene", code / "scene", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("arguments", "utils", "instantgs", "lpipsPyTorch"):
        (code / name).symlink_to(Path.cwd() / name, target_is_directory=True)
    for name in ("train.py", "render.py"):
        shutil.copy(name, code)
    reader = code / "scene/dataset_readers.py"
    original = reader.read_text()
    marker = "    if eval:"
    assert original.count(marker) == 1
    split = f"""    if eval and os.path.realpath(path) == {str(cache.resolve())!r}:
        heldout = set({{TEST_IDS}})
        test_rows = [r for r in rows if int(info[r].image_name) in heldout]
        train_rows = [r for r in rows if int(info[r].image_name) not in heldout]
        assert (len(train_rows), len(test_rows)) == (1815, 76)
    elif eval:"""

    prepare_scan(Path(scan_arg), cache)
    test_ids = (cache / "test_ids.json").read_text()
    reader.write_text(original.replace(marker, split.replace("{TEST_IDS}", test_ids)))


def scan_job(groups):
    flags = groups["mipnerf360_indoor"][2].copy()
    flags[flags.index("-i") + 1] = "images"
    return "newscan", flags


def run_scan_preset(index, selected):
    iterations, groups = training_settings(selected, "", "", "")
    destination = output / selected
    destination.mkdir()
    job = scan_job(groups)
    manifest = dict(preset=selected, iterations=iterations, gpu_uuid=gpus[index],
                    cpu_ids=cpu_sets[index], python=sys.executable, upstream_revision=revision,
                    source=str(cache), flags=job[1])
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    start = perf_counter()
    run_worker(index, [job], iterations, destination)
    row = read_result(destination, "newscan", iterations, index)
    per_view = json.loads((destination / "newscan/per_view.json").read_text())[f"ours_{iterations}"]
    if any(len(per_view[key]) != 76 for key in ("PSNR", "SSIM", "LPIPS")):
        raise RuntimeError(f"{selected}: expected 76 scored Newscan views")
    result = dict(preset=selected, wall_time_sec=perf_counter() - start, **row)
    (destination / "summary.json").write_text(json.dumps(result, indent=2))
    return result


if scan_only:
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_scan_preset, range(2), presets))
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print((output / "comparison.csv").read_text())
    print(f"Complete: {output}")
    sys.exit(0)


for selected in presets:
    iterations, groups = training_settings(selected, str(dataset), "unused", "unused")
    jobs = []
    for group in ("mipnerf360_outdoor", "mipnerf360_indoor"):
        _, names, flags = groups[group]
        for scene in names:
            image_key = flags.index("-i") + 1
            folder = flags[image_key]
            for root in roots:
                options = [(root / scene, folder),
                           (root / f"{scene}_factor{folder[-1]}", folder),
                           (root / f"{scene}_factor{folder[-1]}", "images")]
                for candidate, image_name in options:
                    sparse = candidate / "sparse"
                    if (sparse / "0" / "images.bin").is_file():
                        sparse /= "0"
                    if not all((sparse / f).is_file() for f in ("images.bin", "cameras.bin", "points3D.bin")):
                        continue
                    if (candidate / image_name).is_dir() and any((candidate / image_name).iterdir()):
                        sources[scene] = candidate
                        scene_flags = flags.copy()
                        scene_flags[image_key] = image_name
                        jobs.append((scene, scene_flags))
                        break
                else:
                    continue
                break
            else:
                raise FileNotFoundError(f"Missing {scene}/{folder} with sparse COLMAP binaries")
    assert len(jobs) == 9 and len({name for name, _ in jobs}) == 9
    destination = output / selected
    destination.mkdir()
    assigned = (jobs[::2], jobs[1::2])
    if scan_arg:
        assigned[1].insert(0, scan_job(groups))
    manifest = {"upstream_revision": revision, "preset": selected, "iterations": iterations,
                "sources": {k: str(v) for k, v in sources.items()}, "workers": [
                    {"gpu_uuid": gpus[index], "cpu_ids": cpu_sets[index],
                     "scenes": assigned[index]} for index in range(2)]}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_worker, index, assigned[index], iterations, destination)
                   for index in range(2)]
        for future in futures:
            future.result()
    elapsed = perf_counter() - start
    rows = []
    for index, lane in enumerate(assigned):
        for scene, _ in lane:
            row = read_result(destination, scene, iterations, index)
            rows.append(row)
    rows.sort(key=lambda row: row["scene"])
    with (destination / "per_scene.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scene", "gpu_uuid", *fields])
        writer.writeheader()
        writer.writerows(rows)
    if scan_arg:
        per_view = json.loads((destination / "newscan/per_view.json").read_text())[f"ours_{iterations}"]
        if any(len(per_view[k]) != 76 for k in ("PSNR", "SSIM", "LPIPS")):
            raise RuntimeError("Expected 76 scored Newscan views")
        scan_row = next(row for row in rows if row["scene"] == "newscan")
        rows.remove(scan_row)
    summary = {"preset": selected, "completed_scenes": len(rows), "wall_time_sec": elapsed,
               "mean": {field: statistics.mean(row[field] for row in rows) for field in fields}}
    if scan_arg:
        summary["newscan"] = scan_row
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
print(f"Complete: {output}")
PY
