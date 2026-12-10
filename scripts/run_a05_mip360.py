"""Set up and run the A05-Abs Mip-NeRF 360 benchmark on one NVIDIA GPU."""

import argparse
import csv
import hashlib
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
import time
import venv

REPO = Path(__file__).resolve().parents[1]
WORKER = REPO / "scripts/a05_mip360_worker.py"
CACHE = REPO / ".cache/a05_mip360"
ARCHIVES = "https://storage.googleapis.com/gresearch/refraw360/"
SCENES = ("room", "garden", "bonsai", "counter", "kitchen", "bicycle", "flowers", "stump", "treehill")
INDOOR = {"room", "bonsai", "counter", "kitchen"}
CAPS = (500_000, 1_000_000, 2_000_000, None)
SOURCES = (
    "examples/simple_trainer.py", "examples/datasets/colmap.py",
    "examples/splat_initialization.py", "gsplat/rendering.py", "gsplat/losses.py",
    "gsplat/strategy/budget.py", "gsplat/strategy/default.py", "gsplat/strategy/ops.py",
    "scripts/download-room-small.py", "scripts/run_a05_mip360.py", "scripts/a05_mip360_worker.py",
)
TORCH_PACKAGES = ("torch==2.9.1", "torchvision==0.24.1")
PACKAGES = (
    "ninja", "setuptools", "wheel", "numpy>=2,<3", "scipy", "scikit-learn",
    "pycolmap>=3.10", "imageio", "Pillow", "opencv-python-headless", "requests",
    "tyro>=0.8.8,!=1.0.9,!=1.0.10", "tqdm", "tensorboard", "pyyaml", "matplotlib",
    "torchmetrics==1.8.2", "viser", "jaxtyping", "nvtx", "rich>=12", "tensorly",
    "splines", "piexif",
    "git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787",
)
FUSED_SSIM = "git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38"
QUALITY = ("psnr", "ssim", "lpips_alex", "lpips_vgg")
MEASUREMENTS = (*QUALITY, "gaussians", "peak_gaussians", "training_seconds", "wall_seconds",
                "peak_allocated_bytes", "peak_reserved_bytes", "ply_bytes", "render_fps_1080p",
                "growth_events", "binding_events", "splits", "pruned")
FASTGS_PAPER = ("https://openaccess.thecvf.com/content/CVPR2026/papers/"
                "Ren_FastGS_Training_3D_Gaussian_Splatting_in_100_Seconds_CVPR_2026_paper.pdf")
PUBLISHED = (
    ("FastGS", 9, 27.56, 0.797, "", 0.261, 0.40, 115.8, "", "RTX 4090",
     "Table 1. Verify resize and split.", FASTGS_PAPER),
    ("FastGS-Big", 9, 27.93, 0.820, "", 0.216, 1.15, 214.8, "", "RTX 4090",
     "Table 1. Verify resize and split.", FASTGS_PAPER),
    ("Counting Contributions (Decay)", 9, 27.30, 0.820, "", 0.186, 1.954, "", "", "A40",
     "Table 3. StopThePop backbone.", "https://arxiv.org/html/2610.27108v1"),
    ("HiGS", 9, 27.81, 0.8254, 0.1666, "", 2.61, 49.3, 2.02, "RTX PRO 6000 Blackwell",
     "Tables 1 and S5. Time and memory exclude the GPU image cache. Count is the mean of nine scenes.",
     "https://arxiv.org/html/2611.31918v1#S5"),
    ("PennyGS", 7, 28.96, 0.855, 0.263, "", 1.57, 89, "", "RTX 4090 for time",
     "Table 4. Full-resolution seven-scene subset. Quality averages across four GPU models.",
     "https://arxiv.org/html/2611.27525v1"),
)


def archive_url(scene):
    suffix = "360_extra_scenes.zip" if scene in {"flowers", "treehill"} else "360_v2.zip"
    return ARCHIVES + suffix


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    rows = list(rows)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for row in rows for k in row))
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another process holds {path}") from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another process holds {path}") from exc
        yield


def run_logged(command, env, log):
    print(f"  Log: {log}", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write("\n" + subprocess.list2cmdline([str(arg) for arg in command]) + "\n")
        stream.flush()
        with subprocess.Popen(command, cwd=REPO, env=env, stdout=stream,
                              stderr=subprocess.STDOUT, start_new_session=os.name != "nt") as process:
            try:
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise
    if code:
        raise RuntimeError(f"Command failed with exit code {code}. See {log}")


def compiler_environment(env):
    local_cuda = REPO / ".tools/cuda-12.8"
    if not env.get("CUDA_HOME"):
        candidates = [env.get("CUDA_PATH"), local_cuda, "/usr/local/cuda-12.8", "/usr/local/cuda"]
        for candidate in candidates:
            if candidate and (Path(candidate) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")).is_file():
                env["CUDA_HOME"] = str(candidate)
                break
    if env.get("CUDA_HOME"):
        env["CUDA_PATH"] = env["CUDA_HOME"]
        env["PATH"] = str(Path(env["CUDA_HOME"]) / "bin") + os.pathsep + env["PATH"]
    if os.name == "nt" and not shutil.which("cl", path=env["PATH"]):
        setup = REPO / ".tools/msvc/setup_x64.bat"
        if not setup.is_file():
            vswhere = (Path(env.get("ProgramFiles(x86)", "C:/Program Files (x86)")) /
                       "Microsoft Visual Studio/Installer/vswhere.exe")
            if vswhere.is_file():
                installation = subprocess.check_output([
                    vswhere, "-latest", "-products", "*", "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
                ], text=True).strip()
                setup = Path(installation) / "VC/Auxiliary/Build/vcvars64.bat"
        if not setup.is_file():
            raise RuntimeError("Install Visual Studio C++ Build Tools or launch from an x64 Developer shell")
        # Pass the path through the environment so cmd expansion receives it as a quoted argument.
        env["A05_MIP360_VCVARS"] = str(setup)
        configured = subprocess.check_output(
            'cmd.exe /d /s /c "call "%A05_MIP360_VCVARS%" >nul && set"',
            env=env, text=True, errors="replace",
        )
        for line in configured.splitlines():
            name, separator, value = line.partition("=")
            if name and separator:
                env[name.upper()] = value
        env.pop("A05_MIP360_VCVARS", None)
    if not shutil.which("nvcc", path=env["PATH"]):
        raise RuntimeError("Install the CUDA Toolkit (12.8 for the managed environment) or set CUDA_HOME")
    if os.name == "nt":
        # The PyTorch extension builder uses the already activated Visual C++ toolchain.
        env["DISTUTILS_USE_SDK"] = "1"


def configure_python(args, root, source_hash, revision):
    env = os.environ.copy()
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["PYTHONPATH"] = os.pathsep.join(map(str, (REPO, REPO / "examples", REPO / "scripts")))
    env["PYTHONUNBUFFERED"] = "1"
    env["MPLBACKEND"] = "Agg"
    env.setdefault("NUM_CHANNELS", "3,4")
    env.setdefault("MAX_JOBS", "2")
    env.setdefault("TQDM_MININTERVAL", "30")
    env.setdefault("TORCH_HOME", str(REPO / ".cache/torch"))
    compiler_environment(env)
    python = Path(sys.executable)
    env["PATH"] = str(python.parent) + os.pathsep + env["PATH"]
    if not args.use_current_python:
        if not (3, 11) <= sys.version_info[:2] <= (3, 13):
            raise RuntimeError("Run the managed environment with Python 3.11, 3.12, or 3.13")
        version = f"py{sys.version_info.major}{sys.version_info.minor}"
        venv_path = CACHE / version
        python = venv_path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env["PATH"] = str(python.parent) + os.pathsep + env["PATH"]
        with lock(CACHE / "setup.lock"):
            if not python.is_file():
                venv.EnvBuilder(with_pip=True).create(venv_path)
            packages = [*TORCH_PACKAGES, *PACKAGES, FUSED_SSIM]
            installed = venv_path / "a05-packages.json"
            if not installed.exists() or read_json(installed) != packages:
                pip = [python, "-m", "pip", "install"]
                log = root / "setup.log"
                run_logged([*pip, "--index-url", "https://download.pytorch.org/whl/cu128",
                            *TORCH_PACKAGES], env, log)
                run_logged([*pip, *PACKAGES], env, log)
                ssim_env = env.copy()
                if os.name == "nt":
                    # Select PyTorch's Windows/CUDA header path for the fused SSIM kernels.
                    ssim_env["NVCC_PREPEND_FLAGS"] = (
                        ssim_env.get("NVCC_PREPEND_FLAGS", "") +
                        " -Xcompiler=/Zc:preprocessor -DWIN32_LEAN_AND_MEAN -D_WIN32=1 -DUSE_CUDA=1"
                    ).strip()
                run_logged([*pip, "--no-build-isolation", FUSED_SSIM], ssim_env, log)
                write_json(installed, packages)

    glm = "gsplat/cuda/csrc/third_party/glm"
    if not (REPO / glm / "glm/gtc/type_ptr.hpp").is_file():
        run_logged(["git", "submodule", "update", "--init", "--", glm], env, root / "setup.log")
    if not args.use_current_python:
        cache_key = hashlib.sha256((revision + source_hash).encode()).hexdigest()[:16]
        env.setdefault("TORCH_EXTENSIONS_DIR", str(CACHE / "extensions" / cache_key))
    return python, env


def jobs_for(args):
    steps = 7 if args.smoke else 30_000
    eval_steps = [2, 7] if args.smoke else [1000, 3000, 7000, 15000, 30000]
    scenes = args.scenes or (["room"] if args.smoke else SCENES)
    seeds = args.seeds or ([42] if args.smoke else [42, 43, 44])
    caps = args.caps or ([700_000] if args.smoke else CAPS)
    return [
        {"id": f"{scene}/{'uncapped' if cap is None else cap}/seed_{seed}",
         "scene": scene, "factor": 2 if scene in INDOOR else 4, "cap": cap, "seed": seed,
         "steps": steps, "eval_steps": eval_steps, "refine_start": 0 if args.smoke else 500,
         "refine_stop": 6 if args.smoke else 15000, "refine_every": 2 if args.smoke else 100}
        for seed in seeds for cap in caps for scene in scenes
    ]


def prepare_scene(scene, factor, dataset_root, root, python, env):
    data = dataset_root / f"{scene}_factor{factor}"
    manifest = root / "datasets" / f"{scene}.json"
    with lock(dataset_root / f".{scene}_factor{factor}.lock"):
        if not (data / "dataset_manifest.json").is_file():
            run_logged([python, REPO / "scripts/download-room-small.py", "--scene", scene,
                        "--image-factor", str(factor), "--output-dir", data],
                       env, root / f"dataset-{scene}.log")
        candidate = manifest.with_suffix(".candidate.json")
        run_logged([python, WORKER, "dataset", candidate, data, scene, str(factor)], env,
                   root / f"dataset-{scene}.log")
        if manifest.is_file() and read_json(manifest) != read_json(candidate):
            raise ValueError(f"Dataset changed since this campaign started. See {candidate}")
        candidate.replace(manifest)
    return data, sha256(manifest)


def validate_artifacts(folder, result):
    return (
        sha256(folder / "ckpts/final_post_update.pt") == result["checkpoint_sha256"]
        and sha256(folder / "scene.ply") == result["ply_sha256"]
        and all((folder / file).is_file() for file in ("growth.json", "training_curve.csv", "experiment.json"))
        and all((folder / "stats" / f"views_{row['updates']:05}.csv").is_file() for row in result["metrics"])
    )


def execute(job, data, root, python, env, data_hash):
    folder = root / "runs" / job["id"]
    receipt = folder / "completed.json"
    if receipt.is_file():
        record = read_json(receipt)
        if record["spec"] != job or record["dataset_sha256"] != data_hash:
            raise ValueError(f"Completion receipt conflicts with this campaign: {receipt}")
        try:
            if validate_artifacts(folder, record):
                print(f"Reusing {job['id']}", flush=True)
                return record
        except FileNotFoundError:
            pass
    if folder.exists():
        folder.rename(folder.with_name(f"{folder.name}.incomplete-{time.time_ns()}"))
    folder.mkdir(parents=True)
    write_json(folder / "job.json", job)
    print(f"Running {job['id']}", flush=True)
    start = time.perf_counter()
    run_logged([python, WORKER, "run", folder / "job.json", data, folder], env, folder / "train.log")
    record = read_json(folder / "result.json")
    if record["spec"] != job or not validate_artifacts(folder, record):
        raise ValueError(f"Run artifact verification failed: {folder}")
    record.update(dataset_sha256=data_hash, wall_seconds=time.perf_counter() - start)
    write_json(receipt, record)
    return record


def publish_summary(root, jobs, records, errors, smoke):
    rows = []
    progress = []
    for job in jobs:
        record = records.get(job["id"])
        cap = "uncapped" if job["cap"] is None else str(job["cap"])
        identity = {"scene": job["scene"], "group": "indoor" if job["scene"] in INDOOR else "outdoor",
                    "seed": job["seed"], "cap": cap}
        progress.append({**identity, "status": "complete" if record else
                         "failed" if job["id"] in errors else "pending",
                         "error": errors.get(job["id"], "")})
        if record:
            for metric in record["metrics"]:
                rows.append({**identity, **metric, **{
                    key: record[key] for key in MEASUREMENTS if key in record
                }} if metric["updates"] == job["steps"] else {**identity, **metric})
    final_rows = [row for row in rows if row["updates"] == jobs[0]["steps"]]
    aggregates = []
    for cap in dict.fromkeys(row["cap"] for row in final_rows):
        for group in ("indoor", "outdoor", "overall"):
            planned = [row for row in progress if row["cap"] == cap and
                       (row["group"] == group or group == "overall")]
            group_rows = [row for row in final_rows if row["cap"] == cap and
                          (row["group"] == group or group == "overall")]
            if not planned or len(group_rows) != len(planned):
                continue
            seeds = sorted({row["seed"] for row in group_rows})
            seed_means = [{key: mean(row[key] for row in group_rows if row["seed"] == seed)
                           for key in MEASUREMENTS} for seed in seeds]
            aggregate = {"cap": cap, "group": group, "scenes": len(group_rows) // len(seeds),
                         "seeds": len(seeds)}
            for key in MEASUREMENTS:
                values = [item[key] for item in seed_means]
                aggregate[key] = mean(values)
                if len(values) > 1:
                    aggregate[f"{key}_seed_sd"] = stdev(values)
            aggregates.append(aggregate)
    write_csv(root / "status.csv", progress)
    write_csv(root / "milestones.csv", rows)
    write_csv(root / "per_scene.csv", final_rows)
    write_csv(root / "aggregates.csv", aggregates)
    write_json(root / "summary.json", {"planned": len(jobs), "complete": len(records),
                                      "errors": errors, "aggregates": aggregates})
    lines = ["# A05-Abs Mip-NeRF 360" + (" smoke test" if smoke else " benchmark"), "",
             f"Completed {len(records)} of {len(jobs)} scheduled runs.", "",
             "Aggregates use equal scene weighting and require every scheduled scene and seed in the group.",
             "See per_scene.csv and milestones.csv for metrics and status.csv for failures.", "",
             "| Cap | Group | Scenes | Seeds | PSNR | SSIM | LPIPS Alex | LPIPS VGG | Gaussians |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['cap']} | {r['group']} | {r['scenes']} | {r['seeds']} | {r['psnr']:.3f} | "
              f"{r['ssim']:.4f} | {r['lpips_alex']:.4f} | {r['lpips_vgg']:.4f} | {r['gaussians']:,.0f} |"
              for r in aggregates]
    lines += ["", "Training VRAM columns report PyTorch allocated and reserved peaks by training interval.",
              "1080p FPS is measured with CUDA events on three held-out cameras, using 3 warm-ups "
              "and 10 frames per camera. PLY size is the uncompressed final export.", ""]
    if not smoke:
        fields = ("method", "scenes", "psnr", "ssim", "lpips_alex", "lpips_vgg",
                  "gaussians_millions", "training_seconds", "peak_vram_gib", "gpu",
                  "source_protocol", "source")
        write_csv(root / "published_references.csv", (dict(zip(fields, row)) for row in PUBLISHED))
        lines += ["## Published 30k results", "",
                  "Use these as literature context. Exact view, resolution, metric and hardware parity "
                  "has not been established. Blank LPIPS cells indicate a different backbone.", "",
                  "| Method | Scenes | PSNR | SSIM | LPIPS Alex | LPIPS VGG | Gaussians (M) | Source |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        lines += [f"| {name} | {n} | {p} | {s} | {a or '—'} | {v or '—'} | {g} | [{note}]({url}) |"
                  for name, n, p, s, a, v, g, _, _, _, note, url in PUBLISHED]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cap_arg(value):
    if value.lower() in ("none", "uncapped"):
        return None
    cap = int(value)
    if cap < 1:
        raise argparse.ArgumentTypeError("caps must be positive or uncapped")
    return cap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Campaign result directory")
    parser.add_argument("--dataset-root", type=Path, default=REPO / "data/a05_mip360")
    parser.add_argument("--scenes", nargs="+", choices=SCENES)
    parser.add_argument("--caps", nargs="+", type=cap_arg, metavar="CAP")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES selector. Default is the first visible GPU.")
    parser.add_argument("--use-current-python", action="store_true", help="Use an existing CUDA Python environment")
    parser.add_argument("--smoke", action="store_true", help="Seven-update Room integration check")
    parser.add_argument("--plan", action="store_true", help="Print the queue without setup, downloads or training")
    args = parser.parse_args()
    jobs = jobs_for(args)
    if len(jobs) != len({job["id"] for job in jobs}):
        parser.error("scenes, seeds and caps must be unique")
    if args.plan:
        print(json.dumps({"runs": len(jobs), "jobs": jobs}, indent=2))
        return 0
    root = (args.out or REPO / "results" /
            ("a05_mip360_smoke" if args.smoke else "a05_mip360_30k")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with lock(root / ".campaign.lock"):
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        sources = {name: sha256(REPO / name) for name in SOURCES}
        source_hash = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        protocol = {"revision": revision, "sources": sources, "smoke": args.smoke, "jobs": jobs}
        protocol_path = root / "protocol.json"
        if protocol_path.is_file() and read_json(protocol_path) != protocol:
            raise ValueError("This result directory has a different campaign protocol. Choose a fresh --out.")
        write_json(protocol_path, protocol)
        print(f"Scheduled {len(jobs)} A05-Abs runs. Results: {root}", flush=True)
        python, env = configure_python(args, root, source_hash, revision)
        environment = root / "environment.json"
        candidate = root / "environment.candidate.json"
        run_logged([python, WORKER, "preflight", candidate], env, root / "preflight.log")
        if environment.is_file() and read_json(environment) != read_json(candidate):
            raise ValueError(f"Hardware or metric environment changed. See {candidate}; use a fresh --out.")
        candidate.replace(environment)
        prepared = {}
        records = {}
        errors = {}
        dataset_errors = {}
        matched = {}
        for job in jobs:
            scene = job["scene"]
            try:
                if scene in dataset_errors:
                    raise ValueError(dataset_errors[scene])
                if scene not in prepared:
                    try:
                        prepared[scene] = prepare_scene(scene, job["factor"], args.dataset_root.resolve(),
                                                        root, python, env)
                    except (RuntimeError, OSError, ValueError) as exc:
                        dataset_errors[scene] = str(exc)
                        raise
                data, data_hash = prepared[scene]
                record = execute(job, data, root, python, env, data_hash)
                match = (record["initial_sha256"], record["camera_sequence_sha256"])
                key = (scene, job["seed"])
                if matched.setdefault(key, match) != match:
                    raise ValueError(f"Initialization or training camera order differs across caps for {key}")
                records[job["id"]] = record
            except (RuntimeError, OSError, ValueError) as exc:
                errors[job["id"]] = str(exc)
                print(f"Failed {job['id']}: {exc}", file=sys.stderr, flush=True)
            publish_summary(root, jobs, records, errors, args.smoke)
        print(f"Complete: {len(records)}/{len(jobs)}. Read {root / 'summary.md'}", flush=True)
        return int(bool(errors))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Rerun the same command to reuse verified runs.")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error))
