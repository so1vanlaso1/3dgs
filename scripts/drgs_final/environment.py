"""Calypso dependency preparation. Never install into the base conda environment."""

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from core import (
    CACHE,
    FAST,
    GRAPH,
    HERE,
    OUT,
    PIN,
    PY,
    ROOT,
    capture,
    digest,
    load,
    need,
    sha,
    write,
)


def command(*cmd, **kwargs):
    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def prepare():
    from types import SimpleNamespace

    import a07_quality
    import run_a05_mip360 as host

    cpus = a07_quality.cpus()
    _, env = host.configure_python(
        SimpleNamespace(use_current_python=True), OUT, "", "drgs", [None], cpus
    )
    env.update(
        TORCH_EXTENSIONS_DIR=str(ROOT / ".cache/a07_4t_extensions"),
        NUM_CHANNELS="3,4",
        TORCH_CUDA_ARCH_LIST="8.6",
        MAX_JOBS="6",
        PYTHONDONTWRITEBYTECODE="1",
    )
    os.environ.update(env)
    CACHE.mkdir(exist_ok=True, parents=True)
    v = CACHE / "env"
    python = v / "bin/python"
    if not python.is_file():
        command(PY, "-m", "venv", "--system-site-packages", v)
    return str(python)


def packages(require_registered=True):
    need(sys.prefix != sys.base_prefix, "setup requires isolated venv")
    required = {
        "plyfile": "plyfile",
        "websockets": "websockets",
        "matplotlib": "matplotlib",
        "tqdm": "tqdm",
        "ninja": "ninja",
        "cv2": "opencv-python-headless",
        "scipy": "scipy",
    }
    missing = [v for k, v in required.items() if importlib.util.find_spec(k) is None]
    if missing:
        command(PY, "-m", "pip", "install", *missing)
    import pycolmap
    import run_quality_4j as j
    import torch

    need(
        str(torch.__version__) == PIN["runtime"]["torch"]
        and pycolmap.__version__ == PIN["runtime"]["pycolmap"],
        "use the existing closeout Torch / pycolmap environment",
    )
    visible = {
        str(torch.cuda.get_device_properties(i).uuid)
        for i in range(torch.cuda.device_count())
    }
    ids = {r["device"] for r in PIN["jobs"].values()}
    if require_registered:
        need(ids <= visible, f"Expose both A6000s {ids}, got {visible}")
    import fused_ssim
    import triton

    j.prepare_scorer()
    weights = dict(j.WEIGHTS)
    for name, h, url in [
        (
            "alex.pth",
            "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
            "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/alex.pth",
        ),
        (
            "alexnet-owt-7be5be79.pth",
            "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
            "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
        ),
    ]:
        p = Path(torch.hub.get_dir()) / "checkpoints" / name
        if not p.exists():
            torch.hub.download_url_to_file(url, str(p), hash_prefix=h)
        need(sha(p) == h, p)
        weights[name] = h
    write(
        OUT / "environment.json",
        {
            "python": sys.version,
            "os": platform.platform(),
            "cpu": capture("lscpu"),
            "driver": capture(
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total",
                "--format=csv",
            ),
            "cuda": torch.version.cuda,
            "torch": str(torch.__version__),
            "triton": triton.__version__,
            "pycolmap": pycolmap.__version__,
            "compiler": capture("nvcc", "--version"),
            "cpp": capture("g++", "--version"),
            "flags": {
                k: os.getenv(k)
                for k in (
                    "CUDA_HOME",
                    "TORCH_CUDA_ARCH_LIST",
                    "NUM_CHANNELS",
                    "MAX_JOBS",
                    "CC",
                    "CXX",
                )
            },
            "weights": weights,
            "ssim": sha(fused_ssim.__file__),
        },
    )
    write(
        OUT / "packages.txt", capture(PY, "-m", "pip", "list", "--format=freeze") + "\n"
    )


def checkout(name, url, rev):
    repo = CACHE / name
    if not (repo / ".git").exists():
        command("git", "init", "-q", repo)
    if subprocess.run(
        ["git", "-C", repo, "cat-file", "-e", rev],
        check=False,
        stderr=subprocess.DEVNULL,
    ).returncode:
        command("git", "-C", repo, "fetch", "--depth=1", url, rev)
    command("git", "-C", repo, "checkout", "--detach", rev)
    need(capture("git", "-C", repo, "rev-parse", "HEAD") == rev, "unexpected revision")
    need(
        not capture(
            "git",
            "-C",
            repo,
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "train.py",
            "arguments",
            "utils",
            "scene",
            "gaussian_renderer",
        ),
        "external changes",
    )
    return repo


RENDER_HEADER = "cuda_rasterizer/rasterizer_impl.h"


def renderer_headers(src):
    # Both pinned renderers rely on transitive includes for std::uintptr_t
    # and the global uint32_t/uint64_t typedefs. Supply both namespaces.
    original = (src / RENDER_HEADER).read_bytes()
    need(
        b"std::uintptr_t" in original and b"uint32_t" in original,
        "unexpected rasterizer header",
    )
    return b"#include <cstdint>\n#include <stdint.h>\n" + original


def build(name):
    fast = name == "FastGS"
    repo = checkout(
        name,
        "https://github.com/fastgs/FastGS.git"
        if fast
        else "https://github.com/graphdeco-inria/gaussian-splatting.git",
        FAST if fast else GRAPH,
    )
    libs = CACHE / (name + "-libs")
    sub = repo / "submodules"
    renderer = "diff-gaussian-rasterization" + ("_fastgs" if fast else "")
    knn = sub / "simple-knn"
    if not fast:
        command(
            "git",
            "-C",
            repo,
            "submodule",
            "update",
            "--init",
            "--recursive",
            "--depth=1",
            "--",
            "submodules/" + renderer,
        )
        try:
            command(
                "git",
                "-C",
                repo,
                "submodule",
                "update",
                "--init",
                "--depth=1",
                "--",
                "submodules/simple-knn",
                timeout=100,
            )
        except (subprocess.SubprocessError, OSError):
            knn = (
                checkout("FastGS", "https://github.com/fastgs/FastGS.git", FAST)
                / "submodules/simple-knn"
            )
    patched = renderer_headers(sub / renderer)
    meta = {
        "original_header": sha(sub / renderer / RENDER_HEADER),
        "compiled_header": digest(patched),
        "commit": capture("git", "-C", repo, "rev-parse", "HEAD"),
        "knn": str(knn),
        "knn_source": sha(knn / "simple_knn.cu"),
        "renderer": sha(sub / renderer / "rasterize_points.cu"),
        "submodules": capture("git", "-C", repo, "ls-tree", "HEAD:submodules"),
        "environment": sha(OUT / "environment.json"),
    }
    if not (libs / "ready.json").exists() or load(libs / "ready.json") != meta:
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            target = Path(tmp) / "libs"
            for src in (knn, sub / renderer):
                copy = Path(tmp) / src.name
                shutil.copytree(
                    src,
                    copy,
                    ignore=shutil.ignore_patterns(
                        ".git",
                        "build",
                        "dist",
                        "*.egg-info",
                        "__pycache__",
                        "*.so",
                        "*.pyd",
                    ),
                )
                if src == sub / renderer:
                    (copy / RENDER_HEADER).write_bytes(patched)
                    need(
                        sha(copy / RENDER_HEADER) == meta["compiled_header"],
                        "build header mismatch",
                    )
                    print(
                        "Building",
                        name,
                        "with explicit fixed-width integer headers",
                        flush=True,
                    )
                command(
                    PY,
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--no-build-isolation",
                    "--no-cache-dir",
                    "--target",
                    target,
                    copy,
                )
            write(target / "ready.json", meta)
            if libs.exists():
                libs.rename(CACHE / (name + str(time.time_ns())))
            target.rename(libs)
    meta["compiled"] = {f.name: sha(f) for f in libs.rglob("*.so")}
    write(OUT / (name + ".json"), meta)
    command(PY, HERE / "worker.py", "external_check", name)


def blender():
    exe = shutil.which("blender")
    if not exe:
        name = "blender-4.3.2-linux-x64"
        exe = CACHE / name / "blender"
        if not exe.is_file():
            url = "https://download.blender.org/release/Blender4.3/" + name + ".tar.xz"
            path = CACHE / (name + ".tar.xz")
            h = "4da1c956673c0485e63054e563ee69198cc8f80d8157dd7592dffc8a6a5592e6"
            if not path.exists() or sha(path) != h:
                command("curl", "-fL", "--retry", "3", "-o", path, url)
            need(sha(path) == h, "Blender checksum")
            command("tar", "-xf", path, "-C", CACHE)
    write(CACHE / "blender.path", str(exe))
    command(
        exe,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "7",
        "--python-expr",
        "import bpy,numpy; print(bpy.app.version_string)",
    )
    if importlib.util.find_spec("open3d") is None:
        command(PY, "-m", "pip", "install", "open3d-cpu==0.19.0")
    command(PY, "-c", "import open3d as o; print(o.__version__)")
