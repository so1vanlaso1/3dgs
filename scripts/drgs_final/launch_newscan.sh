#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

base_python="${NEWSCAN_BASE_PYTHON:-/home/calypso/miniconda3/bin/python}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/examples:$PWD/scripts"
export CUDA_DEVICE_ORDER=PCI_BUS_ID MPLBACKEND=Agg TQDM_MININTERVAL=30
export TORCH_HOME="${TORCH_HOME:-$PWD/.cache/torch}"
export TORCH_CUDA_ARCH_LIST=8.6 NUM_CHANNELS=3,4
export MAX_JOBS="$(nproc)"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$PWD/.cache/a07_4t_extensions}"
export PYTHONDONTWRITEBYTECODE=1
export DRGS_OUT="${NEWSCAN_OUT:-$PWD/results/drgs_newscan_a6000_seed42}"
mkdir -p "$DRGS_OUT" "$TORCH_EXTENSIONS_DIR" .cache/drgs_newscan

if [[ -x .cache/drgs_final/env/bin/python ]]; then
    python="$PWD/.cache/drgs_final/env/bin/python"
else
    python="$PWD/.cache/drgs_newscan/env/bin/python"
    if [[ ! -x "$python" ]]; then
        "$base_python" -m venv --system-site-packages .cache/drgs_newscan/env
    fi
fi
test -x "$CUDA_HOME/bin/nvcc"
command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null

"$python" - <<'PY'
import importlib.util
import subprocess
import sys

import torch

assert str(torch.__version__) == "2.9.1+cu128", f"Expected PyTorch 2.9.1+cu128, got {torch.__version__}"
assert torch.cuda.is_available(), "CUDA-enabled PyTorch is required"
required = {
    "cv2": "opencv-python-headless", "open3d": "open3d", "plyfile": "plyfile",
    "trimesh": "trimesh", "zstandard": "zstandard", "ninja": "ninja",
    "splines": "splines==0.3.3",
}
missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
if importlib.util.find_spec("pycolmap") is None:
    missing.append("pycolmap==4.2.1")
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
if importlib.util.find_spec("fused_ssim") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation",
                    "git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38"],
                   check=True)
PY

exec "$python" -u scripts/drgs_final/newscan.py run --out "$DRGS_OUT" "$@"
