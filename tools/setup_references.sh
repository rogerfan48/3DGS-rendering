#!/bin/bash
# Builds the renderers this project is compared with, in third_party/: the official rasterizer, gsplat and FlashGS.
# Needs git, uv (https://docs.astral.sh/uv) and the CUDA toolkit. Takes ~7 GB. Safe to run again.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); T=$ROOT/third_party; PY=$T/venv/bin/python
mkdir -p "$T" && cd "$T"
export UV_PYTHON_INSTALL_DIR=$T/python CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.3} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-12.0}
# The sources predate GCC 15, CUDA 13 and PyTorch 2.14: compat.h restores what those removed, and PyTorch's headers need C++20.
export NVCC_PREPEND_FLAGS="-include $ROOT/tools/compat.h" CFLAGS="-include cstdint" CXXFLAGS="-include cstdint"

[ -x "$PY" ] || uv venv --python 3.12 --managed-python venv
uv pip install --python "$PY" --extra-index-url https://download.pytorch.org/whl/cu130 \
    torch==2.14.1+cu130 numpy==2.5.5 pillow plyfile imageio imageio-ffmpeg setuptools==78.1.0 wheel ninja packaging

clone() {  # <folder> <repository> <commit>
    [ -d "$1" ] || git clone "$2" "$1"
    git -C "$1" checkout -q "$3" && git -C "$1" submodule update --init --recursive
}
unpack() { rm -rf "$2"; mkdir -p "$2"; "$PY" -m zipfile -e "$1"/dist/*.whl "$2"; }

clone official https://github.com/graphdeco-inria/diff-gaussian-rasterization.git 59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d
(cd official && "$PY" setup.py -q bdist_wheel) && unpack official "$T/site-official"

clone FlashGS https://github.com/InternLandMark/FlashGS.git cdfc4e4002318423eda356eed02df8e01fa32cb6
(cd FlashGS && git checkout -q -- csrc && git apply "$ROOT/tools/flashgs.patch" && sed 's/-std=c++17/-std=c++20/' setup.py > setup_cxx20.py &&
    "$PY" setup_cxx20.py -q bdist_wheel) && unpack FlashGS "$T/site-flashgs"

NVCC_APPEND_FLAGS="-std=c++20" uv pip install --python "$PY" --no-build-isolation --no-binary gsplat gsplat==1.5.3
echo "done: third_party/{site-official,site-flashgs,venv}"
