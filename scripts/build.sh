#!/usr/bin/env bash
# scripts/build.sh
#
# Build and install the package in editable mode, including the CUDA
# extension. Use `--no-cuda` to skip the native build (Triton/Pallas only).
#
# Usage:
#   scripts/build.sh                      # full build
#   scripts/build.sh --no-cuda            # Python-only install
#   scripts/build.sh --arch 90            # build for sm_90 only
#   scripts/build.sh --verbose-ptxas      # pass -Xptxas -v to nvcc
#
set -euo pipefail

cd "$(dirname "$0")/.."

NO_CUDA=0
VERBOSE_PTXAS=0
ARCH=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-cuda)        NO_CUDA=1; shift ;;
        --verbose-ptxas)  VERBOSE_PTXAS=1; shift ;;
        --arch)           ARCH="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,15p' "$0"; exit 0 ;;
        *)
            echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ "$NO_CUDA" -eq 1 ]]; then
    export GKS_SKIP_CUDA_BUILD=1
    echo ">> skipping CUDA build (GKS_SKIP_CUDA_BUILD=1)"
fi

if [[ "$VERBOSE_PTXAS" -eq 1 ]]; then
    export GKS_VERBOSE_PTXAS=1
    echo ">> ptxas verbose enabled"
fi

if [[ -n "$ARCH" ]]; then
    export TORCH_CUDA_ARCH_LIST="${ARCH%.*}.${ARCH#*.}"
    echo ">> building for arch ${TORCH_CUDA_ARCH_LIST}"
fi

echo ">> pip install -e .[dev]"
pip install -e ".[dev]"

echo ">> verifying install"
python -c "import gks; print('gks', gks.__version__, 'ok')"

if [[ "$NO_CUDA" -eq 0 ]]; then
    python -c "from gks import cuda; cuda._load(); print('CUDA extension loaded ok')"
fi
