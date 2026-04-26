#!/usr/bin/env bash
# scripts/setup.sh
#
# One-shot environment setup. Creates a venv, installs everything, runs the
# fast subset of tests. Designed for fresh clones on a Linux box with a CUDA
# toolkit on PATH.
#
# Usage:
#   scripts/setup.sh                   # full setup
#   scripts/setup.sh --no-cuda         # skip CUDA build, install Triton/Pallas only

set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR=".venv"
NO_CUDA=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-cuda)  NO_CUDA=1; shift ;;
        --venv)     VENV_DIR="$2"; shift 2 ;;
        *)          echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

if ! command -v python3 >/dev/null; then
    echo "python3 not found" >&2; exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
    echo ">> creating venv at $VENV_DIR"
    python3 -m venv "$VENV_DIR"
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel

if [[ "$NO_CUDA" -eq 1 ]]; then
    bash scripts/build.sh --no-cuda
else
    bash scripts/build.sh
fi

echo ">> running fast tests"
pytest -q tests/test_profile.py
echo ">> setup ok"
echo
echo "to activate the env in your shell:  source $VENV_DIR/bin/activate"
