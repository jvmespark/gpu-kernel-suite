"""Builds the `_gks_cuda` C++/CUDA extension via PyTorch's CUDAExtension."""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).parent
SRC = ROOT / "csrc" / "src"
INCLUDE = ROOT / "csrc" / "include"
BINDINGS = ROOT / "csrc" / "bindings"

SKIP = os.environ.get("GKS_SKIP_CUDA_BUILD", "0") == "1"


def _ext_modules():
    if SKIP:
        return []
    try:
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension  # noqa: F401
    except ImportError:
        return []

    cuda_sources = sorted(str(p) for p in SRC.glob("*.cu"))
    cpp_sources = [str(BINDINGS / "pybind.cpp")]

    nvcc_flags = [
        "-O3",
        "-std=c++17",
        "--use_fast_math",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        # Build a fat binary covering Ampere (sm_80, A100), Ada (sm_89), and Hopper (sm_90).
        # `cp.async` is sm_80+; WMMA fp16 is sm_70+ but the shapes assume sm_80 ldmatrix.
        "-gencode=arch=compute_80,code=sm_80",
        "-gencode=arch=compute_89,code=sm_89",
        "-gencode=arch=compute_90,code=sm_90",
        # Surface ptxas register / stall info on `-DGKS_VERBOSE_PTXAS=1` builds.
    ]
    if os.environ.get("GKS_VERBOSE_PTXAS", "0") == "1":
        nvcc_flags += ["-Xptxas", "-v,-warn-spills"]

    cxx_flags = ["-O3", "-std=c++17", "-fvisibility=hidden"]

    return [
        CUDAExtension(
            name="gks._gks_cuda",
            sources=cpp_sources + cuda_sources,
            include_dirs=[str(INCLUDE)],
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        )
    ]


def _cmdclass():
    if SKIP:
        return {}
    try:
        from torch.utils.cpp_extension import BuildExtension
    except ImportError:
        return {}
    return {"build_ext": BuildExtension}


setup(
    ext_modules=_ext_modules(),
    cmdclass=_cmdclass(),
)
