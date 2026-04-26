"""CUDA backend. Thin wrappers around the pybind11 extension `_gks_cuda`."""

from __future__ import annotations

import importlib
from typing import Any

import torch

_ext: Any | None = None
_load_error: Exception | None = None


def _load():
    global _ext, _load_error
    if _ext is not None:
        return _ext
    if _load_error is not None:
        raise RuntimeError(
            "gks CUDA extension failed to import. Rebuild with "
            "`pip install -e .` (and a working CUDA toolkit) to enable."
        ) from _load_error
    try:
        _ext = importlib.import_module("gks._gks_cuda")
    except ImportError as e:
        _load_error = e
        raise RuntimeError(
            "gks._gks_cuda is not built. Run `pip install -e .` with a CUDA "
            "toolkit available, or set GKS_BACKEND=triton/pallas."
        ) from e
    return _ext


def sgemm_tiled(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return _load().sgemm_tiled(A.contiguous(), B.contiguous())


def sgemm_wmma(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return _load().sgemm_wmma(A.contiguous(), B.contiguous())


def softmax(x: torch.Tensor) -> torch.Tensor:
    return _load().softmax(x.contiguous())


def rmsnorm(x: torch.Tensor, gain: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    return _load().rmsnorm(x.contiguous(), gain.contiguous() if gain is not None else None, float(eps))


def fused_softmax_rmsnorm(
    x: torch.Tensor, gain: torch.Tensor | None = None, eps: float = 1e-6
) -> torch.Tensor:
    return _load().fused_softmax_rmsnorm(
        x.contiguous(), gain.contiguous() if gain is not None else None, float(eps)
    )


def flash_attention_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    *, softmax_scale: float, causal: bool,
):
    o, lse = _load().flash_attention_fwd(
        q.contiguous(), k.contiguous(), v.contiguous(), float(softmax_scale), bool(causal)
    )
    return o, lse


def quantize_per_row(x: torch.Tensor):
    q, s = _load().quantize_per_row(x.contiguous())
    return q, s


def dequantize_per_row(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return _load().dequantize_per_row(x.contiguous(), scale.contiguous())
