"""GPU Kernel Suite."""

from __future__ import annotations

import os
from typing import Literal

__version__ = "0.1.0"

Backend = Literal["cuda", "triton", "pallas"]


def _default_backend() -> Backend:
    b = os.environ.get("GKS_BACKEND", "cuda").lower()
    if b not in ("cuda", "triton", "pallas"):
        raise ValueError(f"GKS_BACKEND={b!r} not in {{cuda, triton, pallas}}")
    return b  # type: ignore[return-value]


def _resolve(name: str, backend: Backend | None):
    """Look up `name` on the chosen backend submodule and return the callable."""
    backend = backend or _default_backend()
    if backend == "cuda":
        from . import cuda as mod
    elif backend == "triton":
        from . import triton as mod  # type: ignore[no-redef]
    elif backend == "pallas":
        from . import pallas as mod  # type: ignore[no-redef]
    else:
        raise ValueError(backend)
    fn = getattr(mod, name, None)
    if fn is None:
        raise NotImplementedError(f"backend {backend!r} does not implement {name!r}")
    return fn


# ---- Kernel facades ---------------------------------------------------------

def sgemm_tiled(A, B, *, backend: Backend | None = None):
    """C = A @ B for FP32 inputs. Tiled implementation with double-buffered cp.async."""
    return _resolve("sgemm_tiled", backend)(A, B)


def sgemm_wmma(A, B, *, backend: Backend | None = None):
    """C = A @ B with FP16 inputs and FP32 accumulation, using Tensor Cores."""
    return _resolve("sgemm_wmma", backend)(A, B)


def softmax(x, *, backend: Backend | None = None):
    """Online softmax along the last axis."""
    return _resolve("softmax", backend)(x)


def rmsnorm(x, gain=None, eps: float = 1e-6, *, backend: Backend | None = None):
    """RMSNorm along the last axis."""
    return _resolve("rmsnorm", backend)(x, gain, eps)


def fused_softmax_rmsnorm(x, gain=None, eps: float = 1e-6, *, backend: Backend | None = None):
    """y = softmax(rmsnorm(x, gain, eps)) along the last axis, in one kernel."""
    return _resolve("fused_softmax_rmsnorm", backend)(x, gain, eps)


def flash_attention_fwd(
    q, k, v, *, softmax_scale: float | None = None, causal: bool = False,
    backend: Backend | None = None,
):
    """FlashAttention v1 forward.

    Returns ``(O, lse)`` where ``O`` has the same shape as ``q`` and ``lse`` has
    shape ``q.shape[:-1]``.
    """
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    return _resolve("flash_attention_fwd", backend)(
        q, k, v, softmax_scale=softmax_scale, causal=causal
    )


def quantize_per_row(x, *, backend: Backend | None = None):
    """Per-row symmetric INT8 quantization. Returns (q, scale)."""
    return _resolve("quantize_per_row", backend)(x)


def dequantize_per_row(q, scale, *, backend: Backend | None = None):
    """Inverse of `quantize_per_row`."""
    return _resolve("dequantize_per_row", backend)(q, scale)


__all__ = [
    "sgemm_tiled",
    "sgemm_wmma",
    "softmax",
    "rmsnorm",
    "fused_softmax_rmsnorm",
    "flash_attention_fwd",
    "quantize_per_row",
    "dequantize_per_row",
]
