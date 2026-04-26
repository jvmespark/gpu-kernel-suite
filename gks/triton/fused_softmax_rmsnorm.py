"""Triton fused `softmax(rmsnorm(x, gain, eps))`."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    X, G, Y,
    n_cols, eps,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    HAS_GAIN: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < n_cols
    x_ptr = X + row * stride_xm + offs * stride_xn
    x = tl.load(x_ptr, mask=mask, other=0.0)
    ss = tl.sum(x * x, axis=0)
    rms = 1.0 / tl.sqrt(ss / n_cols + eps)
    if HAS_GAIN:
        g = tl.load(G + offs, mask=mask, other=0.0)
        n = x * rms * g
    else:
        n = x * rms
    n = tl.where(mask, n, -float("inf"))
    m = tl.max(n, axis=0)
    e = tl.exp(n - m)
    e = tl.where(mask, e, 0.0)
    l = tl.sum(e, axis=0)
    y_ptr = Y + row * stride_ym + offs * stride_yn
    tl.store(y_ptr, e / l, mask=mask)


def fused_softmax_rmsnorm(
    x: torch.Tensor, gain: torch.Tensor | None = None, eps: float = 1e-6
) -> torch.Tensor:
    assert x.is_cuda and x.dtype == torch.float32
    orig = x.shape
    n_cols = orig[-1]
    x2 = x.reshape(-1, n_cols).contiguous()
    y2 = torch.empty_like(x2)
    has_gain = gain is not None
    if has_gain:
        gain = gain.contiguous()
    BLOCK_N = triton.next_power_of_2(n_cols)
    if BLOCK_N > 16384:
        raise NotImplementedError("Triton fused softmax+rmsnorm requires cols <= 16384")
    num_warps = 4 if BLOCK_N <= 1024 else (8 if BLOCK_N <= 4096 else 16)
    _fused_kernel[(x2.shape[0],)](
        x2, gain if has_gain else x2, y2,
        n_cols, eps,
        x2.stride(0), x2.stride(1),
        y2.stride(0), y2.stride(1),
        HAS_GAIN=has_gain,
        BLOCK_N=BLOCK_N, num_warps=num_warps,
    )
    return y2.reshape(orig)
