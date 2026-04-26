"""Triton per-row symmetric INT8 quantize/dequantize."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _quant_kernel(
    X, Y, S,
    n_cols,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < n_cols
    x = tl.load(X + row * stride_xm + offs * stride_xn, mask=mask, other=0.0)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax / 127.0, 1e-12)
    inv = 1.0 / scale
    q = tl.extra.cuda.libdevice.round(x * inv)
    q = tl.minimum(q, 127.0)
    q = tl.maximum(q, -127.0)
    q = q.to(tl.int8)
    tl.store(Y + row * stride_ym + offs * stride_yn, q, mask=mask)
    # Only one thread in the program stores the scale (Triton scalarizes
    # uniform stores automatically, but being explicit is clearer).
    tl.store(S + row, scale)


@triton.jit
def _dequant_kernel(
    X, S, Y,
    n_cols,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < n_cols
    q = tl.load(X + row * stride_xm + offs * stride_xn, mask=mask, other=0)
    s = tl.load(S + row)
    y = q.to(tl.float32) * s
    tl.store(Y + row * stride_ym + offs * stride_yn, y, mask=mask)


def quantize_per_row(x: torch.Tensor):
    assert x.is_cuda and x.dtype == torch.float32
    orig = x.shape
    n_cols = orig[-1]
    x2 = x.reshape(-1, n_cols).contiguous()
    rows = x2.shape[0]
    y2 = torch.empty((rows, n_cols), device=x.device, dtype=torch.int8)
    scale = torch.empty((rows,), device=x.device, dtype=torch.float32)
    BLOCK_N = triton.next_power_of_2(n_cols)
    if BLOCK_N > 16384:
        raise NotImplementedError("Triton quantize requires cols <= 16384")
    num_warps = 4 if BLOCK_N <= 1024 else (8 if BLOCK_N <= 4096 else 16)
    _quant_kernel[(rows,)](
        x2, y2, scale,
        n_cols,
        x2.stride(0), x2.stride(1),
        y2.stride(0), y2.stride(1),
        BLOCK_N=BLOCK_N, num_warps=num_warps,
    )
    return y2.reshape(orig), scale


def dequantize_per_row(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    assert q.is_cuda and q.dtype == torch.int8
    orig = q.shape
    n_cols = orig[-1]
    q2 = q.reshape(-1, n_cols).contiguous()
    rows = q2.shape[0]
    y2 = torch.empty((rows, n_cols), device=q.device, dtype=torch.float32)
    BLOCK_N = triton.next_power_of_2(n_cols)
    if BLOCK_N > 16384:
        raise NotImplementedError("Triton dequantize requires cols <= 16384")
    num_warps = 4 if BLOCK_N <= 1024 else (8 if BLOCK_N <= 4096 else 16)
    _dequant_kernel[(rows,)](
        q2, scale, y2,
        n_cols,
        q2.stride(0), q2.stride(1),
        y2.stride(0), y2.stride(1),
        BLOCK_N=BLOCK_N, num_warps=num_warps,
    )
    return y2.reshape(orig)
