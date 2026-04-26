"""Triton online softmax along the last axis.

one block per row, the row fits in registers when `cols <= 8192`, and the whole reduction is a single
`tl.max`/`tl.sum` pair. used as a baseline.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    X, Y,
    n_cols,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < n_cols
    x_ptr = X + row * stride_xm + offs * stride_xn
    y_ptr = Y + row * stride_ym + offs * stride_yn
    x = tl.load(x_ptr, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    l = tl.sum(e, axis=0)
    tl.store(y_ptr, e / l, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.dtype == torch.float32
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    x2 = x.reshape(-1, n_cols).contiguous()
    y2 = torch.empty_like(x2)
    BLOCK_N = triton.next_power_of_2(n_cols)
    if BLOCK_N > 16384:
        raise NotImplementedError("Triton softmax requires cols <= 16384 (got %d)" % n_cols)
    num_warps = 4 if BLOCK_N <= 1024 else (8 if BLOCK_N <= 4096 else 16)
    _softmax_kernel[(x2.shape[0],)](
        x2, y2, n_cols,
        x2.stride(0), x2.stride(1),
        y2.stride(0), y2.stride(1),
        BLOCK_N=BLOCK_N, num_warps=num_warps,
    )
    return y2.reshape(orig_shape)
