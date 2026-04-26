"""Triton FlashAttention v1 forward pass.

Standard reference port. Each program handles one (batch, head, q_block) and
streams over the K/V dimension, maintaining the running (m, l, O) statistics.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64},  num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64},  num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_stages=2, num_warps=8),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128}, num_stages=3, num_warps=4),
    ],
    key=["S", "D"],
)
@triton.jit
def _flash_attn_fwd_kernel(
    Q, K, V, O, LSE,
    softmax_scale,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_ob, stride_oh, stride_os, stride_od,
    stride_lb, stride_lh, stride_ls,
    B, H, S,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    q_ptr = Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd
    q = tl.load(q_ptr, mask=offs_m[:, None] < S, other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    if CAUSAL:
        last_n = tl.minimum((pid_m + 1) * BLOCK_M, S)
    else:
        last_n = S

    for n0 in range(0, last_n, BLOCK_N):
        cur_n = n0 + offs_n
        k_ptr = K + b * stride_kb + h * stride_kh + cur_n[:, None] * stride_ks + offs_d[None, :] * stride_kd
        v_ptr = V + b * stride_vb + h * stride_vh + cur_n[:, None] * stride_vs + offs_d[None, :] * stride_vd
        k = tl.load(k_ptr, mask=cur_n[:, None] < S, other=0.0)
        v = tl.load(v_ptr, mask=cur_n[:, None] < S, other=0.0)

        # S = Q @ K^T
        s = tl.dot(q, tl.trans(k)) * softmax_scale  # [BLOCK_M, BLOCK_N]
        # Mask out-of-bounds and (optionally) causal.
        s = tl.where(cur_n[None, :] < S, s, -float("inf"))
        if CAUSAL:
            s = tl.where(offs_m[:, None] >= cur_n[None, :], s, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # Guard against rows that are still entirely -inf (e.g. fully masked).
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        p = tl.where(s == -float("inf"), 0.0, p)

        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
        l_i = alpha * l_i + tl.sum(p, axis=1)
        acc = alpha[:, None] * acc + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    inv_l = tl.where(l_i > 0, 1.0 / l_i, 0.0)
    o = acc * inv_l[:, None]

    o_ptr = O + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od
    tl.store(o_ptr, o.to(O.dtype.element_ty), mask=offs_m[:, None] < S)

    lse_val = tl.where(l_i > 0, m_i + tl.log(l_i), -float("inf"))
    lse_ptr = LSE + b * stride_lb + h * stride_lh + offs_m * stride_ls
    tl.store(lse_ptr, lse_val, mask=offs_m < S)


def flash_attention_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    *, softmax_scale: float, causal: bool,
):
    assert q.is_cuda and q.shape == k.shape == v.shape
    assert q.dtype in (torch.float16, torch.bfloat16)
    B, H, S, D = q.shape
    assert D in (32, 64, 128), f"unsupported head dim {D}"
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    o = torch.empty_like(q)
    lse = torch.empty((B, H, S), device=q.device, dtype=torch.float32)
    grid = lambda META: (triton.cdiv(S, META["BLOCK_M"]), B * H)
    _flash_attn_fwd_kernel[grid](
        q, k, v, o, lse,
        float(softmax_scale),
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        B, H, S,
        CAUSAL=causal,
        D=D,
    )
    return o, lse
