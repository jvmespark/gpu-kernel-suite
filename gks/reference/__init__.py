"""Reference PyTorch implementations."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def sgemm_tiled(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return A @ B


def sgemm_wmma(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # FP16 inputs, FP32 accumulator/output.
    return (A.float() @ B.float()).float()


def softmax(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x, dim=-1)


def rmsnorm(x: torch.Tensor, gain: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x * rms
    if gain is not None:
        y = y * gain
    return y


def fused_softmax_rmsnorm(
    x: torch.Tensor, gain: torch.Tensor | None = None, eps: float = 1e-6
) -> torch.Tensor:
    return F.softmax(rmsnorm(x, gain, eps), dim=-1)


def flash_attention_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    *, softmax_scale: float | None = None, causal: bool = False,
):
    """Returns (O, lse). Shapes: q, k, v = [B, H, S, D]; O = [B, H, S, D]; lse = [B, H, S]."""
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    qf = q.float()
    kf = k.float()
    vf = v.float()
    scores = (qf @ kf.transpose(-2, -1)) * softmax_scale  # [B, H, S, S]
    if causal:
        S = scores.shape[-1]
        mask = torch.triu(torch.ones(S, S, device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    # Numerically stable softmax with log-sum-exp.
    m = scores.max(dim=-1, keepdim=True).values
    m_safe = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    e = torch.exp(scores - m_safe)
    e = torch.where(torch.isinf(m).expand_as(e), torch.zeros_like(e), e)
    l = e.sum(dim=-1, keepdim=True)
    p = e / l.clamp(min=1e-30)
    out = (p @ vf).to(q.dtype)
    lse = (m_safe.squeeze(-1) + torch.log(l.clamp(min=1e-30).squeeze(-1))).float()
    # For all-masked rows, lse should be -inf.
    lse = torch.where(l.squeeze(-1) > 0, lse, torch.full_like(lse, float("-inf")))
    return out, lse


def quantize_per_row(x: torch.Tensor):
    """Per-row symmetric INT8. Returns (q [int8], scale [float32])."""
    flat = x.reshape(-1, x.shape[-1])
    amax = flat.abs().max(dim=-1).values
    scale = torch.clamp(amax / 127.0, min=1e-12)
    q = torch.round(flat / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.reshape(x.shape), scale


def dequantize_per_row(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    flat = q.reshape(-1, q.shape[-1]).float()
    out = flat * scale.unsqueeze(-1)
    return out.reshape(q.shape)
