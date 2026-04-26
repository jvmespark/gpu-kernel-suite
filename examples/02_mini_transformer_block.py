"""A tiny transformer block built entirely on `gks` kernels.

implement one decoder block:

    x = x + attention(rmsnorm(x))
    x = x + ffn(rmsnorm(x))

using `gks.rmsnorm`, `gks.flash_attention_fwd`, and `gks.sgemm_wmma`
for the projections. Compare against a pure-PyTorch reference.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import gks


class GksBlock:
    """Decoder block in fp16 for projections, fp32 for norms."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, device, dtype=torch.float16):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.dtype = dtype
        # Random weights for demonstration.
        g = torch.Generator(device=device).manual_seed(42)
        self.W_qkv = torch.randn(d_model, 3 * d_model, generator=g, device=device, dtype=dtype) * (1 / math.sqrt(d_model))
        self.W_o   = torch.randn(d_model, d_model,     generator=g, device=device, dtype=dtype) * (1 / math.sqrt(d_model))
        self.W_up  = torch.randn(d_model, d_ff,        generator=g, device=device, dtype=dtype) * (1 / math.sqrt(d_model))
        self.W_dn  = torch.randn(d_ff, d_model,        generator=g, device=device, dtype=dtype) * (1 / math.sqrt(d_ff))
        self.gamma1 = torch.ones(d_model, device=device, dtype=torch.float32)
        self.gamma2 = torch.ones(d_model, device=device, dtype=torch.float32)

    def __call__(self, x: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        B, S, _ = x.shape
        x_fp32 = x.float()

        # --- Attention ---
        n1 = gks.rmsnorm(x_fp32, gain=self.gamma1).to(self.dtype)        # [B, S, D]
        qkv = gks.sgemm_wmma(n1.reshape(B * S, self.d_model), self.W_qkv)  # [B*S, 3D]
        qkv = qkv.to(self.dtype).reshape(B, S, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].permute(0, 2, 1, 3).contiguous()  # [B, H, S, d_h]
        k = qkv[:, :, 1].permute(0, 2, 1, 3).contiguous()
        v = qkv[:, :, 2].permute(0, 2, 1, 3).contiguous()

        attn_out, _ = gks.flash_attention_fwd(q, k, v, causal=causal)  # [B, H, S, d_h]
        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().reshape(B * S, self.d_model)
        attn_out = gks.sgemm_wmma(attn_out, self.W_o).to(self.dtype).reshape(B, S, self.d_model)

        x = x + attn_out

        # --- FFN ---
        x_fp32 = x.float()
        n2 = gks.rmsnorm(x_fp32, gain=self.gamma2).to(self.dtype)
        h = gks.sgemm_wmma(n2.reshape(B * S, self.d_model), self.W_up).to(self.dtype)
        h = F.gelu(h.float()).to(self.dtype)
        out = gks.sgemm_wmma(h, self.W_dn).to(self.dtype).reshape(B, S, self.d_model)
        x = x + out
        return x


def _reference(x: torch.Tensor, blk: GksBlock, *, causal: bool = True) -> torch.Tensor:
    """Pure-PyTorch reference of the same block. Used to sanity-check."""
    B, S, D = x.shape
    x_fp32 = x.float()

    rms1 = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    n1 = (x_fp32 * rms1 * blk.gamma1).to(blk.dtype)
    qkv = (n1.reshape(B * S, blk.d_model) @ blk.W_qkv).reshape(B, S, 3, blk.n_heads, blk.d_head)
    q = qkv[:, :, 0].permute(0, 2, 1, 3).contiguous()
    k = qkv[:, :, 1].permute(0, 2, 1, 3).contiguous()
    v = qkv[:, :, 2].permute(0, 2, 1, 3).contiguous()
    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    attn_out = attn_out.permute(0, 2, 1, 3).contiguous().reshape(B * S, blk.d_model)
    attn_out = (attn_out @ blk.W_o).to(blk.dtype).reshape(B, S, blk.d_model)
    x = x + attn_out

    x_fp32 = x.float()
    rms2 = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    n2 = (x_fp32 * rms2 * blk.gamma2).to(blk.dtype)
    h = (n2.reshape(B * S, blk.d_model) @ blk.W_up).to(blk.dtype)
    h = F.gelu(h.float()).to(blk.dtype)
    out = (h @ blk.W_dn).to(blk.dtype).reshape(B, S, blk.d_model)
    return x + out


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    device = torch.device("cuda")

    B, S, D = 2, 256, 512
    n_heads = 8
    d_ff = 4 * D

    blk = GksBlock(D, n_heads, d_ff, device=device, dtype=torch.float16)
    g = torch.Generator(device=device).manual_seed(0)
    x = (torch.randn(B, S, D, generator=g, device=device, dtype=torch.float16) * 0.1)

    y_gks = blk(x, causal=True)
    y_ref = _reference(x, blk, causal=True)

    err = (y_gks.float() - y_ref.float()).abs()
    print(f"output shape:        {tuple(y_gks.shape)}")
    print(f"max abs error:       {err.max().item():.4g}")
    print(f"mean abs error:      {err.mean().item():.4g}")
    print(f"output norm (gks):   {y_gks.float().norm().item():.4g}")
    print(f"output norm (ref):   {y_ref.float().norm().item():.4g}")


if __name__ == "__main__":
    main()
