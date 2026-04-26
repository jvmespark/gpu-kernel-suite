"""Quickstart: call each kernel from the top-level `gks` package.

Run with:
    python examples/01_quickstart.py
or:
    GKS_BACKEND=triton python examples/01_quickstart.py
"""

from __future__ import annotations

import torch

import gks


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")

    device = torch.device("cuda")
    print(f"backend: {gks._default_backend()}, device: {torch.cuda.get_device_name(0)}")
    print()

    # SGEMM (FP32)
    A = torch.randn(1024, 768, device=device, dtype=torch.float32)
    B = torch.randn(768, 512,  device=device, dtype=torch.float32)
    C = gks.sgemm_tiled(A, B)
    print(f"sgemm_tiled:           A {tuple(A.shape)} @ B {tuple(B.shape)}  -> C {tuple(C.shape)}")

    # SGEMM (FP16 inputs, FP32 output via Tensor Cores)
    Ah = A.half(); Bh = B.half()
    Ch = gks.sgemm_wmma(Ah, Bh)
    print(f"sgemm_wmma:            A fp16 @ B fp16 -> C {Ch.dtype}")

    # Softmax / RMSNorm / fused
    x = torch.randn(8, 4096, device=device, dtype=torch.float32)
    y_softmax = gks.softmax(x)
    y_rms = gks.rmsnorm(x, eps=1e-6)
    gain = torch.randn(4096, device=device, dtype=torch.float32)
    y_fused = gks.fused_softmax_rmsnorm(x, gain=gain, eps=1e-6)
    print(f"softmax:               row-sums = {y_softmax.sum(-1).mean().item():.6f}  (should be ~1)")
    print(f"rmsnorm:               first row rms = {y_rms[0].pow(2).mean().sqrt().item():.4f}")
    print(f"fused_softmax_rmsnorm: row-sums = {y_fused.sum(-1).mean().item():.6f}  (should be ~1)")

    # FlashAttention forward
    B_, H, S, D = 2, 8, 1024, 64
    g = torch.Generator(device=device).manual_seed(0)
    q = torch.randn(B_, H, S, D, generator=g, device=device, dtype=torch.float16) * 0.1
    k = torch.randn(B_, H, S, D, generator=g, device=device, dtype=torch.float16) * 0.1
    v = torch.randn(B_, H, S, D, generator=g, device=device, dtype=torch.float16) * 0.1
    O, lse = gks.flash_attention_fwd(q, k, v, causal=True)
    print(f"flash_attention_fwd:   O {tuple(O.shape)}  lse {tuple(lse.shape)}")

    # INT8 quantize / dequantize
    qi8, scale = gks.quantize_per_row(x)
    yhat = gks.dequantize_per_row(qi8, scale)
    err = (x - yhat).abs().max().item()
    print(f"quantize_per_row:      max round-trip err = {err:.4g}")


if __name__ == "__main__":
    main()
