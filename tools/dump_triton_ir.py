"""Dump Triton IR (ttir, ttgir, ptx) and PyTorch CUDA SASS for inspection.

Triton compiles each kernel for a specific signature; instantiate the
softmax / rmsnorm / fused / flash-attention kernels with representative
shapes and write each compilation stage to ``ir_dumps/``.

Run this and then `cat ir_dumps/softmax.ttgir | head -100` to see the
warp-shuffle reduction lowered to PTX.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch


def _write(name: str, ir_kind: str, content: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.{ir_kind}"
    p.write_text(content)
    print(f"  {p}  ({len(content)} bytes)")


def dump_softmax(out_dir: Path):
    from gks.triton.softmax import _softmax_kernel
    print("softmax:")
    x = torch.randn(8, 1024, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    BLOCK_N = 1024
    # Compile and pull out IR via Triton's compiler API.
    compiled = _softmax_kernel.warmup(
        x, y, x.shape[1],
        x.stride(0), x.stride(1), y.stride(0), y.stride(1),
        BLOCK_N=BLOCK_N, num_warps=4, grid=(8,),
    )
    for stage in ("ttir", "ttgir", "ptx"):
        ir = compiled.asm.get(stage, "")
        if ir:
            _write("softmax", stage, ir, out_dir)


def dump_rmsnorm(out_dir: Path):
    from gks.triton.rmsnorm import _rmsnorm_kernel
    print("rmsnorm:")
    x = torch.randn(8, 1024, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    g = torch.randn(1024, device="cuda", dtype=torch.float32)
    BLOCK_N = 1024
    compiled = _rmsnorm_kernel.warmup(
        x, g, y, x.shape[1], 1e-6,
        x.stride(0), x.stride(1), y.stride(0), y.stride(1),
        HAS_GAIN=True, BLOCK_N=BLOCK_N, num_warps=4, grid=(8,),
    )
    for stage in ("ttir", "ttgir", "ptx"):
        ir = compiled.asm.get(stage, "")
        if ir:
            _write("rmsnorm", stage, ir, out_dir)


def dump_fused(out_dir: Path):
    from gks.triton.fused_softmax_rmsnorm import _fused_kernel
    print("fused_softmax_rmsnorm:")
    x = torch.randn(8, 1024, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    g = torch.randn(1024, device="cuda", dtype=torch.float32)
    BLOCK_N = 1024
    compiled = _fused_kernel.warmup(
        x, g, y, x.shape[1], 1e-6,
        x.stride(0), x.stride(1), y.stride(0), y.stride(1),
        HAS_GAIN=True, BLOCK_N=BLOCK_N, num_warps=4, grid=(8,),
    )
    for stage in ("ttir", "ttgir", "ptx"):
        ir = compiled.asm.get(stage, "")
        if ir:
            _write("fused_softmax_rmsnorm", stage, ir, out_dir)


def dump_flash_attention(out_dir: Path):
    from gks.triton.flash_attention import _flash_attn_fwd_kernel
    print("flash_attention_fwd:")
    B, H, S, D = 1, 4, 256, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q); v = torch.randn_like(q)
    o = torch.empty_like(q); lse = torch.empty(B, H, S, device="cuda", dtype=torch.float32)
    compiled = _flash_attn_fwd_kernel.warmup(
        q, k, v, o, lse, D ** -0.5,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        B, H, S,
        CAUSAL=True,
        BLOCK_M=64, BLOCK_N=64, D=D,
        num_warps=4, num_stages=3,
        grid=(S // 64, B * H),
    )
    for stage in ("ttir", "ttgir", "ptx"):
        ir = compiled.asm.get(stage, "")
        if ir:
            _write("flash_attention_fwd", stage, ir, out_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="ir_dumps")
    p.add_argument("--kernel", choices=["softmax", "rmsnorm", "fused", "flash", "all"], default="all")
    args = p.parse_args()
    out_dir = Path(args.out_dir)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required to compile Triton kernels")
    if args.kernel in ("softmax", "all"):    dump_softmax(out_dir)
    if args.kernel in ("rmsnorm", "all"):    dump_rmsnorm(out_dir)
    if args.kernel in ("fused", "all"):      dump_fused(out_dir)
    if args.kernel in ("flash", "all"):      dump_flash_attention(out_dir)


if __name__ == "__main__":
    main()
