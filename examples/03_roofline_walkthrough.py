"""End-to-end roofline walkthrough on one kernel.

Runs the fused softmax+rmsnorm kernel across a sweep of column counts,
prints the measured (ms / TFLOPS / GB/s / FLOP-byte) per shape, and
classifies each as memory-bound vs compute-bound vs balanced.
"""

from __future__ import annotations

import torch

import gks
from gks.profile.timing import benchmark
from gks.profile.roofline import device_peak_for_current_gpu, classify
from benchmarks._shapes import fused_cost


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    device = torch.device("cuda")
    peak = device_peak_for_current_gpu()
    print(f"device:    {peak.name}")
    print(f"FP32 peak: {peak.peak_tflops_fp32:.1f} TFLOPS")
    print(f"HBM peak:  {peak.peak_bw_gbps:.0f} GB/s")
    print(f"ridge intensity (fp32): {peak.ridge_intensity_fp32:.2f} FLOP/byte\n")

    rows = 4096
    cols_sweep = [256, 512, 1024, 2048, 4096, 8192]

    print(f"{'cols':>6} {'ms':>8} {'TFLOPS':>8} {'GB/s':>8} {'FLOP/B':>8}  bound")
    print("-" * 55)
    for cols in cols_sweep:
        x = torch.randn(rows, cols, device=device, dtype=torch.float32)
        gain = torch.randn(cols, device=device, dtype=torch.float32)
        # Warmup.
        for _ in range(3):
            gks.fused_softmax_rmsnorm(x, gain=gain)
        torch.cuda.synchronize()

        cost = fused_cost(rows, cols)
        r = benchmark(
            lambda: gks.fused_softmax_rmsnorm(x, gain=gain),
            name="fused_softmax_rmsnorm",
            flops=cost.flops, bytes=cost.bytes,
            shape={"rows": rows, "cols": cols},
            backend=gks._default_backend(),
        )
        cls = classify(r.intensity, peak)
        print(f"{cols:>6} {r.median_ms:>8.3f} {r.tflops:>8.1f} {r.gbps:>8.0f} {r.intensity:>8.2f}  {cls}")


if __name__ == "__main__":
    main()
