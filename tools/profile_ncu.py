#!/usr/bin/env python3
"""Convenience wrapper around `ncu` and `nsys` for the GKS benchmarks.

Examples:

    # Detailed metrics for the FlashAttention CUDA kernel:
    python tools/profile_ncu.py --kernel flash --backend cuda --shape 2,8,1024,64

    # Nsys timeline for the full bench run:
    python tools/profile_ncu.py --nsys --bench-script benchmarks/run_all.py --quick

- GEMM kernels report tensor-core utilization and dram throughput
- reduction kernels report achieved occupancy and shared bank-conflict counters
- flash-attention reports both.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


_NCU_METRICS_GEMM = ",".join([
    "sm__cycles_elapsed.avg.per_second",
    "sm__pipe_tensor_op_hmma_cycles_active.sum.pct_of_peak_sustained_active",
    "sm__pipe_fma_cycles_active.sum.pct_of_peak_sustained_active",
    "dram__bytes.sum.per_second",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
    "smsp__average_warp_latency_per_inst_issued.ratio",
])

_NCU_METRICS_REDUCE = ",".join([
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1tex__data_bank_conflicts_pipe_lsu.sum",
    "dram__bytes.sum.per_second",
    "smsp__inst_executed_pipe_xu.avg.per_cycle_active",
])

_NCU_METRICS_ATTN = _NCU_METRICS_GEMM + "," + _NCU_METRICS_REDUCE


_KERNELS = {
    "sgemm":   ("benchmarks/bench_sgemm.py",            _NCU_METRICS_GEMM),
    "softmax": ("benchmarks/bench_softmax_rmsnorm.py",  _NCU_METRICS_REDUCE),
    "fused":   ("benchmarks/bench_softmax_rmsnorm.py",  _NCU_METRICS_REDUCE),
    "flash":   ("benchmarks/bench_flash_attention.py",  _NCU_METRICS_ATTN),
    "quant":   ("benchmarks/bench_quantize.py",         _NCU_METRICS_REDUCE),
}


def _which(name: str) -> str | None:
    from shutil import which
    return which(name)


def run_ncu(kernel: str, extra: list[str]) -> int:
    if kernel not in _KERNELS:
        raise SystemExit(f"unknown kernel {kernel!r}; pick from {list(_KERNELS)}")
    script, metrics = _KERNELS[kernel]
    ncu = _which("ncu")
    if ncu is None:
        raise SystemExit("`ncu` not found in PATH; install Nsight Compute")
    out_dir = Path("results"); out_dir.mkdir(exist_ok=True)
    rep = out_dir / f"ncu_{kernel}.ncu-rep"
    cmd = [
        ncu,
        "--set", "full",
        "--metrics", metrics,
        "--target-processes", "all",
        "-f", "-o", str(rep),
        sys.executable, script, "--quick", *extra,
    ]
    print("$", " ".join(shlex.quote(c) for c in cmd))
    return subprocess.call(cmd)


def run_nsys(extra: list[str]) -> int:
    nsys = _which("nsys")
    if nsys is None:
        raise SystemExit("`nsys` not found in PATH; install Nsight Systems")
    out_dir = Path("results"); out_dir.mkdir(exist_ok=True)
    rep = out_dir / "nsys_bench"
    cmd = [
        nsys, "profile",
        "--trace=cuda,nvtx,osrt",
        "--cuda-memory-usage=true",
        "--stats=true",
        "-o", str(rep),
        sys.executable, "benchmarks/run_all.py", "--quick", *extra,
    ]
    print("$", " ".join(shlex.quote(c) for c in cmd))
    return subprocess.call(cmd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", choices=list(_KERNELS.keys()), default="flash")
    p.add_argument("--nsys", action="store_true",
                   help="run nsys (timeline) instead of ncu (metrics)")
    args, extra = p.parse_known_args()
    if args.nsys:
        sys.exit(run_nsys(extra))
    sys.exit(run_ncu(args.kernel, extra))


if __name__ == "__main__":
    main()
