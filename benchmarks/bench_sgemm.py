"""SGEMM benchmark.

Compares CUDA, Triton, and PyTorch (cuBLAS) on a sweep of GEMM shapes.
"""

from __future__ import annotations

from typing import Iterable

import torch

from gks.profile.timing import benchmark
from . import _shapes


def _bench_one(M, N, K, *, backend: str, dtype: torch.dtype):
    device = torch.device("cuda")
    A = torch.randn(M, K, device=device, dtype=dtype)
    B = torch.randn(K, N, device=device, dtype=dtype)

    if backend == "cuda" and dtype == torch.float32:
        from gks import cuda
        fn_call = lambda: cuda.sgemm_tiled(A, B)
    elif backend == "cuda" and dtype == torch.float16:
        from gks import cuda
        fn_call = lambda: cuda.sgemm_wmma(A, B)
    elif backend == "triton" and dtype == torch.float32:
        from gks.triton import sgemm_tiled
        fn_call = lambda: sgemm_tiled(A, B)
    elif backend == "triton" and dtype == torch.float16:
        from gks.triton import sgemm_wmma
        fn_call = lambda: sgemm_wmma(A, B)
    elif backend == "torch":
        fn_call = lambda: torch.matmul(A, B)
    else:
        raise ValueError((backend, dtype))

    # Warmup the buffer.
    for _ in range(3):
        fn_call()
    torch.cuda.synchronize()

    cost = _shapes.sgemm_cost(M, N, K, dtype_bytes=2 if dtype == torch.float16 else 4,
                              out_bytes=4 if dtype == torch.float16 else 4)
    return benchmark(
        fn_call,
        name=f"sgemm_{'fp16' if dtype == torch.float16 else 'fp32'}",
        flops=cost.flops,
        bytes=cost.bytes,
        shape={"M": M, "N": N, "K": K, "dtype": str(dtype).replace("torch.", "")},
        backend=backend,
    )


def run(*, backends: Iterable[str], quick: bool = False) -> list[dict]:
    out: list[dict] = []
    if not torch.cuda.is_available():
        return out
    shapes = _shapes.sgemm_shapes(quick=quick)
    for (M, N, K) in shapes:
        for backend in backends:
            try:
                # FP32 path
                r = _bench_one(M, N, K, backend=backend, dtype=torch.float32)
                out.append(r.as_dict())
            except Exception as e:
                out.append({"name": "sgemm_fp32", "backend": backend,
                            "shape": {"M": M, "N": N, "K": K}, "error": str(e)})
            try:
                r = _bench_one(M, N, K, backend=backend, dtype=torch.float16)
                out.append(r.as_dict())
            except Exception as e:
                out.append({"name": "sgemm_fp16", "backend": backend,
                            "shape": {"M": M, "N": N, "K": K}, "error": str(e)})
    return out


if __name__ == "__main__":  # pragma: no cover
    import json, sys
    res = run(backends=["cuda", "triton", "torch"], quick="--quick" in sys.argv)
    print(json.dumps(res, indent=2))
