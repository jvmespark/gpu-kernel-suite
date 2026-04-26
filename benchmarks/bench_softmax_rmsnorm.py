"""Softmax, RMSNorm, and fused kernel benchmarks."""

from __future__ import annotations

from typing import Iterable

import torch

from gks.profile.timing import benchmark
from . import _shapes


def _resolve(name: str, backend: str):
    if backend == "cuda":
        from gks import cuda
        return getattr(cuda, name)
    if backend == "triton":
        from gks import triton as t
        return getattr(t, name)
    if backend == "torch":
        import torch.nn.functional as F
        if name == "softmax":
            return lambda x: F.softmax(x, dim=-1)
        if name == "rmsnorm":
            def _r(x, gain=None, eps=1e-6):
                rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
                y = x * rms
                return y * gain if gain is not None else y
            return _r
        if name == "fused_softmax_rmsnorm":
            def _f(x, gain=None, eps=1e-6):
                rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
                y = x * rms
                if gain is not None:
                    y = y * gain
                return F.softmax(y, dim=-1)
            return _f
    raise ValueError(backend)


def _bench_one(name, rows, cols, *, backend):
    device = torch.device("cuda")
    x = torch.randn(rows, cols, device=device, dtype=torch.float32)
    fn = _resolve(name, backend)
    if name == "softmax":
        call = lambda: fn(x)
        cost = _shapes.softmax_cost(rows, cols)
    elif name == "rmsnorm":
        gain = torch.randn(cols, device=device, dtype=torch.float32)
        call = lambda: fn(x, gain, 1e-6)
        cost = _shapes.rmsnorm_cost(rows, cols)
    else:  # fused
        gain = torch.randn(cols, device=device, dtype=torch.float32)
        call = lambda: fn(x, gain, 1e-6)
        cost = _shapes.fused_cost(rows, cols)
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    return benchmark(
        call,
        name=name,
        flops=cost.flops,
        bytes=cost.bytes,
        shape={"rows": rows, "cols": cols},
        backend=backend,
    )


def run(*, backends: Iterable[str], quick: bool = False) -> list[dict]:
    out: list[dict] = []
    if not torch.cuda.is_available():
        return out
    shapes = _shapes.reduction_shapes(quick=quick)
    for (rows, cols) in shapes:
        for backend in backends:
            for name in ("softmax", "rmsnorm", "fused_softmax_rmsnorm"):
                try:
                    r = _bench_one(name, rows, cols, backend=backend)
                    out.append(r.as_dict())
                except Exception as e:
                    out.append({"name": name, "backend": backend,
                                "shape": {"rows": rows, "cols": cols}, "error": str(e)})
    return out


if __name__ == "__main__":  # pragma: no cover
    import json, sys
    res = run(backends=["cuda", "triton", "torch"], quick="--quick" in sys.argv)
    print(json.dumps(res, indent=2))
