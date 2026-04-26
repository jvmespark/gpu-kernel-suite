"""Per-row INT8 quantize benchmark."""

from __future__ import annotations

from typing import Iterable

import torch

from gks.profile.timing import benchmark
from . import _shapes


def _bench_one(rows, cols, *, backend):
    device = torch.device("cuda")
    x = torch.randn(rows, cols, device=device, dtype=torch.float32)

    if backend == "cuda":
        from gks import cuda
        call = lambda: cuda.quantize_per_row(x)
    elif backend == "triton":
        from gks.triton import quantize_per_row
        call = lambda: quantize_per_row(x)
    elif backend == "torch":
        def call():
            amax = x.abs().max(dim=-1).values
            scale = torch.clamp(amax / 127.0, min=1e-12)
            q = torch.round(x / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            return q, scale
    else:
        raise ValueError(backend)

    for _ in range(3):
        call()
    torch.cuda.synchronize()
    cost = _shapes.quant_cost(rows, cols)
    return benchmark(
        call,
        name="quantize_per_row",
        flops=cost.flops,
        bytes=cost.bytes,
        shape={"rows": rows, "cols": cols},
        backend=backend,
    )


def run(*, backends: Iterable[str], quick: bool = False) -> list[dict]:
    out: list[dict] = []
    if not torch.cuda.is_available():
        return out
    shapes = _shapes.quant_shapes(quick=quick)
    for (rows, cols) in shapes:
        for backend in backends:
            try:
                r = _bench_one(rows, cols, backend=backend)
                out.append(r.as_dict())
            except Exception as e:
                out.append({"name": "quantize_per_row", "backend": backend,
                            "shape": {"rows": rows, "cols": cols}, "error": str(e)})
    return out


if __name__ == "__main__":  # pragma: no cover
    import json, sys
    res = run(backends=["cuda", "triton", "torch"], quick="--quick" in sys.argv)
    print(json.dumps(res, indent=2))
