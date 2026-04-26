"""FlashAttention forward benchmark."""

from __future__ import annotations

from typing import Iterable

import torch

from gks.profile.timing import benchmark
from . import _shapes


def _bench_one(B, H, S, D, *, causal, backend):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(0)
    q = torch.randn(B, H, S, D, generator=g, device=device, dtype=torch.float16) * 0.1
    k = torch.randn(B, H, S, D, generator=g, device=device, dtype=torch.float16) * 0.1
    v = torch.randn(B, H, S, D, generator=g, device=device, dtype=torch.float16) * 0.1
    scale = D ** -0.5

    if backend == "cuda":
        from gks import cuda
        call = lambda: cuda.flash_attention_fwd(q, k, v, softmax_scale=scale, causal=causal)
    elif backend == "triton":
        from gks.triton import flash_attention_fwd
        call = lambda: flash_attention_fwd(q, k, v, softmax_scale=scale, causal=causal)
    elif backend == "torch":
        # Use PyTorch's SDPA as an upper-bound reference.
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        call = lambda: sdpa(q, k, v, is_causal=causal, scale=scale)
    else:
        raise ValueError(backend)

    for _ in range(3):
        call()
    torch.cuda.synchronize()

    cost = _shapes.attention_cost(B, H, S, D, causal=causal)
    return benchmark(
        call,
        name="flash_attention_fwd",
        flops=cost.flops,
        bytes=cost.bytes,
        shape={"B": B, "H": H, "S": S, "D": D, "causal": causal},
        backend=backend,
    )


def run(*, backends: Iterable[str], quick: bool = False) -> list[dict]:
    out: list[dict] = []
    if not torch.cuda.is_available():
        return out
    shapes = _shapes.attention_shapes(quick=quick)
    for (B, H, S, D) in shapes:
        for causal in (False, True):
            for backend in backends:
                try:
                    r = _bench_one(B, H, S, D, causal=causal, backend=backend)
                    out.append(r.as_dict())
                except Exception as e:
                    out.append({"name": "flash_attention_fwd", "backend": backend,
                                "shape": {"B": B, "H": H, "S": S, "D": D, "causal": causal},
                                "error": str(e)})
    return out


if __name__ == "__main__":  # pragma: no cover
    import json, sys
    res = run(backends=["cuda", "triton", "torch"], quick="--quick" in sys.argv)
    print(json.dumps(res, indent=2))
