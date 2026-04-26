"""Run every benchmark and emit a single JSON file.

Output schema:

    {
        "device": "<gpu name>",
        "peak":   {<RooflineModel fields>},
        "results": [
            {
                "name": "<kernel>",
                "backend": "<cuda|triton|torch>",
                "shape": {...},
                "median_ms": ...,
                "tflops": ...,
                "gbps": ...,
                "intensity": ...,
            },
            ...
        ]
    }
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from gks.profile.roofline import device_peak_for_current_gpu

from . import bench_sgemm, bench_softmax_rmsnorm, bench_flash_attention, bench_quantize


_KERNEL_GROUPS = {
    "sgemm": bench_sgemm,
    "reductions": bench_softmax_rmsnorm,
    "attention": bench_flash_attention,
    "quantize": bench_quantize,
}


def run(
    *, backends: Iterable[str], kernels: Iterable[str] | None = None, quick: bool = False
) -> dict:
    backends = list(backends)
    sel = list(_KERNEL_GROUPS.keys()) if not kernels else [k for k in kernels if k in _KERNEL_GROUPS]
    results: list[dict] = []
    for k in sel:
        mod = _KERNEL_GROUPS[k]
        results.extend(mod.run(backends=backends, quick=quick))

    try:
        import torch
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    peak = device_peak_for_current_gpu()
    return {
        "device": device,
        "peak": asdict(peak),
        "results": results,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/bench.json")
    p.add_argument("--backends", nargs="+", default=["cuda", "triton", "torch"])
    p.add_argument("--kernels", nargs="+", default=None,
                   help=f"subset of {list(_KERNEL_GROUPS.keys())}")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--json", action="store_true",
                   help="emit JSON to stdout (default: write to --out)")
    args = p.parse_args()
    out = run(backends=args.backends, kernels=args.kernels, quick=args.quick)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"wrote {len(out['results'])} results to {args.out}")


if __name__ == "__main__":
    main()
