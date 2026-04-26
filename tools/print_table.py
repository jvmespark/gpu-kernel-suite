"""Pretty-print a `bench.json` as a table on stdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt(x, fmt):
    try:
        return format(x, fmt)
    except (ValueError, TypeError):
        return str(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", help="bench.json")
    p.add_argument("--filter-kernel", default=None)
    args = p.parse_args()
    data = json.loads(Path(args.input).read_text())

    print(f"device: {data['device']}")
    print(f"  fp32 peak: {data['peak']['peak_tflops_fp32']:.1f} TFLOPS"
          f"  fp16-tc peak: {data['peak']['peak_tflops_fp16_tc']:.1f} TFLOPS"
          f"  HBM: {data['peak']['peak_bw_gbps']:.0f} GB/s")
    print()

    rows = []
    for r in data["results"]:
        if "error" in r:
            continue
        if args.filter_kernel and args.filter_kernel not in r["name"]:
            continue
        shape = ",".join(f"{k}={v}" for k, v in r["shape"].items())
        rows.append((
            r["name"],
            r["backend"],
            shape,
            _fmt(r["median_ms"], ".3f"),
            _fmt(r["tflops"], ".1f"),
            _fmt(r["gbps"], ".0f"),
            _fmt(r["intensity"], ".1f"),
        ))

    headers = ("kernel", "backend", "shape", "ms", "TFLOPS", "GB/s", "FLOP/B")
    widths = [max(len(h), max((len(r[i]) for r in rows), default=0)) for i, h in enumerate(headers)]
    sep = "  ".join("-" * w for w in widths)
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print(sep)
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))


if __name__ == "__main__":
    main()
