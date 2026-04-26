"""Console entry points (`gks-bench`, `gks-roofline`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def bench_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gks-bench")
    p.add_argument("--out", default="results/bench.json")
    p.add_argument("--backends", nargs="+", default=["cuda", "triton"])
    p.add_argument("--kernels", nargs="+", default=None,
                   help="subset of kernels to run; default = all")
    p.add_argument("--quick", action="store_true",
                   help="run only one shape per kernel for a smoke test")
    args = p.parse_args(argv)

    # Defer heavy imports.
    from benchmarks import run_all
    out = run_all.run(backends=args.backends, kernels=args.kernels, quick=args.quick)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {len(out['results'])} results to {args.out}")
    return 0


def roofline_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gks-roofline")
    p.add_argument("input", help="bench JSON produced by gks-bench")
    p.add_argument("--out", default="results/roofline.png")
    args = p.parse_args(argv)
    from tools import roofline_plot
    roofline_plot.plot(Path(args.input), Path(args.out))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(bench_main())
