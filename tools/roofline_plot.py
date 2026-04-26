"""Roofline plotter.

Reads a `bench.json` produced by `benchmarks/run_all.py` and emits a roofline
chart with a point per measurement, colour-coded by kernel and shape-coded by backend.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def plot(input_path: Path, out_path: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    data = json.loads(Path(input_path).read_text())
    peak = data["peak"]
    results = [r for r in data["results"] if "error" not in r]
    if not results:
        raise RuntimeError("no successful benchmark results to plot")

    fig, ax = plt.subplots(figsize=(8, 5.5))

    # Roofline (FP32 + FP16-TC).
    intensities = np.logspace(-2, 4, 400)
    bw = peak["peak_bw_gbps"] * 1e9
    fp32 = peak["peak_tflops_fp32"] * 1e12
    fp16 = peak["peak_tflops_fp16_tc"] * 1e12
    mem_bound = bw * intensities  # FLOP/s
    fp32_perf = np.minimum(mem_bound, fp32) / 1e12
    fp16_perf = np.minimum(mem_bound, fp16) / 1e12

    ax.loglog(intensities, fp32_perf, "k-", lw=1.5, label=f"FP32 peak ({peak['peak_tflops_fp32']:.0f} TFLOPS)")
    ax.loglog(intensities, fp16_perf, "k--", lw=1.5, label=f"FP16-TC peak ({peak['peak_tflops_fp16_tc']:.0f} TFLOPS)")

    # Color by kernel name, marker by backend.
    backend_marker = {"cuda": "o", "triton": "s", "torch": "^", "pallas": "D"}
    kernels = sorted({r["name"] for r in results})
    cmap = plt.colormaps.get_cmap("tab10")
    color_for = {k: cmap(i % 10) for i, k in enumerate(kernels)}

    for r in results:
        if r.get("intensity") is None or r.get("tflops") is None:
            continue
        if r["intensity"] <= 0 or r["tflops"] <= 0:
            continue
        ax.scatter(
            r["intensity"], r["tflops"],
            c=[color_for[r["name"]]],
            marker=backend_marker.get(r["backend"], "x"),
            s=44, alpha=0.85, edgecolors="black", linewidths=0.4,
        )

    # Two legends: kernels (color) and backends (marker).
    from matplotlib.lines import Line2D
    legend_kernels = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=color_for[k],
               markersize=8, label=k)
        for k in kernels
    ]
    legend_backends = [
        Line2D([0], [0], marker=m, color="w", markerfacecolor="gray",
               markeredgecolor="k", markersize=8, label=b)
        for b, m in backend_marker.items()
    ]
    leg1 = ax.legend(handles=legend_kernels, title="kernel", loc="upper left", fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=legend_backends, title="backend", loc="lower right", fontsize=8)

    ax.set_xlabel("Arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("Achieved performance (TFLOP/s)")
    ax.set_title(f"Roofline — {data['device']}")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", help="bench.json file")
    p.add_argument("--out", default="results/roofline.png")
    args = p.parse_args()
    plot(Path(args.input), Path(args.out))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
