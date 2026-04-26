"""Roofline model.

A kernel's achievable FLOP/s is bounded by:

    perf <= min( peak_compute_TFLOPs, peak_bw_GBps * arithmetic_intensity )

`device_peak_for_current_gpu()` returns the (compute, bandwidth) pair for the
currently-active CUDA device, looked up from a table of published numbers
(Nvidia datasheet "peak rate"). These are theoretical; achievable is usually
60-85% of this on a tight kernel.

The `classify()` helper labels each `BenchResult` as memory-bound,
compute-bound, or balanced based on whether its arithmetic intensity is below,
above, or near the ridge point.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RooflineModel:
    name: str
    peak_tflops_fp32: float
    peak_tflops_fp16_tc: float   # FP16 -> FP32 accumulate via Tensor Cores
    peak_tflops_int8_tc: float
    peak_bw_gbps: float

    @property
    def ridge_intensity_fp32(self) -> float:
        return self.peak_tflops_fp32 * 1e12 / (self.peak_bw_gbps * 1e9)

    @property
    def ridge_intensity_fp16_tc(self) -> float:
        return self.peak_tflops_fp16_tc * 1e12 / (self.peak_bw_gbps * 1e9)


# Approximate peak rates from public datasheets. These are conservative
# (no GPU-Boost variation, no CDP overhead).
_KNOWN: dict[str, RooflineModel] = {
    "NVIDIA A100-SXM4-80GB":   RooflineModel("A100-80GB-SXM",  19.5, 312.0,  624.0,  2039.0),
    "NVIDIA A100-PCIE-40GB":   RooflineModel("A100-40GB-PCIe", 19.5, 312.0,  624.0,  1555.0),
    "NVIDIA H100 80GB HBM3":   RooflineModel("H100-SXM5",      67.0, 989.0, 1979.0,  3350.0),
    "NVIDIA H100 PCIe":        RooflineModel("H100-PCIe",      51.0, 756.0, 1513.0,  2000.0),
    "NVIDIA L40S":             RooflineModel("L40S",           91.6, 362.0,  733.0,   864.0),
    "NVIDIA L4":               RooflineModel("L4",             30.3, 121.0,  242.0,   300.0),
    "NVIDIA GeForce RTX 4090": RooflineModel("RTX 4090",       82.6, 165.0,  330.0,  1008.0),
    "NVIDIA GeForce RTX 3090": RooflineModel("RTX 3090",       35.7,  71.0,  142.0,   936.0),
}


def device_peak_for_current_gpu() -> RooflineModel:
    if not torch.cuda.is_available():
        # Fallback synthetic model; lets tools run on CPU-only machines.
        return RooflineModel("cpu-fallback", 1.0, 1.0, 1.0, 50.0)
    name = torch.cuda.get_device_name(torch.cuda.current_device())
    if name in _KNOWN:
        return _KNOWN[name]
    # Heuristic fallback: derive from compute capability + reported clocks.
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    sm_count = props.multi_processor_count
    # Crude estimate of FP32 throughput: SMs * 128 CUDA cores * 2 FMA * clock.
    clock_ghz = props.clock_rate / 1e6
    fp32_tflops = sm_count * 128 * 2 * clock_ghz / 1000.0
    return RooflineModel(
        name=f"unknown:{name}",
        peak_tflops_fp32=fp32_tflops,
        peak_tflops_fp16_tc=fp32_tflops * 8,
        peak_tflops_int8_tc=fp32_tflops * 16,
        peak_bw_gbps=props.memory_clock_rate / 1e6 * props.memory_bus_width / 8 * 2,
    )


def classify(intensity: float, model: RooflineModel, *, dtype: str = "fp32") -> str:
    """Returns one of {memory-bound, balanced, compute-bound}."""
    ridge = (
        model.ridge_intensity_fp16_tc if dtype == "fp16-tc" else model.ridge_intensity_fp32
    )
    if intensity < 0.7 * ridge:
        return "memory-bound"
    if intensity > 1.3 * ridge:
        return "compute-bound"
    return "balanced"
