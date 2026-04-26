"""Tests for the profile module that don't require a GPU."""

from __future__ import annotations

from gks.profile.roofline import RooflineModel, classify


def test_ridge_intensity_math():
    m = RooflineModel("test", peak_tflops_fp32=10.0, peak_tflops_fp16_tc=80.0,
                      peak_tflops_int8_tc=160.0, peak_bw_gbps=1000.0)
    # 10 TFLOPS / 1000 GB/s = 10 FLOP/byte ridge.
    assert abs(m.ridge_intensity_fp32 - 10.0) < 1e-9
    assert abs(m.ridge_intensity_fp16_tc - 80.0) < 1e-9


def test_classify_buckets():
    m = RooflineModel("test", 10.0, 80.0, 160.0, 1000.0)
    assert classify(1.0,  m) == "memory-bound"
    assert classify(10.0, m) == "balanced"
    assert classify(50.0, m) == "compute-bound"


def test_bench_result_serializes():
    from gks.profile.timing import BenchResult
    r = BenchResult(
        name="x", shape={"M": 1024}, iters=10,
        median_ms=0.5, min_ms=0.4, p99_ms=0.6,
        flops=1_000_000_000, bytes=4_000_000,
        tflops=2.0, gbps=8.0, intensity=250.0, backend="cuda",
    )
    d = r.as_dict()
    assert d["name"] == "x"
    assert d["intensity"] == 250.0
