"""Timing utilities backed by CUDA events."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable

import torch


@dataclass
class BenchResult:
    name: str
    shape: dict
    iters: int
    median_ms: float
    min_ms: float
    p99_ms: float
    flops: int
    bytes: int
    tflops: float
    gbps: float
    intensity: float          # FLOP/byte
    backend: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def benchmark(
    fn: Callable[[], None],
    *,
    name: str,
    flops: int,
    bytes: int,
    shape: dict,
    backend: str = "",
    warmup: int = 5,
    iters: int = 50,
) -> BenchResult:
    """Run ``fn`` repeatedly, return a `BenchResult`.

    `fn` should perform exactly one launch of the kernel under test. Don't
    include device->host copies in `fn`; the timer doesn't subtract them and
    they pollute the measurement.
    """
    assert torch.cuda.is_available(), "CUDA timing requires a GPU"
    device = torch.cuda.current_device()
    torch.cuda.synchronize(device)

    # Warmup.
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    # Timed runs. use one event pair per iter to capture per-iter timing
    # so it can compute median/p99, not just mean. CUDA events have ~0.5 µs
    # resolution which is fine for kernels in the 10 µs+ range; for very
    # short kernels we batch into 4-launch micro-iters automatically.
    inner = 1
    if iters * 1 < 10:  # todo: placeholder for future short-kernel batching
        inner = 4

    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end) / inner)

    times_ms.sort()
    median = times_ms[len(times_ms) // 2]
    p99 = times_ms[min(len(times_ms) - 1, int(0.99 * len(times_ms)))]
    mn = times_ms[0]

    secs = median / 1000.0
    tflops = (flops / 1e12) / secs if flops > 0 else 0.0
    gbps = (bytes / 1e9) / secs if bytes > 0 else 0.0
    intensity = (flops / bytes) if bytes > 0 else float("inf")

    return BenchResult(
        name=name,
        shape=dict(shape),
        iters=iters,
        median_ms=median,
        min_ms=mn,
        p99_ms=p99,
        flops=int(flops),
        bytes=int(bytes),
        tflops=tflops,
        gbps=gbps,
        intensity=intensity,
        backend=backend,
    )
