"""Generic autotuning helper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import torch


@dataclass
class _Result:
    config: dict
    median_ms: float


def autotune(
    factory: Callable[[dict], Callable[[], None]],
    configs: Iterable[dict],
    *,
    warmup: int = 3,
    iters: int = 10,
) -> tuple[dict, list[_Result]]:
    assert torch.cuda.is_available()
    results: list[_Result] = []
    for cfg in configs:
        try:
            fn = factory(cfg)
        except Exception:
            results.append(_Result(cfg, float("inf")))
            continue
        for _ in range(warmup):
            try:
                fn()
            except Exception:
                results[-1:] = [_Result(cfg, float("inf"))]
                break
        else:
            torch.cuda.synchronize()
            times = []
            for _ in range(iters):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fn()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            times.sort()
            results.append(_Result(cfg, times[len(times) // 2]))
    finite = [r for r in results if r.median_ms < float("inf")]
    if not finite:
        raise RuntimeError("autotune: every config failed")
    best = min(finite, key=lambda r: r.median_ms)
    return best.config, results
