"""Shared benchmark utilities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Cost:
    flops: int
    bytes: int


# ---- SGEMM -----------------------------------------------------------------

def sgemm_shapes(quick: bool = False):
    if quick:
        return [(1024, 1024, 1024)]
    return [
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        (4096, 4096, 4096),
        (1024, 4096, 4096),  # tall-and-wide (FFN up-proj)
        (4096, 4096, 1024),  # FFN down-proj
    ]


def sgemm_cost(M: int, N: int, K: int, dtype_bytes: int = 4, out_bytes: int = 4) -> Cost:
    flops = 2 * M * N * K  # one mul + one add per inner-product element
    bytes_ = (M * K + K * N) * dtype_bytes + M * N * out_bytes
    return Cost(flops, bytes_)


# ---- Reductions (softmax / rmsnorm / fused) --------------------------------

def reduction_shapes(quick: bool = False):
    if quick:
        return [(2048, 4096)]
    return [
        (1024, 1024),
        (2048, 2048),
        (4096, 4096),
        (8192, 4096),
        (2048, 8192),
    ]


def softmax_cost(rows: int, cols: int) -> Cost:
    # 1 max + 1 sub + 1 exp + 1 sum + 1 div per element. Approximate as 5 FLOP.
    flops = 5 * rows * cols
    bytes_ = 2 * rows * cols * 4  # read x, write y
    return Cost(flops, bytes_)


def rmsnorm_cost(rows: int, cols: int) -> Cost:
    # x*x + sum + rsqrt + mul (+ mul gain). ~4 FLOP/elem.
    flops = 4 * rows * cols
    bytes_ = 2 * rows * cols * 4 + cols * 4  # read x, read gain, write y
    return Cost(flops, bytes_)


def fused_cost(rows: int, cols: int) -> Cost:
    flops = 8 * rows * cols  # rmsnorm (4) + softmax (5) - shared work; ~8
    bytes_ = 2 * rows * cols * 4 + cols * 4
    return Cost(flops, bytes_)


# ---- FlashAttention --------------------------------------------------------

def attention_shapes(quick: bool = False):
    if quick:
        return [(2, 8, 1024, 64)]
    return [
        (1, 8, 512, 64),
        (1, 8, 1024, 64),
        (2, 8, 1024, 64),
        (2, 8, 2048, 64),
        (1, 16, 4096, 64),
        (2, 16, 1024, 128),
    ]


def attention_cost(B: int, H: int, S: int, D: int, *, causal: bool, dtype_bytes: int = 2) -> Cost:
    # Compute: 2 matmuls per head: Q @ K^T (B*H*S*S*D ops) and P @ V (same).
    # Each matmul is 2*S*S*D FLOPs per head. Causal halves it on average.
    factor = 0.5 if causal else 1.0
    flops = int(B * H * (2 * S * S * D) * 2 * factor)
    # Bytes: read Q, K, V; write O; lse small. Each is B*H*S*D fp16 = 2 bytes.
    bytes_ = B * H * S * D * dtype_bytes * 4 + B * H * S * 4
    return Cost(flops, bytes_)


# ---- Quantization ----------------------------------------------------------

def quant_shapes(quick: bool = False):
    if quick:
        return [(2048, 4096)]
    return [(1024, 1024), (2048, 2048), (4096, 4096), (8192, 4096)]


def quant_cost(rows: int, cols: int) -> Cost:
    flops = 4 * rows * cols  # abs, max, mul, round
    bytes_ = rows * cols * 4 + rows * cols * 1 + rows * 4  # in fp32, out int8, scale fp32
    return Cost(flops, bytes_)
