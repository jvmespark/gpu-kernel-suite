"""JAX/Pallas backend."""

from .sgemm import sgemm_tiled
from .softmax import softmax
from .rmsnorm import rmsnorm
from .fused_softmax_rmsnorm import fused_softmax_rmsnorm
from .flash_attention import flash_attention_fwd
from .quantize import quantize_per_row, dequantize_per_row


def sgemm_wmma(A, B):
    import jax.numpy as jnp
    assert A.dtype == jnp.float16 and B.dtype == jnp.float16
    return sgemm_tiled(A.astype(jnp.float16), B.astype(jnp.float16))


__all__ = [
    "sgemm_tiled",
    "sgemm_wmma",
    "softmax",
    "rmsnorm",
    "fused_softmax_rmsnorm",
    "flash_attention_fwd",
    "quantize_per_row",
    "dequantize_per_row",
]
