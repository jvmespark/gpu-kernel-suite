"""Pallas tiled SGEMM (GPU)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def _make_kernel(M, N, K, BM, BN, BK, dtype):
    def kernel(a_ref, b_ref, o_ref):
        @pl.when(pl.program_id(2) == 0)
        def _zero():
            o_ref[...] = jnp.zeros_like(o_ref)
        a = a_ref[...]
        b = b_ref[...]
        o_ref[...] = o_ref[...] + jnp.dot(a, b, preferred_element_type=jnp.float32).astype(o_ref.dtype)

    grid = (M // BM, N // BN, K // BK)
    return pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((BM, BK), lambda i, j, k: (i, k)),
            pl.BlockSpec((BK, BN), lambda i, j, k: (k, j)),
        ],
        out_specs=pl.BlockSpec((BM, BN), lambda i, j, k: (i, j)),
        out_shape=jax.ShapeDtypeStruct((M, N), dtype),
    )


@functools.partial(jax.jit, static_argnums=())
def sgemm_tiled(A, B):
    M, K = A.shape
    K2, N = B.shape
    BM, BN, BK = 128, 128, 32
    if M % BM != 0 or N % BN != 0 or K % BK != 0:
        return jnp.dot(A, B, preferred_element_type=jnp.float32).astype(A.dtype)
    return _make_kernel(M, N, K, BM, BN, BK, A.dtype)(A, B)
