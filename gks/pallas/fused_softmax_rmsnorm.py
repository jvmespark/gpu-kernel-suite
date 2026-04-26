"""Pallas fused softmax(rmsnorm)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def _fused_kernel(eps):
    def k(x_ref, g_ref, y_ref):
        x = x_ref[...]
        g = g_ref[...]
        ss = jnp.mean(x * x, axis=-1, keepdims=True)
        n = x * jax.lax.rsqrt(ss + eps) * g
        m = jnp.max(n, axis=-1, keepdims=True)
        e = jnp.exp(n - m)
        l = jnp.sum(e, axis=-1, keepdims=True)
        y_ref[...] = e / l
    return k


@functools.partial(jax.jit, static_argnames=("eps",))
def fused_softmax_rmsnorm(x, gain=None, eps: float = 1e-6):
    cols = x.shape[-1]
    if gain is None:
        gain = jnp.ones((cols,), dtype=x.dtype)
    rows = x.shape[:-1]
    flat = x.reshape(-1, cols)
    R = flat.shape[0]
    BLOCK = 1
    g = jnp.broadcast_to(gain, (cols,))
    out = pl.pallas_call(
        _fused_kernel(eps),
        grid=(R,),
        in_specs=[
            pl.BlockSpec((BLOCK, cols), lambda i: (i, 0)),
            pl.BlockSpec((cols,), lambda i: (0,)),
        ],
        out_specs=pl.BlockSpec((BLOCK, cols), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((R, cols), flat.dtype),
    )(flat, g)
    return out.reshape(*rows, cols)
