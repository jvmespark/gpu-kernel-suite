"""Pallas softmax (last axis)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def _softmax_kernel(x_ref, y_ref):
    x = x_ref[...]
    m = jnp.max(x, axis=-1, keepdims=True)
    e = jnp.exp(x - m)
    l = jnp.sum(e, axis=-1, keepdims=True)
    y_ref[...] = e / l


@functools.partial(jax.jit, static_argnums=())
def softmax(x):
    rows = x.shape[:-1]
    cols = x.shape[-1]
    flat = x.reshape(-1, cols)
    R = flat.shape[0]
    BLOCK = 1
    out = pl.pallas_call(
        _softmax_kernel,
        grid=(R,),
        in_specs=[pl.BlockSpec((BLOCK, cols), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((BLOCK, cols), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((R, cols), flat.dtype),
    )(flat)
    return out.reshape(*rows, cols)
