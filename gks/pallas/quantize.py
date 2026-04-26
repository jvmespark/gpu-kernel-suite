"""Pallas per-row INT8 quantize/dequantize."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def _quant_kernel(x_ref, y_ref, s_ref):
    x = x_ref[...]
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    scale = jnp.maximum(amax / 127.0, 1e-12)
    q = jnp.round(x / scale)
    q = jnp.clip(q, -127, 127).astype(jnp.int8)
    y_ref[...] = q
    s_ref[...] = scale.reshape(s_ref.shape)


def _dequant_kernel(x_ref, s_ref, y_ref):
    x = x_ref[...].astype(jnp.float32)
    s = s_ref[...].reshape(x.shape[:-1] + (1,))
    y_ref[...] = x * s


@functools.partial(jax.jit, static_argnums=())
def quantize_per_row(x):
    cols = x.shape[-1]
    flat = x.reshape(-1, cols)
    R = flat.shape[0]
    BLOCK = 1
    y, s = pl.pallas_call(
        _quant_kernel,
        grid=(R,),
        in_specs=[pl.BlockSpec((BLOCK, cols), lambda i: (i, 0))],
        out_specs=[
            pl.BlockSpec((BLOCK, cols), lambda i: (i, 0)),
            pl.BlockSpec((BLOCK,), lambda i: (i,)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((R, cols), jnp.int8),
            jax.ShapeDtypeStruct((R,), jnp.float32),
        ],
    )(flat)
    return y.reshape(x.shape), s


@functools.partial(jax.jit, static_argnums=())
def dequantize_per_row(q, scale):
    cols = q.shape[-1]
    flat = q.reshape(-1, cols)
    R = flat.shape[0]
    BLOCK = 1
    y = pl.pallas_call(
        _dequant_kernel,
        grid=(R,),
        in_specs=[
            pl.BlockSpec((BLOCK, cols), lambda i: (i, 0)),
            pl.BlockSpec((BLOCK,), lambda i: (i,)),
        ],
        out_specs=pl.BlockSpec((BLOCK, cols), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((R, cols), jnp.float32),
    )(flat, scale)
    return y.reshape(q.shape)
