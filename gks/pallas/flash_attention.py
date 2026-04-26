"""Pallas FlashAttention v1 forward.

Mirrors the Triton port: one program per (batch, head, q-block), streaming
over BLOCK_N-sized K/V tiles and maintaining the running (m, l, O).

Pallas's `pl.dot` lowers to mma on GPU when input tiles are FP16/BF16
keep inputs as FP16 and accumulator as FP32.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def _make_kernel(BM, BN, D, S, scale, causal):
    def kernel(q_ref, k_ref, v_ref, o_ref, lse_ref):
        # Load Q tile: [BM, D]
        q = q_ref[...]

        # Initial state.
        m_i = jnp.full((BM,), -jnp.inf, dtype=jnp.float32)
        l_i = jnp.zeros((BM,), dtype=jnp.float32)
        acc = jnp.zeros((BM, D), dtype=jnp.float32)

        # Range of K-blocks to process; for causal we cap at q-block end.
        q_start = pl.program_id(0) * BM
        last_n = q_start + BM if causal else S
        last_n = jnp.minimum(last_n, S)
        n_blocks = pl.cdiv(last_n, BN)

        def body(j, carry):
            m_i, l_i, acc = carry
            k = pl.load(k_ref, (pl.ds(j * BN, BN), slice(None)))
            v = pl.load(v_ref, (pl.ds(j * BN, BN), slice(None)))
            s = jnp.dot(q, k.T, preferred_element_type=jnp.float32) * scale  # [BM, BN]

            # Out-of-range columns (only matters on the last block).
            cur_n = j * BN + jnp.arange(BN)
            s = jnp.where(cur_n[None, :] < S, s, -jnp.inf)
            if causal:
                rows = q_start + jnp.arange(BM)
                s = jnp.where(rows[:, None] >= cur_n[None, :], s, -jnp.inf)

            m_new = jnp.maximum(m_i, jnp.max(s, axis=1))
            m_safe = jnp.where(jnp.isinf(m_new), 0.0, m_new)
            p = jnp.exp(s - m_safe[:, None])
            p = jnp.where(jnp.isinf(s), 0.0, p)

            alpha = jnp.where(jnp.isinf(m_i), 0.0, jnp.exp(m_i - m_safe))
            l_new = alpha * l_i + jnp.sum(p, axis=1)
            acc_new = alpha[:, None] * acc + jnp.dot(p.astype(v.dtype), v, preferred_element_type=jnp.float32)
            return m_new, l_new, acc_new

        m_i, l_i, acc = jax.lax.fori_loop(0, n_blocks, body, (m_i, l_i, acc))

        inv = jnp.where(l_i > 0, 1.0 / l_i, 0.0)
        o = (acc * inv[:, None]).astype(o_ref.dtype)
        o_ref[...] = o
        lse = jnp.where(l_i > 0, m_i + jnp.log(jnp.maximum(l_i, 1e-30)), -jnp.inf)
        lse_ref[...] = lse

    return kernel


@functools.partial(jax.jit, static_argnames=("softmax_scale", "causal"))
def flash_attention_fwd(q, k, v, *, softmax_scale: float, causal: bool):
    B, H, S, D = q.shape
    BM = 64
    BN = 64
    assert D in (32, 64, 128)
    # Reshape to combine B*H into one axis for the grid.
    q2 = q.reshape(B * H, S, D)
    k2 = k.reshape(B * H, S, D)
    v2 = v.reshape(B * H, S, D)

    # Pad S to multiple of BM/BN so block specs have integer counts.
    S_pad = ((S + max(BM, BN) - 1) // max(BM, BN)) * max(BM, BN)
    if S_pad != S:
        pad_amt = S_pad - S
        q2 = jnp.pad(q2, ((0, 0), (0, pad_amt), (0, 0)))
        k2 = jnp.pad(k2, ((0, 0), (0, pad_amt), (0, 0)))
        v2 = jnp.pad(v2, ((0, 0), (0, pad_amt), (0, 0)))

    grid = (S_pad // BM, B * H)

    out_specs = (
        pl.BlockSpec((BM, D), lambda i, bh: (bh, i, 0)),  # ignored: out is [BH, S, D]
        pl.BlockSpec((BM,),   lambda i, bh: (bh, i)),
    )
    in_specs = (
        pl.BlockSpec((BM, D), lambda i, bh: (bh, i, 0)),
        pl.BlockSpec((S_pad, D), lambda i, bh: (bh, 0, 0)),
        pl.BlockSpec((S_pad, D), lambda i, bh: (bh, 0, 0)),
    )

    o2, lse2 = pl.pallas_call(
        _make_kernel(BM, BN, D, S, softmax_scale, causal),
        grid=grid,
        in_specs=list(in_specs),
        out_specs=list(out_specs),
        out_shape=[
            jax.ShapeDtypeStruct((B * H, S_pad, D), q.dtype),
            jax.ShapeDtypeStruct((B * H, S_pad), jnp.float32),
        ],
    )(q2, k2, v2)

    o2 = o2[:, :S, :]
    lse2 = lse2[:, :S]
    return o2.reshape(B, H, S, D), lse2.reshape(B, H, S)
