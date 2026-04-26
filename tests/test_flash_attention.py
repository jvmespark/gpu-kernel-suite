"""FlashAttention forward correctness."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gks import reference


def _make(B, H, S, D, device, dtype=torch.float16, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(B, H, S, D, generator=g, device=device, dtype=dtype) * 0.1
    k = torch.randn(B, H, S, D, generator=g, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, H, S, D, generator=g, device=device, dtype=dtype) * 0.1
    return q, k, v


SHAPES = [
    (1, 1, 64,  64),
    (1, 4, 128, 64),
    (2, 8, 256, 64),
    (1, 4, 512, 128),
    (2, 4, 1024, 64),
]


@pytest.mark.cuda
@pytest.mark.parametrize("B,H,S,D", SHAPES)
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_cuda(B, H, S, D, causal, device):
    from gks import cuda
    q, k, v = _make(B, H, S, D, device)
    o, lse = cuda.flash_attention_fwd(q, k, v, softmax_scale=D ** -0.5, causal=causal)
    o_ref, lse_ref = reference.flash_attention_fwd(
        q, k, v, softmax_scale=D ** -0.5, causal=causal
    )
    torch.testing.assert_close(o, o_ref, atol=2e-3, rtol=2e-3)
    # LSE comparison ignores -inf rows (fully-masked, only possible for tiny cases).
    finite = torch.isfinite(lse_ref)
    torch.testing.assert_close(lse[finite], lse_ref[finite], atol=2e-3, rtol=2e-3)


@pytest.mark.triton
@pytest.mark.parametrize("B,H,S,D", SHAPES)
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_triton(B, H, S, D, causal, device):
    from gks.triton import flash_attention_fwd
    q, k, v = _make(B, H, S, D, device)
    o, lse = flash_attention_fwd(q, k, v, softmax_scale=D ** -0.5, causal=causal)
    o_ref, lse_ref = reference.flash_attention_fwd(
        q, k, v, softmax_scale=D ** -0.5, causal=causal
    )
    torch.testing.assert_close(o, o_ref, atol=2e-3, rtol=2e-3)
    finite = torch.isfinite(lse_ref)
    torch.testing.assert_close(lse[finite], lse_ref[finite], atol=2e-3, rtol=2e-3)


@pytest.mark.pallas
@pytest.mark.parametrize("B,H,S,D", [(1, 2, 128, 64), (1, 4, 256, 64)])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_pallas(B, H, S, D, causal):
    import jax
    import jax.numpy as jnp
    from gks.pallas import flash_attention_fwd

    key = jax.random.PRNGKey(0)
    q = jax.random.normal(key, (B, H, S, D), dtype=jnp.float16) * 0.1
    k = jax.random.normal(key + 1, (B, H, S, D), dtype=jnp.float16) * 0.1
    v = jax.random.normal(key + 2, (B, H, S, D), dtype=jnp.float16) * 0.1
    o, lse = flash_attention_fwd(q, k, v, softmax_scale=D ** -0.5, causal=causal)

    qf, kf, vf = q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32)
    s = jnp.einsum("bhid,bhjd->bhij", qf, kf) * (D ** -0.5)
    if causal:
        mask = jnp.triu(jnp.ones((S, S), dtype=bool), 1)
        s = jnp.where(mask, -jnp.inf, s)
    p = jax.nn.softmax(s, axis=-1)
    o_ref = jnp.einsum("bhij,bhjd->bhid", p, vf).astype(jnp.float16)
    assert jnp.allclose(o, o_ref, atol=2e-3, rtol=2e-3)
