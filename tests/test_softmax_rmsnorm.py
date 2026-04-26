"""Softmax, RMSNorm, and fused-kernel correctness."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gks import reference

SHAPES = [(8, 64), (16, 256), (4, 1024), (32, 4096), (1, 8192)]


@pytest.mark.cuda
@pytest.mark.parametrize("rows,cols", SHAPES)
def test_softmax_cuda(rows, cols, device):
    from gks import cuda
    x = torch.randn(rows, cols, device=device, dtype=torch.float32) * 4
    out = cuda.softmax(x)
    ref = reference.softmax(x)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    # Probabilistic invariants.
    assert torch.allclose(out.sum(dim=-1), torch.ones(rows, device=device), atol=1e-4)


@pytest.mark.cuda
@pytest.mark.parametrize("rows,cols", SHAPES)
def test_rmsnorm_cuda(rows, cols, device):
    from gks import cuda
    x = torch.randn(rows, cols, device=device, dtype=torch.float32) * 2
    gain = torch.randn(cols, device=device, dtype=torch.float32)
    out = cuda.rmsnorm(x, gain, eps=1e-6)
    ref = reference.rmsnorm(x, gain, eps=1e-6)
    torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)


@pytest.mark.cuda
@pytest.mark.parametrize("rows,cols", SHAPES)
def test_fused_cuda(rows, cols, device):
    from gks import cuda
    x = torch.randn(rows, cols, device=device, dtype=torch.float32)
    gain = torch.randn(cols, device=device, dtype=torch.float32)
    out = cuda.fused_softmax_rmsnorm(x, gain, eps=1e-6)
    ref = reference.fused_softmax_rmsnorm(x, gain, eps=1e-6)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.triton
@pytest.mark.parametrize("rows,cols", SHAPES)
def test_softmax_triton(rows, cols, device):
    from gks.triton import softmax
    x = torch.randn(rows, cols, device=device, dtype=torch.float32) * 4
    out = softmax(x)
    ref = reference.softmax(x)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.triton
@pytest.mark.parametrize("rows,cols", SHAPES)
def test_rmsnorm_triton(rows, cols, device):
    from gks.triton import rmsnorm
    x = torch.randn(rows, cols, device=device, dtype=torch.float32) * 2
    gain = torch.randn(cols, device=device, dtype=torch.float32)
    out = rmsnorm(x, gain, eps=1e-6)
    ref = reference.rmsnorm(x, gain, eps=1e-6)
    torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)


@pytest.mark.triton
@pytest.mark.parametrize("rows,cols", SHAPES)
def test_fused_triton(rows, cols, device):
    from gks.triton import fused_softmax_rmsnorm
    x = torch.randn(rows, cols, device=device, dtype=torch.float32)
    gain = torch.randn(cols, device=device, dtype=torch.float32)
    out = fused_softmax_rmsnorm(x, gain, eps=1e-6)
    ref = reference.fused_softmax_rmsnorm(x, gain, eps=1e-6)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.pallas
@pytest.mark.parametrize("rows,cols", [(8, 64), (16, 256), (4, 1024)])
def test_softmax_pallas(rows, cols):
    import jax
    import jax.numpy as jnp
    from gks.pallas import softmax
    x = jax.random.normal(jax.random.PRNGKey(0), (rows, cols), dtype=jnp.float32) * 4
    out = softmax(x)
    ref = jax.nn.softmax(x, axis=-1)
    assert jnp.allclose(out, ref, atol=1e-5, rtol=1e-5)
