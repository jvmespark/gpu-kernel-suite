"""SGEMM correctness — compare CUDA / Triton / Pallas against PyTorch."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gks import reference

SHAPES = [
    (128, 128, 128),
    (256, 384, 192),
    (1024, 1024, 1024),
    (1024, 768, 256),
    (513, 257, 129),   # not multiples of any tile
]


@pytest.mark.cuda
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_sgemm_tiled_cuda(M, N, K, device):
    from gks import cuda
    A = torch.randn(M, K, device=device, dtype=torch.float32)
    B = torch.randn(K, N, device=device, dtype=torch.float32)
    out = cuda.sgemm_tiled(A, B)
    ref = reference.sgemm_tiled(A, B)
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("M,N,K", [(128, 128, 128), (256, 256, 256), (512, 512, 256)])
def test_sgemm_wmma_cuda(M, N, K, device):
    from gks import cuda
    A = torch.randn(M, K, device=device, dtype=torch.float16)
    B = torch.randn(K, N, device=device, dtype=torch.float16)
    out = cuda.sgemm_wmma(A, B)
    ref = reference.sgemm_wmma(A, B)
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.triton
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_sgemm_tiled_triton(M, N, K, device):
    from gks.triton import sgemm as t
    A = torch.randn(M, K, device=device, dtype=torch.float32)
    B = torch.randn(K, N, device=device, dtype=torch.float32)
    out = t.sgemm_tiled(A, B)
    ref = reference.sgemm_tiled(A, B)
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.triton
@pytest.mark.parametrize("M,N,K", [(128, 128, 128), (256, 256, 256), (512, 512, 256)])
def test_sgemm_wmma_triton(M, N, K, device):
    from gks.triton import sgemm as t
    A = torch.randn(M, K, device=device, dtype=torch.float16)
    B = torch.randn(K, N, device=device, dtype=torch.float16)
    out = t.sgemm_wmma(A, B)
    ref = reference.sgemm_wmma(A, B)
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.pallas
@pytest.mark.parametrize("M,N,K", [(128, 128, 128), (256, 256, 256), (1024, 1024, 1024)])
def test_sgemm_pallas(M, N, K):
    import jax
    import jax.numpy as jnp
    from gks.pallas import sgemm as p

    A = jax.random.normal(jax.random.PRNGKey(0), (M, K), dtype=jnp.float32)
    B = jax.random.normal(jax.random.PRNGKey(1), (K, N), dtype=jnp.float32)
    out = p.sgemm_tiled(A, B)
    ref = jnp.matmul(A, B)
    assert jnp.allclose(out, ref, atol=2e-3, rtol=2e-3)
