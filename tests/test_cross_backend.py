"""Cross-backend cross-check."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gks import reference


def _close(a, b, atol, rtol):
    if a is None or b is None:
        return False
    return torch.allclose(a, b, atol=atol, rtol=rtol)


@pytest.mark.cuda
@pytest.mark.triton
def test_softmax_agrees(device):
    from gks import cuda
    from gks.triton import softmax as t_softmax
    x = torch.randn(32, 1024, device=device, dtype=torch.float32) * 4
    a = cuda.softmax(x)
    b = t_softmax(x)
    c = reference.softmax(x)
    torch.testing.assert_close(a, c, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b, c, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.cuda
@pytest.mark.triton
def test_rmsnorm_agrees(device):
    from gks import cuda
    from gks.triton import rmsnorm as t_rmsnorm
    x = torch.randn(16, 768, device=device, dtype=torch.float32)
    g = torch.randn(768, device=device, dtype=torch.float32)
    a = cuda.rmsnorm(x, g)
    b = t_rmsnorm(x, g)
    c = reference.rmsnorm(x, g)
    torch.testing.assert_close(a, c, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(b, c, atol=2e-4, rtol=2e-4)


@pytest.mark.cuda
@pytest.mark.triton
def test_flash_attention_agrees(device):
    from gks import cuda
    from gks.triton import flash_attention_fwd as t_fa
    B, H, S, D = 2, 4, 256, 64
    g = torch.Generator(device=device).manual_seed(7)
    q = torch.randn(B, H, S, D, generator=g, device=device, dtype=torch.float16) * 0.1
    k = torch.randn(B, H, S, D, generator=g, device=device, dtype=torch.float16) * 0.1
    v = torch.randn(B, H, S, D, generator=g, device=device, dtype=torch.float16) * 0.1

    o_a, lse_a = cuda.flash_attention_fwd(q, k, v, softmax_scale=D ** -0.5, causal=True)
    o_b, lse_b = t_fa(q, k, v, softmax_scale=D ** -0.5, causal=True)
    o_c, lse_c = reference.flash_attention_fwd(q, k, v, softmax_scale=D ** -0.5, causal=True)

    torch.testing.assert_close(o_a, o_c, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(o_b, o_c, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(o_a, o_b, atol=3e-3, rtol=3e-3)
    finite = torch.isfinite(lse_c)
    torch.testing.assert_close(lse_a[finite], lse_c[finite], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(lse_b[finite], lse_c[finite], atol=2e-3, rtol=2e-3)
