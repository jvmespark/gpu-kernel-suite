"""INT8 quantization correctness + round-trip property."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gks import reference


@pytest.mark.cuda
@pytest.mark.parametrize("rows,cols", [(8, 64), (16, 256), (32, 1024), (4, 4096)])
def test_quantize_cuda(rows, cols, device):
    from gks import cuda
    x = torch.randn(rows, cols, device=device, dtype=torch.float32) * 3
    q, s = cuda.quantize_per_row(x)
    qr, sr = reference.quantize_per_row(x)
    # Allow off-by-one quantization differences from rounding mode (CUDA's
    # __frnd_zn vs torch's banker's rounding).
    diff = (q.int() - qr.int()).abs()
    assert (diff <= 1).all(), f"quantize diff > 1 in {(diff > 1).sum()} elements"
    torch.testing.assert_close(s, sr, atol=1e-6, rtol=1e-6)

    # Round-trip: dequantize, max relative error bounded by 1/127 of row absmax.
    y = cuda.dequantize_per_row(q, s)
    yr = reference.dequantize_per_row(qr, sr)
    torch.testing.assert_close(y, yr, atol=1e-3, rtol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("rows,cols", [(8, 64), (16, 1024)])
def test_quantize_roundtrip_bounded(rows, cols, device):
    """Round-trip error per element <= scale[row] (i.e. row_absmax / 127)."""
    from gks import cuda
    x = torch.randn(rows, cols, device=device, dtype=torch.float32) * 5
    q, s = cuda.quantize_per_row(x)
    y = cuda.dequantize_per_row(q, s)
    err = (x - y).abs()
    bound = s.unsqueeze(-1).expand_as(x) * 1.01  # +1% slack for fp roundoff
    assert (err <= bound).all(), (
        f"round-trip err exceeds row scale: max={err.max().item():.4g}, "
        f"max_bound={bound.max().item():.4g}"
    )


@pytest.mark.triton
@pytest.mark.parametrize("rows,cols", [(8, 64), (16, 256), (32, 1024)])
def test_quantize_triton(rows, cols, device):
    from gks.triton import quantize_per_row, dequantize_per_row
    x = torch.randn(rows, cols, device=device, dtype=torch.float32) * 3
    q, s = quantize_per_row(x)
    qr, sr = reference.quantize_per_row(x)
    diff = (q.int() - qr.int()).abs()
    assert (diff <= 1).all()
    torch.testing.assert_close(s, sr, atol=1e-6, rtol=1e-6)
    y = dequantize_per_row(q, s)
    torch.testing.assert_close(y, reference.dequantize_per_row(qr, sr), atol=1e-3, rtol=0)
