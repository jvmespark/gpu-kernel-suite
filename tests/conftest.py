"""Shared pytest fixtures."""

from __future__ import annotations

import importlib

import pytest


def _has(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        return True
    except ImportError:
        return False


_HAS_TORCH = _has("torch")
if _HAS_TORCH:
    import torch
    _HAS_CUDA = torch.cuda.is_available()
    try:
        importlib.import_module("gks._gks_cuda")
        _HAS_GKS_CUDA = True
    except ImportError:
        _HAS_GKS_CUDA = False
else:
    _HAS_CUDA = False
    _HAS_GKS_CUDA = False

_HAS_TRITON = _has("triton") and _HAS_CUDA
_HAS_JAX = _has("jax") and _HAS_CUDA  # we only build Pallas-GPU


def pytest_collection_modifyitems(config, items):
    skip_cuda = pytest.mark.skip(reason="gks CUDA extension not built or no GPU")
    skip_triton = pytest.mark.skip(reason="triton not available")
    skip_pallas = pytest.mark.skip(reason="jax/pallas not available")
    for item in items:
        if "cuda" in item.keywords and not _HAS_GKS_CUDA:
            item.add_marker(skip_cuda)
        if "triton" in item.keywords and not _HAS_TRITON:
            item.add_marker(skip_triton)
        if "pallas" in item.keywords and not _HAS_JAX:
            item.add_marker(skip_pallas)


@pytest.fixture(scope="session")
def device():
    if not _HAS_CUDA:
        pytest.skip("requires CUDA")
    import torch
    return torch.device("cuda:0")


@pytest.fixture(autouse=True)
def _seed():
    if _HAS_TORCH:
        import torch
        torch.manual_seed(0)
        if _HAS_CUDA:
            torch.cuda.manual_seed_all(0)
