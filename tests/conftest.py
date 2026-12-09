"""Skip the tests that need a GPU when none is present (CI runners have no CUDA); on a GPU machine every test runs."""

import inspect

import pytest

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = True  # no torch: the modules already use importorskip


def pytest_collection_modifyitems(config, items):
    if HAS_CUDA:
        return
    skip = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in items:
        try:
            src = inspect.getsource(item.function)
        except (OSError, TypeError, AttributeError):
            continue
        if 'device="cuda"' in src or ".cuda()" in src or "'cuda'" in src:
            item.add_marker(skip)
