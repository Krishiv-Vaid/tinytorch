"""Python interface to TinyTorch. See docs/python.md."""

import contextlib

from . import _core
from ._core import *  # noqa: F403
from ._core import nn, optim  # noqa: F401


def tensor(data, requires_grad=False, dtype="float32"):
    """Copies any array-like into a new tensor."""
    kinds = {"float32": _core.Tensor, "float64": _core.TensorD}
    if dtype not in kinds:
        raise ValueError(f"dtype must be one of {sorted(kinds)}")
    return kinds[dtype](data, requires_grad)


@contextlib.contextmanager
def no_grad():
    """Turns off recording on this thread."""
    before = _core.grad_enabled()
    _core.set_grad_enabled(False)
    try:
        yield
    finally:
        _core.set_grad_enabled(before)
