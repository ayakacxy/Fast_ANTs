"""Shared cached loader for externalized GPU kernel source files."""

from functools import lru_cache
from importlib import resources


@lru_cache(maxsize=None)
def load_kernel(package: str, filename: str, subdir: str = "kernels") -> str:
    """Load a kernel source file relative to a Python package."""
    root = resources.files(package)
    target = root.joinpath(subdir, filename) if subdir else root.joinpath(filename)
    return target.read_text(encoding="utf-8")
