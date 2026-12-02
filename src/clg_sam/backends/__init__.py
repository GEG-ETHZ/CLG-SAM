"""Plug-and-play SBT computational backends.

``get_backend('Rust' | 'NumPy')`` returns an object implementing
:class:`~clg_sam.backends.base.SBTBackend`. Backends are imported
lazily so that a missing Rust build only matters when that
engine is actually requested.
"""

from __future__ import annotations

from .base import KernelOptions, ResponseTables, SBTBackend, SegmentArrays

_CACHE: dict[str, SBTBackend] = {}


def get_backend(name: str) -> SBTBackend:
    """Return the cached backend called ``name`` ('Rust' or 'NumPy'; case-insensitive).

    Raises:
        ValueError: If ``name`` is not a known backend.
    """
    key = name.strip().lower()
    if key in _CACHE:
        return _CACHE[key]
    if key == "rust":
        from .rust_backend import RustBackend

        backend: SBTBackend = RustBackend()
    elif key in ("numpy", "python", "reference"):
        from .numpy_backend import NumpyBackend

        backend = NumpyBackend()
    else:
        raise ValueError(f"unknown backend {name!r}; choose 'Rust' or 'NumPy'")
    _CACHE[key] = backend
    return backend


__all__ = ["KernelOptions", "ResponseTables", "SBTBackend", "SegmentArrays", "get_backend"]
