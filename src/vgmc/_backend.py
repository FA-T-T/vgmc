"""Selection of the compiled Rust numerical backend.

The package ships a pure-Python reference implementation and an optional
compiled extension, ``vgmc._rust``. The extension accelerates the hot
numerical kernels without changing public contracts:

* fixed-library precision assembly, factorization, refinement and audits;
* Schur-guided candidate growth and batched group scores;
* QWC grouping, product-basis completion and visibility queries;
* pure-state Pauli covariance blocks.

Selection order: :func:`set_backend` (or :func:`use_backend`), then the
``VGMC_BACKEND`` environment variable (``auto``, ``rust`` or ``python``),
then ``auto``. ``auto`` uses Rust whenever the extension imports.
``VGMC_RUST_LINEAR`` (``auto``, ``dense``, ``sparse`` or ``matrix_free``)
overrides the precision-solve strategy chosen from problem size, ridge and
Cholesky fill.

Examples:
    >>> from vgmc import get_backend, use_backend
    >>> with use_backend("python"):
    ...     get_backend()
    'python'
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
import os
from typing import Any

_extension: Any
try:  # pragma: no cover - availability depends on the build
    from . import _rust as _extension
except ImportError:  # pragma: no cover - exercised without a compiled build
    _extension = None

_CHOICES = ("auto", "rust", "python")
_LINEAR = ("auto", "dense", "sparse", "matrix_free")
_override: str | None = None


def rust_available() -> bool:
    """Return whether the compiled extension imported successfully."""
    return _extension is not None


def _requested() -> str:
    value = _override or os.environ.get("VGMC_BACKEND", "auto").lower()
    if value not in _CHOICES:
        raise ValueError(f"VGMC_BACKEND must be one of {_CHOICES}")
    return value


def get_backend() -> str:
    """Return the effective numerical backend, ``rust`` or ``python``.

    Raises:
        ImportError: ``rust`` was requested but the extension is missing.
    """
    requested = _requested()
    if requested == "python":
        return "python"
    if _extension is None:
        if requested == "rust":
            raise ImportError("The vgmc._rust extension is not available")
        return "python"
    return "rust"


def set_backend(name: str | None) -> None:
    """Select ``auto``, ``rust`` or ``python``; ``None`` restores defaults.

    Raises:
        ValueError: The name is not a known backend.
        ImportError: ``rust`` was requested but the extension is missing.
    """
    global _override
    if name is not None and name not in _CHOICES:
        raise ValueError(f"Backend must be one of {_CHOICES}")
    previous, _override = _override, name
    try:
        get_backend()
    except ImportError:
        _override = previous
        raise


@contextmanager
def use_backend(name: str) -> Iterator[None]:
    """Temporarily select a backend within a ``with`` block."""
    global _override
    previous = _override
    set_backend(name)
    try:
        yield
    finally:
        _override = previous


def rust_enabled() -> bool:
    """Return whether numerical kernels should dispatch to Rust."""
    return get_backend() == "rust"


def extension() -> Any:
    """Return the compiled extension module."""
    if _extension is None:
        raise ImportError("The vgmc._rust extension is not available")
    return _extension


def linear_choice() -> str:
    """Return the requested precision-solve strategy for the Rust engine."""
    value = os.environ.get("VGMC_RUST_LINEAR", "auto").lower()
    if value not in _LINEAR:
        raise ValueError(f"VGMC_RUST_LINEAR must be one of {_LINEAR}")
    return value


@lru_cache(maxsize=16)
def _table(words: tuple[str, ...]) -> Any:
    return extension().PauliTable(list(words))


def pauli_table(words: Sequence[str]) -> Any:
    """Return a cached bit-packed Pauli table for validated words."""
    return _table(tuple(words))


def covariance_source(provider: object) -> dict[str, Any] | None:
    """Describe a provider that Rust kernels can read without callbacks.

    Returns:
        ``{"matrix": array}`` for :class:`~vgmc.covariance.Covariance`,
        ``{"state": kernel}`` for :class:`~vgmc.state.StateCovariance`, or
        ``None`` for other providers, which keep their Python callbacks.
    """
    from .covariance import Covariance
    from .state import StateCovariance

    if type(provider) is Covariance:
        return {"matrix": provider.matrix}
    if type(provider) is StateCovariance:
        return {"state": provider.rust_kernel()}
    return None
