"""Inference-backend resolution for the PyMC estimator family.

The PyMC family decouples the model graph from the sampler: a single model can be sampled
by any NUTS backend via PyMC's ``nuts_sampler`` argument. This module turns a
user-facing ``backend`` string (including ``"auto"``) into a concrete ``nuts_sampler``
value, checking availability so failures are loud and early rather than deep inside a
sampling call.
"""
from __future__ import annotations

import importlib.util

from .config import AUTO_BACKEND_PREFERENCE, VALID_BACKENDS
from .exceptions import BackendNotAvailableError

__all__ = ["is_backend_available", "resolve_nuts_sampler"]


def is_backend_available(name: str) -> bool:
    """Return whether an inference backend is importable in the current environment.

    Parameters
    ----------
    name : str
        Backend name. ``"pymc"`` is always available (it ships with PyMC); the JAX/Rust
        backends are checked by import-spec lookup without importing them.

    Returns
    -------
    bool
    """
    if name == "pymc":
        return True
    return importlib.util.find_spec(name) is not None


def resolve_nuts_sampler(backend: str = "auto") -> str:
    """Resolve a user-facing backend name to a concrete PyMC ``nuts_sampler`` string.

    Parameters
    ----------
    backend : str, default="auto"
        One of ``{"auto", "pymc", "nutpie", "numpyro", "blackjax"}``. When ``"auto"``,
        the first importable backend in the preference order is chosen, falling back to
        the always-available ``"pymc"`` sampler.

    Returns
    -------
    str
        A value suitable to pass as ``pm.sample(nuts_sampler=...)``.

    Raises
    ------
    ValueError
        If ``backend`` is not a recognized name.
    BackendNotAvailableError
        If a specific (non-auto) backend is requested but is not importable.
    """
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}. Valid options are {VALID_BACKENDS}."
        )

    if backend != "auto":
        if not is_backend_available(backend):
            raise BackendNotAvailableError(
                f"Backend {backend!r} is not installed. Install it, or use "
                f"backend='auto' to fall back to an available sampler."
            )
        return backend

    for candidate in AUTO_BACKEND_PREFERENCE:
        if is_backend_available(candidate):
            return candidate
    return "pymc"
