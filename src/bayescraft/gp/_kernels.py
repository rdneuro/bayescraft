"""Covariance (kernel) registry for :mod:`bayescraft.gp`.

Only stationary kernels are exposed, because both the exact GP and the Hilbert-space
approximation build on them (HSGP requires a stationary kernel with a known spectral
density). Kernel-name validation is pure (no PyMC) and unit-testable; the actual
covariance construction is a thin, lazily-imported wrapper over ``pm.gp.cov``.
"""
from __future__ import annotations

__all__ = ["SUPPORTED_KERNELS", "validate_kernel", "build_cov"]

SUPPORTED_KERNELS: tuple[str, ...] = ("rbf", "matern32", "matern52")


def validate_kernel(kernel: str) -> None:
    """Raise ``ValueError`` if ``kernel`` is not a supported stationary kernel."""
    if kernel not in SUPPORTED_KERNELS:
        raise ValueError(
            f"Unknown kernel {kernel!r}. Supported kernels: {SUPPORTED_KERNELS}."
        )


def build_cov(kernel: str, input_dim: int, ls, amplitude_sq):
    """Construct a scaled stationary covariance function on the active PyMC model.

    Parameters
    ----------
    kernel : str
        One of :data:`SUPPORTED_KERNELS`.
    input_dim : int
        Number of input dimensions.
    ls : tensor or array
        Lengthscale(s). A vector enables automatic relevance determination (one
        lengthscale per input dimension).
    amplitude_sq : tensor or float
        Marginal variance (amplitude squared) multiplying the base kernel.

    Returns
    -------
    pymc.gp.cov.Covariance
    """
    import pymc as pm

    base = {
        "rbf": pm.gp.cov.ExpQuad,
        "matern32": pm.gp.cov.Matern32,
        "matern52": pm.gp.cov.Matern52,
    }[kernel]
    return amplitude_sq * base(input_dim, ls=ls)
