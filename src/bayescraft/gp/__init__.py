"""Gaussian-process models (``bayescraft.gp``).

Exact GPs for small-to-moderate data and the scalable Hilbert-space approximation (HSGP)
for larger problems or as a smooth component inside a bigger model. See
:mod:`bayescraft.gp.gp` for the estimators and :mod:`bayescraft.gp._kernels` for the
supported stationary kernels.
"""
from __future__ import annotations

from ._kernels import SUPPORTED_KERNELS
from .gp import BayesianGPRegression, BayesianHSGPRegression

__all__ = ["BayesianGPRegression", "BayesianHSGPRegression", "SUPPORTED_KERNELS"]
