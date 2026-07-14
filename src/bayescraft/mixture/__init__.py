"""Bayesian mixture models (``bayescraft.mixture``).

Density estimation and clustering with calibrated uncertainty: a finite Gaussian mixture
and a nonparametric Dirichlet-process mixture that infers the number of clusters. See
:mod:`bayescraft.mixture._mixture`.
"""
from __future__ import annotations

from ._mixture import BayesianDirichletProcessMixture, BayesianGaussianMixture

__all__ = ["BayesianGaussianMixture", "BayesianDirichletProcessMixture"]
