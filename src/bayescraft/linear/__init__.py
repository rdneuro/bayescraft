"""Bayesian generalized linear models (``bayescraft.linear``).

The workhorse family: regression and classification with calibrated uncertainty and a
single ``.fit(X, y)`` surface. See :mod:`bayescraft.linear.glm` for the estimators and
:mod:`bayescraft.linear._families` for the supported observation families.
"""
from __future__ import annotations

from ._families import DEFAULT_LINKS, SUPPORTED_FAMILIES
from .glm import (
    BayesianGLM,
    BayesianLinearRegression,
    BayesianLogisticRegression,
    BayesianNegativeBinomialRegression,
    BayesianPoissonRegression,
    BayesianRobustRegression,
)

__all__ = [
    "BayesianGLM",
    "BayesianLinearRegression",
    "BayesianRobustRegression",
    "BayesianPoissonRegression",
    "BayesianNegativeBinomialRegression",
    "BayesianLogisticRegression",
    "SUPPORTED_FAMILIES",
    "DEFAULT_LINKS",
]
