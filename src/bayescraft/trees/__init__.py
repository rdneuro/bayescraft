"""Bayesian Additive Regression Trees (``bayescraft.trees``).

Nonparametric sum-of-trees regression and classification with calibrated uncertainty and
minimal tuning. Requires the optional ``pymc-bart`` dependency (``pip install
bayescraft[trees]``). See :mod:`bayescraft.trees._bart`.
"""
from __future__ import annotations

from ._bart import BayesianBARTClassifier, BayesianBARTRegressor

__all__ = ["BayesianBARTRegressor", "BayesianBARTClassifier"]
