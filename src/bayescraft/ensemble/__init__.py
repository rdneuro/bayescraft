"""Predictive model averaging (``bayescraft.ensemble``).

Combine multiple Bayesian regressors into a single predictive distribution by LOO
stacking. See :mod:`bayescraft.ensemble._ensemble`.
"""
from __future__ import annotations

from ._ensemble import StackingEnsemble

__all__ = ["StackingEnsemble"]
