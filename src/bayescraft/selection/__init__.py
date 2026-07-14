"""Predictive variable selection (``bayescraft.selection``).

Find a minimal subset of predictors that keeps a reference model's predictive performance,
using LOO-based forward search. See :mod:`bayescraft.selection._selection`.
"""
from __future__ import annotations

from ._selection import PredictiveVariableSelector, apply_selection_rule

__all__ = ["PredictiveVariableSelector", "apply_selection_rule"]
