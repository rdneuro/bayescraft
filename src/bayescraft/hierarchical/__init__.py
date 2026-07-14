"""Hierarchical (multilevel) models (``bayescraft.hierarchical``).

Partial-pooling regression that borrows strength across groups, with the non-centered
parameterization by default. See :mod:`bayescraft.hierarchical.regression`.
"""
from __future__ import annotations

from .regression import BayesianHierarchicalRegression, encode_group_labels

__all__ = ["BayesianHierarchicalRegression", "encode_group_labels"]
