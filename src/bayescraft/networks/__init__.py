"""Bayesian networks and causal inference (``bayescraft.networks``).

The discrete-graph family: structure learning, conditional probability tables, conditional
queries, and do-calculus interventions over a learned DAG. Distinct in API and fitted
structure from the PyMC continuous family. Requires ``pip install bayescraft[networks]``.
See :mod:`bayescraft.networks.bayesian_network`.
"""
from __future__ import annotations

from .bayesian_network import BayesianNetwork

__all__ = ["BayesianNetwork"]
