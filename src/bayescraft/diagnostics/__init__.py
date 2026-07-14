"""Model criticism and validation (``bayescraft.diagnostics``).

The rigor toolkit: the fit-time convergence gate, predictive-accuracy information criteria
with model comparison, simulation-based calibration, and posterior predictive checks. The
names from the original single-module diagnostics remain importable from here.
"""
from __future__ import annotations

from .convergence import ConvergenceReport, convergence_report, count_divergences
from .information_criteria import (
    compare,
    compute_loo,
    compute_waic,
    pareto_k_summary,
    summarize,
)
from .predictive import bayesian_p_value
from .sbc import (
    SBCResult,
    compute_ranks,
    rank_uniformity_pvalue,
    simulation_based_calibration,
)

__all__ = [
    # convergence
    "ConvergenceReport",
    "convergence_report",
    "count_divergences",
    # information criteria / comparison
    "summarize",
    "compute_loo",
    "compute_waic",
    "compare",
    "pareto_k_summary",
    # simulation-based calibration
    "SBCResult",
    "simulation_based_calibration",
    "compute_ranks",
    "rank_uniformity_pvalue",
    # predictive checks
    "bayesian_p_value",
]
