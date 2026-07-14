"""Convergence diagnostics: the fit-time quality gate.

Thin, defensively-written wrappers over ArviZ. ArviZ is imported lazily so that importing
:mod:`bayescraft` stays lightweight.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import ESS_THRESHOLD, MAX_DIVERGENCES, RHAT_THRESHOLD

__all__ = ["ConvergenceReport", "convergence_report", "count_divergences"]


@dataclass
class ConvergenceReport:
    """Structured summary of MCMC convergence diagnostics.

    Attributes
    ----------
    max_rhat : float
        Largest split-R-hat across monitored variables (want < 1.01).
    min_ess_bulk : float
        Smallest bulk effective sample size (want >= 400).
    min_ess_tail : float
        Smallest tail effective sample size (want >= 400).
    n_divergences : int
        Total number of divergent transitions (want 0).
    converged : bool
        True only if every gate above passes.
    """

    max_rhat: float
    min_ess_bulk: float
    min_ess_tail: float
    n_divergences: int
    converged: bool

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        status = "CONVERGED" if self.converged else "NOT CONVERGED"
        return (
            f"ConvergenceReport({status}: max_rhat={self.max_rhat:.4f}, "
            f"min_ess_bulk={self.min_ess_bulk:.0f}, min_ess_tail={self.min_ess_tail:.0f}, "
            f"n_divergences={self.n_divergences})"
        )


def _dataset_extreme(dataset, reducer) -> float:
    """Reduce every data variable of an xarray Dataset to a single extreme scalar."""
    values = [
        reducer(np.asarray(var.values, dtype=float)) for var in dataset.data_vars.values()
    ]
    if not values:
        return float("nan")
    return float(reducer(values))


def count_divergences(idata) -> int:
    """Return the total number of divergent transitions, or 0 if not recorded."""
    try:
        sample_stats = idata.sample_stats
    except AttributeError:
        return 0
    if "diverging" not in sample_stats:
        return 0
    return int(np.asarray(sample_stats["diverging"].values).sum())


def convergence_report(
    idata,
    *,
    var_names=None,
    rhat_threshold: float = RHAT_THRESHOLD,
    ess_threshold: float = ESS_THRESHOLD,
    max_divergences: int = MAX_DIVERGENCES,
) -> ConvergenceReport:
    """Compute the convergence gate for a fitted posterior.

    Parameters
    ----------
    idata : arviz.InferenceData
    var_names : list of str, optional
        Restrict diagnostics to these variables. Defaults to all posterior variables.
    rhat_threshold, ess_threshold, max_divergences
        Gate thresholds; see :mod:`bayescraft.config`.

    Returns
    -------
    ConvergenceReport
    """
    import arviz as az

    rhat = az.rhat(idata, var_names=var_names)
    ess_bulk = az.ess(idata, var_names=var_names, method="bulk")
    ess_tail = az.ess(idata, var_names=var_names, method="tail")

    max_rhat = _dataset_extreme(rhat, np.nanmax)
    min_ess_bulk = _dataset_extreme(ess_bulk, np.nanmin)
    min_ess_tail = _dataset_extreme(ess_tail, np.nanmin)
    n_div = count_divergences(idata)

    converged = bool(
        (np.isfinite(max_rhat) and max_rhat < rhat_threshold)
        and (np.isfinite(min_ess_bulk) and min_ess_bulk >= ess_threshold)
        and (np.isfinite(min_ess_tail) and min_ess_tail >= ess_threshold)
        and (n_div <= max_divergences)
    )
    return ConvergenceReport(
        max_rhat=max_rhat,
        min_ess_bulk=min_ess_bulk,
        min_ess_tail=min_ess_tail,
        n_divergences=n_div,
        converged=converged,
    )
