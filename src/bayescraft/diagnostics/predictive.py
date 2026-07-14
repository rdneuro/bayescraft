"""Posterior predictive checks: Bayesian p-values for a test statistic.

A posterior predictive check asks whether the fitted model can reproduce a salient feature
of the data. It compares a test statistic evaluated on the observed data to its
distribution under replicated datasets drawn from the posterior predictive. A Bayesian
p-value near 0 or 1 flags a feature the model cannot capture.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ["bayesian_p_value", "STATISTICS"]

# named convenience statistics operating over the observation axis
STATISTICS: dict[str, Callable] = {
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "max": np.max,
    "median": np.median,
}


def _resolve_statistic(statistic) -> Callable:
    if callable(statistic):
        return statistic
    if statistic in STATISTICS:
        return STATISTICS[statistic]
    raise ValueError(
        f"Unknown statistic {statistic!r}. Use a callable or one of {list(STATISTICS)}."
    )


def bayesian_p_value(estimator, y, statistic="mean") -> dict:
    """Compute a posterior-predictive Bayesian p-value for a test statistic.

    Parameters
    ----------
    estimator : BayesianEstimator
        A fitted estimator whose ``idata_`` contains an in-sample
        ``posterior_predictive`` group.
    y : array-like of shape (n_samples,)
        The observed targets.
    statistic : str or callable, default="mean"
        Test statistic applied over the observation axis. Strings select from
        :data:`STATISTICS`; a callable receives a 1-D array and returns a scalar.

    Returns
    -------
    dict
        ``{"p_value", "t_observed", "t_replicated_mean"}``. ``p_value`` is
        ``P(T(y_rep) >= T(y_obs))``.
    """
    func = _resolve_statistic(statistic)
    y = np.asarray(y, dtype=float)

    outcome = estimator._outcome_name
    try:
        ppc = estimator.idata_.posterior_predictive[outcome]
    except (AttributeError, KeyError) as exc:
        raise ValueError(
            "No in-sample posterior_predictive group found on the fitted estimator."
        ) from exc

    # (chain, draw, obs) -> (n_draws, obs)
    reps = np.asarray(ppc.values)
    reps = reps.reshape(-1, reps.shape[-1])
    t_rep = np.array([func(rep) for rep in reps])
    t_obs = float(func(y))
    p_value = float(np.mean(t_rep >= t_obs))
    return {
        "p_value": p_value,
        "t_observed": t_obs,
        "t_replicated_mean": float(t_rep.mean()),
    }
