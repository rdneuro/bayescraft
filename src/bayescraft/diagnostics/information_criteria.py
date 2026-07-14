"""Predictive-accuracy diagnostics: LOO/WAIC, model comparison, and Pareto-k triage.

These wrap ArviZ's information-criteria machinery and add an *actionable* Pareto-k
summary that turns the raw diagnostic into counts and the specific observation indices a
user needs to look at.
"""
from __future__ import annotations

import numpy as np

from ..config import PARETO_K_GOOD, PARETO_K_OK

__all__ = [
    "summarize",
    "compute_loo",
    "compute_waic",
    "compare",
    "pareto_k_summary",
]


def summarize(idata, *, var_names=None, hdi_prob: float = 0.94):
    """Return an ``az.summary`` table (mean, sd, HDI, ESS, R-hat) for the posterior."""
    import arviz as az

    return az.summary(idata, var_names=var_names, hdi_prob=hdi_prob)


def compute_loo(idata):
    """Compute PSIS-LOO, returning ``None`` (not raising) if it cannot be computed."""
    import arviz as az

    try:
        return az.loo(idata, pointwise=True)
    except (TypeError, KeyError, ValueError):
        return None


def compute_waic(idata):
    """Compute WAIC, returning ``None`` (not raising) if it cannot be computed."""
    import arviz as az

    try:
        return az.waic(idata, pointwise=True)
    except (TypeError, KeyError, ValueError):
        return None


def _as_idata(obj):
    """Accept a fitted estimator or an InferenceData and return the InferenceData."""
    return obj.idata_ if hasattr(obj, "idata_") else obj


def compare(models, *, ic: str = "loo", method: str = "stacking"):
    """Compare models by predictive accuracy, with model-averaging weights.

    Parameters
    ----------
    models : dict[str, estimator or InferenceData]
        Named fitted estimators (or their ``idata_``) to compare.
    ic : {"loo", "waic"}, default="loo"
        Information criterion.
    method : {"stacking", "BB-pseudo-BMA", "pseudo-BMA"}, default="stacking"
        Weighting scheme. Stacking of predictive distributions is the recommended
        default in the M-open setting (no candidate is the true model).

    Returns
    -------
    pandas.DataFrame
        The ArviZ comparison table; the ``weight`` column holds the model-averaging
        weights.
    """
    import arviz as az

    idatas = {name: _as_idata(model) for name, model in models.items()}
    return az.compare(idatas, ic=ic, method=method)


def pareto_k_summary(obj, *, good: float = PARETO_K_GOOD, ok: float = PARETO_K_OK) -> dict:
    """Turn PSIS-LOO Pareto-k values into an actionable report.

    Parameters
    ----------
    obj : fitted estimator or arviz.ELPDData
        A fitted estimator (uses its ``loo_``) or a LOO result directly.
    good, ok : float
        Band thresholds; ``k < good`` is reliable, ``good <= k < ok`` is borderline, and
        ``k >= ok`` flags an influential observation where PSIS is unreliable.

    Returns
    -------
    dict
        ``{"n_good", "n_ok", "n_bad", "max_k", "bad_indices"}`` where ``bad_indices`` are
        the observation indices with ``k >= ok`` (candidates for ``reloo``).
    """
    loo = obj.loo_ if hasattr(obj, "loo_") else obj
    if loo is None:
        raise ValueError("No LOO result available (was the model fit with log_likelihood?).")
    k = np.asarray(loo.pareto_k.values if hasattr(loo.pareto_k, "values") else loo.pareto_k)
    return {
        "n_good": int((k < good).sum()),
        "n_ok": int(((k >= good) & (k < ok)).sum()),
        "n_bad": int((k >= ok).sum()),
        "max_k": float(k.max()) if k.size else float("nan"),
        "bad_indices": np.where(k >= ok)[0],
    }
