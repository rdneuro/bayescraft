"""Data-driven priors from a holdout (pilot) dataset.

Sometimes a pilot study or a held-out split carries information you want to feed forward
as an informative prior for the main analysis. This module fits a GLM-family reference
model on the holdout and derives weakly-informative prior *scales* from the spread of its
standardized-coefficient posterior, returning a reference estimator preconfigured with
those scales.

This targets the flat GLM family (whose priors are ``Normal(0, coef_prior_scale)`` on the
standardized scale, with a ``"beta"``/``"intercept"`` posterior). Use the returned
estimator to fit the main dataset.
"""
from __future__ import annotations

import numpy as np

__all__ = ["prior_from_holdout", "pooled_scale"]


def pooled_scale(draws, inflation: float = 2.0) -> float:
    """Return ``inflation`` times the pooled standard deviation of posterior draws.

    Parameters
    ----------
    draws : array-like
        Posterior draws (any shape); pooled across all elements.
    inflation : float, default=2.0
        Multiplier that widens the derived scale so the prior stays weakly informative.

    Returns
    -------
    float
    """
    return float(inflation * np.std(np.asarray(draws, dtype=float)))


def prior_from_holdout(reference, X, y, *, inflation: float = 2.0):
    """Fit ``reference`` on holdout data and return an estimator with informed prior scales.

    Parameters
    ----------
    reference : bayescraft GLM-family estimator
        A flat GLM estimator (e.g. :class:`~bayescraft.BayesianLinearRegression`). Must
        expose ``coef_prior_scale`` and ``intercept_prior_scale`` parameters.
    X, y : array-like
        Holdout (pilot) design matrix and targets.
    inflation : float, default=2.0
        Widening factor applied to the derived scales.

    Returns
    -------
    dict
        ``{"coef_prior_scale", "intercept_prior_scale", "estimator", "holdout_summary"}``
        where ``estimator`` is a clone of ``reference`` preconfigured with the derived
        scales, ready to fit on the main dataset.

    Raises
    ------
    ValueError
        If ``reference`` does not expose the expected prior-scale parameters, or if its
        fitted posterior lacks the ``"beta"``/``"intercept"`` variables.
    """
    from sklearn.base import clone

    params = reference.get_params()
    if "coef_prior_scale" not in params or "intercept_prior_scale" not in params:
        raise ValueError(
            "prior_from_holdout targets the flat GLM family (needs coef_prior_scale and "
            "intercept_prior_scale parameters)."
        )

    holdout_model = clone(reference).fit(X, y)
    posterior = holdout_model.idata_.posterior
    if "beta" not in posterior or "intercept" not in posterior:
        raise ValueError(
            "Holdout model posterior lacks 'beta'/'intercept'; prior_from_holdout supports "
            "the flat GLM family only."
        )

    coef_scale = pooled_scale(posterior["beta"].values, inflation)
    intercept_scale = pooled_scale(posterior["intercept"].values, inflation)
    coef_scale = coef_scale if coef_scale > 0 else params["coef_prior_scale"]
    intercept_scale = intercept_scale if intercept_scale > 0 else params["intercept_prior_scale"]

    estimator = clone(reference).set_params(
        coef_prior_scale=coef_scale, intercept_prior_scale=intercept_scale
    )
    return {
        "coef_prior_scale": coef_scale,
        "intercept_prior_scale": intercept_scale,
        "estimator": estimator,
        "holdout_summary": holdout_model.summary_,
    }
