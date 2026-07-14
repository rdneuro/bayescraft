"""Shared scaling helpers used by the regression families.

Predictors are standardized inside the model graph for sampling efficiency, but users
expect coefficients on the original data scale (as in scikit-learn). These pure-numpy
functions perform that back-transform on posterior draws. They are deliberately free of
PyMC so they can be unit-tested in isolation and reused by both the flat GLM family and
the hierarchical family (including per-group, higher-dimensional draw arrays).

The affine identity behind the transform, for a linear predictor
``eta = a_std + sum_j b_std_j (x_j - mean_j) / scale_j``:

    b_orig_j    = b_std_j / scale_j
    a_orig      = a_std - sum_j b_std_j * mean_j / scale_j
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "standardize_stats",
    "back_transform_coef",
    "back_transform_intercept",
    "hdi_1d",
]


def standardize_stats(X, standardize: bool = True):
    """Return per-feature centering and scaling statistics.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
    standardize : bool, default=True
        If False, returns zero means and unit scales (a no-op transform).

    Returns
    -------
    mean : np.ndarray of shape (n_features,)
    scale : np.ndarray of shape (n_features,)
        Standard deviations, with any zero (constant column) replaced by 1.0.
    """
    X = np.asarray(X, dtype=float)
    n_features = X.shape[1]
    if standardize:
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale = np.where(scale == 0.0, 1.0, scale)  # guard constant columns
    else:
        mean = np.zeros(n_features, dtype=float)
        scale = np.ones(n_features, dtype=float)
    return mean, scale


def back_transform_coef(beta_std, x_scale):
    """Map standardized-scale coefficients to the original predictor scale.

    Broadcasts over any leading axes, so it works for flat ``(n_draws, n_features)`` and
    grouped ``(n_draws, n_groups, n_features)`` draw arrays alike.
    """
    beta_std = np.asarray(beta_std, dtype=float)
    x_scale = np.asarray(x_scale, dtype=float)
    return beta_std / x_scale


def back_transform_intercept(intercept_std, beta_std, x_mean, x_scale):
    """Map a standardized-scale intercept to the original scale.

    Parameters
    ----------
    intercept_std : np.ndarray of shape (..., )
        Intercept draws (leading axes may include a group axis).
    beta_std : np.ndarray of shape (..., n_features)
        Coefficient draws whose last axis is the feature axis; its leading axes must
        broadcast against ``intercept_std``.
    x_mean, x_scale : np.ndarray of shape (n_features,)

    Returns
    -------
    np.ndarray
        Intercept draws on the original scale, same shape as ``intercept_std``.
    """
    beta_std = np.asarray(beta_std, dtype=float)
    x_mean = np.asarray(x_mean, dtype=float)
    x_scale = np.asarray(x_scale, dtype=float)
    offset = (beta_std * (x_mean / x_scale)).sum(axis=-1)
    return np.asarray(intercept_std, dtype=float) - offset


def hdi_1d(draws, hdi_prob: float = 0.94) -> np.ndarray:
    """Return the narrowest ``hdi_prob`` highest-density interval of 1D samples.

    A small, dependency-free HDI so intervals can be computed on back-transformed draws
    without relying on ArviZ's array-shape conventions.

    Parameters
    ----------
    draws : array-like of shape (n_samples,)
    hdi_prob : float, default=0.94

    Returns
    -------
    np.ndarray of shape (2,)
        Lower and upper interval bounds.
    """
    x = np.sort(np.asarray(draws, dtype=float).ravel())
    n = x.shape[0]
    if n == 0:
        return np.array([np.nan, np.nan])
    interval_idx = int(np.floor(hdi_prob * n))
    if interval_idx < 1:
        return np.array([x[0], x[-1]])
    widths = x[interval_idx:] - x[: n - interval_idx]
    lower = int(np.argmin(widths))
    return np.array([x[lower], x[lower + interval_idx]])
