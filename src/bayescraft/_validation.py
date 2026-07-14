"""Input-validation helpers shared by all estimators.

These wrap scikit-learn's battle-tested validators and, as a side effect, populate the
sklearn-conventional metadata attributes (``n_features_in_`` and, when available,
``feature_names_in_``) so that fitted estimators behave like first-class sklearn objects.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .base import BayesianEstimator


def _extract_feature_names(X) -> np.ndarray | None:
    """Return column names as an object array if ``X`` is a pandas DataFrame, else None."""
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    return np.asarray(columns, dtype=object)


def validate_fit_data(
    estimator: BayesianEstimator,
    X,
    y,
    *,
    y_numeric: bool = True,
    multi_output: bool = False,
):
    """Validate and coerce ``(X, y)`` at fit time, setting sklearn fitted metadata.

    Parameters
    ----------
    estimator : BayesianEstimator
        The estimator being fitted; ``n_features_in_`` and (optionally)
        ``feature_names_in_`` are set on it as a side effect.
    X : array-like of shape (n_samples, n_features)
        Design matrix. Coerced to a float64 numpy array.
    y : array-like of shape (n_samples,) or (n_samples, n_targets)
        Target values. Coerced to a numeric array when ``y_numeric`` is True.
    y_numeric : bool, default=True
        Whether to require ``y`` to be numeric (True for regression/count models,
        False for classifiers that accept string labels).
    multi_output : bool, default=False
        Whether to allow 2D ``y``.

    Returns
    -------
    X : np.ndarray of shape (n_samples, n_features)
        Validated design matrix, dtype float64.
    y : np.ndarray
        Validated targets.
    """
    feature_names = _extract_feature_names(X)
    X, y = check_X_y(
        X,
        y,
        y_numeric=y_numeric,
        multi_output=multi_output,
        dtype=np.float64,
        ensure_2d=True,
        allow_nd=False,
    )
    estimator.n_features_in_ = X.shape[1]
    if feature_names is not None:
        estimator.feature_names_in_ = feature_names
    return X, y


def validate_predict_data(estimator: BayesianEstimator, X) -> np.ndarray:
    """Validate ``X`` at prediction time against the fitted feature dimension.

    Parameters
    ----------
    estimator : BayesianEstimator
        A fitted estimator.
    X : array-like of shape (n_samples, n_features)
        New design matrix.

    Returns
    -------
    np.ndarray of shape (n_samples, n_features)
        Validated design matrix, dtype float64.

    Raises
    ------
    NotFittedError
        If the estimator has not been fitted.
    ValueError
        If the number of features does not match the fitted model.
    """
    check_is_fitted(estimator)
    X = check_array(X, dtype=np.float64, ensure_2d=True, allow_nd=False)
    if X.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"X has {X.shape[1]} features, but {type(estimator).__name__} "
            f"was fitted with {estimator.n_features_in_} features."
        )
    return X
