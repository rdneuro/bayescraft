"""Predictive model stacking.

Rather than selecting a single "best" model, stacking combines several models into one
predictive distribution whose leave-one-out predictive density is optimized. The weights
come from ArviZ's stacking of predictive distributions (the same machinery behind
:func:`bayescraft.compare`), so this estimator does not re-implement the optimization -- it
fits the members, reads the stacking weights, and forms the weighted predictive.

Members must be LOO-comparable regressors fit on identical observations (any bayescraft
PyMC-family regressor qualifies).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from ..diagnostics import compare

__all__ = ["StackingEnsemble", "STACKING_METHODS"]

STACKING_METHODS = ("stacking", "BB-pseudo-BMA", "pseudo-BMA")


class StackingEnsemble(RegressorMixin, BaseEstimator):
    """Combine several Bayesian regressors by LOO predictive stacking.

    Parameters
    ----------
    estimators : list of (str, estimator) tuples
        Named member regressors (like scikit-learn's ``VotingRegressor``). Each is cloned
        and fit on the same data.
    method : {"stacking", "BB-pseudo-BMA", "pseudo-BMA"}, default="stacking"
        Weighting scheme. Stacking of predictive distributions is recommended in the
        M-open setting; the pseudo-BMA variants are simpler LOO-based Akaike-style weights.

    Attributes
    ----------
    estimators_ : list of fitted estimators
    names_ : list of str
    weights_ : np.ndarray of shape (n_estimators,)
        Combination weights (non-negative, summing to 1). Stacking can set some to 0.
    weights_dict_ : dict
        Weights keyed by member name.
    comparison_ : pandas.DataFrame
        The full ArviZ comparison table.

    Notes
    -----
    All members must be fit on the same observations and record a log-likelihood (bayescraft
    estimators do, automatically). Stacking weights of exactly 0 effectively drop a member.
    """

    def __init__(self, estimators, *, method: str = "stacking"):
        self.estimators = estimators
        self.method = method

    def fit(self, X, y):
        """Fit all members and compute stacking weights.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self : object
        """
        if self.method not in STACKING_METHODS:
            raise ValueError(
                f"Unknown method {self.method!r}. Use one of {STACKING_METHODS}."
            )
        from sklearn.base import clone

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.names_ = [name for name, _ in self.estimators]
        self.estimators_ = [clone(est).fit(X, y) for _, est in self.estimators]

        idata_map = {
            name: est.idata_
            for name, est in zip(self.names_, self.estimators_, strict=True)
        }
        table = compare(idata_map, method=self.method)
        self.comparison_ = table
        self.weights_ = np.array([float(table.loc[name, "weight"]) for name in self.names_])
        self.weights_dict_ = dict(zip(self.names_, self.weights_, strict=True))
        return self

    def predict(self, X):
        """Return the weighted-average predictive mean across members.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        check_is_fitted(self)
        member_preds = np.stack([est.predict(X) for est in self.estimators_], axis=0)  # (K, n)
        return (self.weights_[:, None] * member_preds).sum(axis=0)

    def predict_dist(self, X, *, total_draws: int = 4000, random_state=0):
        """Return draws from the stacked predictive distribution (a weighted mixture).

        Each member contributes a share of the draws proportional to its weight.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        total_draws : int, default=4000
            Approximate total number of pooled predictive draws.
        random_state : int, default=0

        Returns
        -------
        np.ndarray of shape (n_draws, n_samples)
        """
        check_is_fitted(self)
        rng = np.random.default_rng(random_state)
        pooled = []
        for weight, est in zip(self.weights_, self.estimators_, strict=True):
            if weight <= 0:
                continue
            draws = est.predict_dist(X)
            arr = np.asarray(getattr(draws, "values", draws))
            arr = arr.reshape(-1, arr.shape[-1])  # (n_member_draws, n_samples)
            n_take = int(round(weight * total_draws))
            if n_take <= 0:
                continue
            idx = rng.integers(0, arr.shape[0], size=n_take)
            pooled.append(arr[idx])
        if not pooled:
            n_samples = np.asarray(X).shape[0]
            return np.empty((0, n_samples))
        return np.concatenate(pooled, axis=0)
