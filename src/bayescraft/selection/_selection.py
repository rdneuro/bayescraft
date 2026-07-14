"""Predictive variable selection by LOO-based forward search.

Given a rich *reference* model, this finds a minimal subset of predictors that retains the
reference's predictive performance. It grows the model greedily -- at each step adding the
predictor that most improves leave-one-out expected log predictive density (elpd) -- and
then reports the smallest model along that path whose elpd is within one standard error of
the best (the standard projection-predictive stopping heuristic).

Relationship to projpred/kulprit
--------------------------------
The Kullback-Leibler *projection*-predictive method (R's projpred; Python's kulprit) is
more sample-efficient: it projects the reference posterior onto submodels rather than
refitting them. kulprit, however, operates specifically on Bambi models. This selector is
self-contained -- it reuses bayescraft's own estimators and LOO machinery, refitting each
submodel -- so it works directly with the library's models at the cost of more computation
(O(p^2) refits along the forward path). For the exact projection method, use kulprit with a
Bambi reference model.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted

from ..diagnostics import compare, compute_loo
from ..linear import BayesianLinearRegression

__all__ = ["PredictiveVariableSelector", "apply_selection_rule"]

_RULES = ("se", "best")


def apply_selection_rule(sizes, elpd, elpd_diff, dse, rule: str = "se") -> int:
    """Choose a model size from a LOO solution path.

    Parameters
    ----------
    sizes : np.ndarray of shape (n_path,)
        Candidate model sizes (number of predictors).
    elpd : np.ndarray of shape (n_path,)
        LOO elpd of each path model.
    elpd_diff : np.ndarray of shape (n_path,)
        Non-negative difference in elpd to the best path model (0 for the best).
    dse : np.ndarray of shape (n_path,)
        Standard error of that difference (0 for the best).
    rule : {"se", "best"}, default="se"
        ``"best"`` picks the maximum-elpd size; ``"se"`` picks the smallest size whose
        elpd is within one standard error of the best.

    Returns
    -------
    int
        The chosen model size.
    """
    sizes = np.asarray(sizes)
    elpd = np.asarray(elpd, dtype=float)
    if rule == "best":
        return int(sizes[int(np.argmax(elpd))])
    if rule == "se":
        within = np.asarray(elpd_diff, dtype=float) <= np.asarray(dse, dtype=float)
        candidate = sizes[within]
        return int(candidate.min()) if candidate.size else int(sizes[int(np.argmax(elpd))])
    raise ValueError(f"Unknown rule {rule!r}. Use one of {_RULES}.")


def _loo_elpd(idata) -> float:
    loo = compute_loo(idata)
    if loo is None:
        return float("-inf")
    return float(loo.elpd_loo)


class PredictiveVariableSelector(SelectorMixin, BaseEstimator):
    """Forward LOO variable selection around a Bayesian reference model.

    Parameters
    ----------
    reference_estimator : estimator or None, default=None
        The reference model refit on predictor subsets. Defaults to
        :class:`~bayescraft.BayesianLinearRegression`. Any bayescraft GLM-family estimator
        works; its inference settings (draws, family, priors) are reused for every submodel.
    rule : {"se", "best"}, default="se"
        Stopping rule; see :func:`apply_selection_rule`.
    max_features : int or None, default=None
        Stop the forward search after this many predictors (caps cost). ``None`` searches
        the full path.

    Attributes
    ----------
    reference_elpd_ : float
        LOO elpd of the full reference model.
    solution_path_ : list of int
        Predictor indices in the order they entered the model.
    path_sizes_ : list of int
        Model sizes evaluated along the path.
    path_elpd_ : np.ndarray
        LOO elpd at each evaluated size.
    selected_ : list of int
        Indices of the chosen predictors.
    n_selected_ : int
    selected_mask_ : np.ndarray of bool of shape (n_features,)
    n_features_in_ : int
    feature_names_in_ : np.ndarray, optional

    Notes
    -----
    Forward search can be optimistic in finite samples (selection-induced bias along the
    path); treat the path as a ranking and prefer the smallest adequate model.
    """

    def __init__(
        self, reference_estimator=None, *, rule: str = "se", max_features: int | None = None
    ):
        self.reference_estimator = reference_estimator
        self.rule = rule
        self.max_features = max_features

    def _get_support_mask(self):
        check_is_fitted(self)
        return self.selected_mask_

    def fit(self, X, y):
        """Run the forward LOO search and select predictors.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self : object
        """
        if self.rule not in _RULES:
            raise ValueError(f"Unknown rule {self.rule!r}. Use one of {_RULES}.")
        from sklearn.base import clone

        feature_names = getattr(X, "columns", None)
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features
        if feature_names is not None:
            self.feature_names_in_ = np.asarray(feature_names, dtype=object)

        reference = (
            self.reference_estimator
            if self.reference_estimator is not None
            else BayesianLinearRegression()
        )
        max_features = (
            n_features if self.max_features is None else min(self.max_features, n_features)
        )

        # full reference model
        full_model = clone(reference).fit(X_arr, y_arr)
        self.reference_elpd_ = _loo_elpd(full_model.idata_)

        # greedy forward search
        included: list[int] = []
        remaining = list(range(n_features))
        path_idata: dict[int, object] = {}
        path_features: dict[int, list[int]] = {}
        while remaining and len(included) < max_features:
            best_j, best_elpd, best_idata = None, float("-inf"), None
            for j in remaining:
                candidate = included + [j]
                submodel = clone(reference).fit(X_arr[:, candidate], y_arr)
                elpd = _loo_elpd(submodel.idata_)
                if elpd > best_elpd:
                    best_j, best_elpd, best_idata = j, elpd, submodel.idata_
            included.append(best_j)
            remaining.remove(best_j)
            path_idata[len(included)] = best_idata
            path_features[len(included)] = list(included)

        if n_features not in path_idata:  # ensure the full model anchors the SE rule
            path_idata[n_features] = full_model.idata_
            path_features[n_features] = list(range(n_features))

        sizes = sorted(path_idata)
        self.path_sizes_ = list(sizes)
        self.path_elpd_ = np.array([_loo_elpd(path_idata[k]) for k in sizes])

        if len(sizes) < 2:
            chosen_size = sizes[0]
        else:
            models = {f"size_{k}": path_idata[k] for k in sizes}
            table = compare(models)
            elpd = np.array([float(table.loc[f"size_{k}", "elpd_loo"]) for k in sizes])
            elpd_diff = np.array([float(table.loc[f"size_{k}", "elpd_diff"]) for k in sizes])
            dse = np.array([float(table.loc[f"size_{k}", "dse"]) for k in sizes])
            chosen_size = apply_selection_rule(np.array(sizes), elpd, elpd_diff, dse, self.rule)

        self.solution_path_ = included
        self.selected_ = path_features.get(chosen_size, list(range(n_features)))
        self.n_selected_ = len(self.selected_)
        mask = np.zeros(n_features, dtype=bool)
        mask[self.selected_] = True
        self.selected_mask_ = mask
        return self

    @property
    def selected_names_(self):
        """Selected predictors as names when available, else indices."""
        check_is_fitted(self)
        names = getattr(self, "feature_names_in_", None)
        if names is None:
            return list(self.selected_)
        return [names[i] for i in self.selected_]
