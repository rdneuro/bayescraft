"""Tests for predictive variable selection.

Pure unit tests (no PyMC) cover the stopping-rule logic and the sklearn selector surface.
The end-to-end forward search is guarded by ``importorskip("pymc")``.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from bayescraft import BayesianLinearRegression, PredictiveVariableSelector
from bayescraft.exceptions import NotFittedError
from bayescraft.selection import apply_selection_rule


# --- stopping rule -----------------------------------------------------------------
def test_rule_best_picks_max_elpd():
    sizes = np.array([1, 2, 3])
    elpd = np.array([-10.0, -5.0, -6.0])
    chosen = apply_selection_rule(sizes, elpd, np.zeros(3), np.zeros(3), rule="best")
    assert chosen == 2


def test_rule_se_smallest_within_one_se():
    sizes = np.array([1, 2, 3])
    elpd = np.array([-8.0, -5.0, -5.2])
    elpd_diff = np.array([0.5, 0.0, 0.2])
    dse = np.array([0.3, 0.0, 0.4])
    chosen = apply_selection_rule(sizes, elpd, elpd_diff, dse, rule="se")
    assert chosen == 2  # size 1 is outside 1 SE; size 2 is the smallest within


def test_rule_se_allows_size_one():
    sizes = np.array([1, 2, 3])
    elpd = np.array([-5.1, -5.0, -5.3])
    elpd_diff = np.array([0.1, 0.0, 0.3])
    dse = np.array([0.3, 0.0, 0.1])
    chosen = apply_selection_rule(sizes, elpd, elpd_diff, dse, rule="se")
    assert chosen == 1


def test_rule_unknown_raises():
    with pytest.raises(ValueError):
        apply_selection_rule(
            np.array([1]), np.array([0.0]), np.array([0.0]), np.array([0.0]), "bad"
        )


# --- sklearn surface ---------------------------------------------------------------
def test_get_params_and_clone():
    est = PredictiveVariableSelector(rule="best", max_features=3)
    params = est.get_params()
    assert params["rule"] == "best"
    assert params["max_features"] == 3
    assert "reference_estimator" in params
    assert clone(est).get_params() == est.get_params()


def test_reference_estimator_param_roundtrips():
    ref = BayesianLinearRegression(coef_prior_scale=2.0)
    est = PredictiveVariableSelector(reference_estimator=ref)
    cloned = clone(est)
    assert isinstance(cloned.reference_estimator, BayesianLinearRegression)


def test_fit_rejects_unknown_rule_before_sampling():
    with pytest.raises(ValueError, match="Unknown rule"):
        PredictiveVariableSelector(rule="banana").fit(np.zeros((5, 2)), np.zeros(5))


# --- not fitted --------------------------------------------------------------------
def test_transform_before_fit_raises():
    with pytest.raises(NotFittedError):
        PredictiveVariableSelector().transform(np.zeros((3, 2)))


def test_get_support_before_fit_raises():
    with pytest.raises(NotFittedError):
        PredictiveVariableSelector().get_support()


# --- end-to-end (requires PyMC) ----------------------------------------------------
def test_forward_selection_end_to_end():
    pytest.importorskip("pymc")
    rng = np.random.default_rng(0)
    n = 80
    X = rng.normal(size=(n, 4))
    # only features 0 and 1 are relevant
    y = 1.0 + 2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(scale=0.5, size=n)

    reference = BayesianLinearRegression(
        draws=100, tune=100, chains=2, random_seed=0, progressbar=False
    )
    selector = PredictiveVariableSelector(reference_estimator=reference, rule="se")
    selector.fit(X, y)

    assert selector.selected_mask_.shape == (4,)
    assert 1 <= selector.n_selected_ <= 4
    assert len(selector.solution_path_) >= selector.n_selected_
    assert np.isfinite(selector.reference_elpd_)

    X_reduced = selector.transform(X)
    assert X_reduced.shape == (n, selector.n_selected_)
