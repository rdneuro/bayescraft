"""Tests for the stacking ensemble.

Pure unit tests (no PyMC) use fake members to exercise the weighting and mixture-sampling
logic. The end-to-end stacking fit is guarded by ``importorskip("pymc")``.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from bayescraft import BayesianLinearRegression, BayesianRobustRegression, StackingEnsemble
from bayescraft.exceptions import NotFittedError


class _FakeReg:
    """Minimal stand-in with deterministic predict / predict_dist."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(np.asarray(X).shape[0], self.value, dtype=float)

    def predict_dist(self, X):
        n = np.asarray(X).shape[0]
        return np.full((10, n), self.value, dtype=float)


def _fitted_ensemble(weights):
    ens = StackingEnsemble([("a", None), ("b", None)])
    ens.estimators_ = [_FakeReg(1.0), _FakeReg(3.0)]
    ens.names_ = ["a", "b"]
    ens.weights_ = np.asarray(weights, dtype=float)
    return ens


# --- sklearn surface ---------------------------------------------------------------
def test_get_params_and_clone():
    ens = StackingEnsemble(
        [("lr", BayesianLinearRegression()), ("rob", BayesianRobustRegression())],
        method="pseudo-BMA",
    )
    params = ens.get_params()
    assert params["method"] == "pseudo-BMA"
    assert "estimators" in params
    assert clone(ens).get_params()["method"] == "pseudo-BMA"


# --- weighting math ----------------------------------------------------------------
def test_predict_weighted_average():
    ens = _fitted_ensemble([0.75, 0.25])
    pred = ens.predict(np.zeros((4, 2)))
    assert pred.shape == (4,)
    assert np.allclose(pred, 0.75 * 1.0 + 0.25 * 3.0)  # = 1.5


def test_predict_dist_mixture_shape_and_share():
    ens = _fitted_ensemble([0.75, 0.25])
    draws = ens.predict_dist(np.zeros((3, 2)), total_draws=100)
    assert draws.shape == (100, 3)
    # both member values appear in the mixture
    assert set(np.unique(draws)) == {1.0, 3.0}


def test_predict_dist_excludes_zero_weight_member():
    ens = _fitted_ensemble([1.0, 0.0])
    draws = ens.predict_dist(np.zeros((3, 2)), total_draws=100)
    assert set(np.unique(draws)) == {1.0}  # member b (value 3.0) dropped


# --- method validation before sampling ---------------------------------------------
def test_fit_rejects_unknown_method():
    with pytest.raises(ValueError, match="Unknown method"):
        StackingEnsemble(
            [("lr", BayesianLinearRegression())], method="banana"
        ).fit(np.zeros((5, 2)), np.zeros(5))


# --- not fitted --------------------------------------------------------------------
def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        StackingEnsemble([("lr", BayesianLinearRegression())]).predict(np.zeros((3, 2)))


# --- end-to-end (requires PyMC) ----------------------------------------------------
def test_stacking_end_to_end():
    pytest.importorskip("pymc")
    rng = np.random.default_rng(0)
    n = 80
    X = rng.normal(size=(n, 2))
    y = 1.0 + X @ np.array([2.0, -1.0]) + rng.normal(scale=0.5, size=n)

    ens = StackingEnsemble(
        [
            ("linear", BayesianLinearRegression(draws=150, tune=150, chains=2,
                                                 random_seed=0, progressbar=False)),
            ("robust", BayesianRobustRegression(draws=150, tune=150, chains=2,
                                                random_seed=0, progressbar=False)),
        ],
        method="stacking",
    )
    ens.fit(X, y)

    assert ens.weights_.shape == (2,)
    assert np.isclose(ens.weights_.sum(), 1.0, atol=1e-6)
    assert ens.predict(X[:5]).shape == (5,)
    dist = ens.predict_dist(X[:5], total_draws=500)
    assert dist.shape[1] == 5
