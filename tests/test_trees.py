"""Tests for the BART family.

Unit tests (no PyMC/pymc-bart) cover the sklearn surface, family policy, and the
feature-index resolver. End-to-end tests are guarded by ``importorskip`` for both
``pymc`` and ``pymc_bart``.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from bayescraft import BayesianBARTClassifier, BayesianBARTRegressor
from bayescraft.exceptions import NotFittedError

_X = np.zeros((6, 3))
_Y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])


# --- sklearn surface ---------------------------------------------------------------
def test_regressor_params_and_clone():
    est = BayesianBARTRegressor(m=30, alpha=0.9)
    params = est.get_params()
    for key in ("family", "m", "alpha", "beta", "response", "separate_trees"):
        assert key in params
    assert "backend" not in params  # BART always samples natively
    assert params["m"] == 30
    assert clone(est).get_params() == est.get_params()


def test_classifier_hides_family_and_sigma():
    params = BayesianBARTClassifier(m=40).get_params()
    assert "family" not in params
    assert "sigma_prior_scale" not in params
    assert params["m"] == 40
    assert clone(BayesianBARTClassifier()).get_params() == BayesianBARTClassifier().get_params()


# --- family policy (before any sampling) -------------------------------------------
def test_regressor_rejects_bernoulli():
    with pytest.raises(ValueError, match="does not support"):
        BayesianBARTRegressor(family="bernoulli").fit(_X, _Y)


def test_regressor_rejects_unknown_family():
    with pytest.raises(ValueError, match="does not support"):
        BayesianBARTRegressor(family="banana").fit(_X, _Y)


# --- feature-index resolver --------------------------------------------------------
def test_resolve_feature_index_integer():
    est = BayesianBARTRegressor()
    est.n_features_in_ = 3
    assert est._resolve_feature_index(2) == 2
    with pytest.raises(ValueError):
        est._resolve_feature_index(5)


def test_resolve_feature_index_by_name():
    est = BayesianBARTRegressor()
    est.n_features_in_ = 3
    est.feature_names_in_ = np.array(["a", "b", "c"], dtype=object)
    assert est._resolve_feature_index("b") == 1
    with pytest.raises(ValueError):
        est._resolve_feature_index("z")


def test_resolve_feature_index_name_without_names_raises():
    est = BayesianBARTRegressor()
    est.n_features_in_ = 3
    with pytest.raises(ValueError, match="Feature names unavailable"):
        est._resolve_feature_index("b")


# --- not fitted --------------------------------------------------------------------
def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        BayesianBARTRegressor().predict(_X)
    with pytest.raises(NotFittedError):
        BayesianBARTClassifier().predict_proba(_X)


# --- end-to-end (requires PyMC + pymc-bart; skipped otherwise) ----------------------
def _make_nonlinear_data(seed=0, n=80, n_features=3):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, n_features))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.1 * rng.normal(size=n)  # feature 2 irrelevant
    return X, y


def test_bart_regressor_end_to_end():
    pytest.importorskip("pymc")
    pytest.importorskip("pymc_bart")
    X, y = _make_nonlinear_data()
    est = BayesianBARTRegressor(
        m=25, draws=100, tune=100, chains=2, random_seed=0, progressbar=False
    )
    est.fit(X, y)

    assert est.n_trees_ == 25
    assert hasattr(est, "converged_")
    pred = est.predict(X[:10])
    assert pred.shape == (10,)

    vi = est.variable_importance(samples=20)
    assert isinstance(vi, dict)

    pdp = est.partial_dependence(0, grid_resolution=8)
    assert pdp["grid"].shape == (8,)
    assert pdp["mean"].shape == (8,)
    assert pdp["hdi"].shape == (8, 2)


def test_bart_classifier_end_to_end():
    pytest.importorskip("pymc")
    pytest.importorskip("pymc_bart")
    rng = np.random.default_rng(1)
    n = 100
    X = rng.uniform(-2, 2, size=(n, 2))
    p = 1 / (1 + np.exp(-(X[:, 0] + X[:, 1] ** 2 - 1)))
    y = (rng.uniform(size=n) < p).astype(int)

    clf = BayesianBARTClassifier(
        m=25, draws=100, tune=100, chains=2, random_seed=1, progressbar=False
    )
    clf.fit(X, y)

    assert set(clf.classes_) == {0, 1}
    proba = clf.predict_proba(X[:10])
    assert proba.shape == (10, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
