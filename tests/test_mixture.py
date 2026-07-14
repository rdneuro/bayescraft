"""Tests for the mixture family.

Pure unit tests (no PyMC) cover the responsibility computation and the stick-breaking
weights (validated by passing numpy as the tensor backend), plus the sklearn surface.
End-to-end clustering is guarded by ``importorskip("pymc")``.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from bayescraft import BayesianDirichletProcessMixture, BayesianGaussianMixture
from bayescraft.exceptions import NotFittedError
from bayescraft.mixture._mixture import (
    _log_likelihood_per_point,
    _stick_breaking,
    compute_responsibilities,
)


# --- responsibilities --------------------------------------------------------------
def test_compute_responsibilities_separated_clusters():
    S, K, d = 4, 2, 1
    weights = np.full((S, K), 0.5)
    means = np.zeros((S, K, d))
    means[:, 0, 0] = -5.0
    means[:, 1, 0] = 5.0
    sigmas = np.ones((S, K, d))
    X = np.array([[-5.0], [5.0]])

    resp = compute_responsibilities(X, weights, means, sigmas)
    assert resp.shape == (2, 2)
    assert np.allclose(resp.sum(axis=1), 1.0)
    assert resp[0].argmax() == 0
    assert resp[1].argmax() == 1


def test_log_likelihood_per_point_shape():
    S, K, d = 3, 2, 2
    weights = np.full((S, K), 0.5)
    means = np.zeros((S, K, d))
    sigmas = np.ones((S, K, d))
    X = np.zeros((5, d))
    ll = _log_likelihood_per_point(X, weights, means, sigmas)
    assert ll.shape == (5,)
    assert np.all(np.isfinite(ll))


# --- stick-breaking (numpy as the tensor backend) ----------------------------------
def test_stick_breaking_sums_to_one():
    beta = np.array([0.5, 0.5, 1.0])  # last stick truncated to 1
    w = _stick_breaking(np, beta)
    assert np.allclose(w, [0.5, 0.25, 0.25])
    assert np.isclose(w.sum(), 1.0)


# --- sklearn surface ---------------------------------------------------------------
def test_finite_mixture_params_and_clone():
    est = BayesianGaussianMixture(n_components=4, weight_concentration=0.5)
    params = est.get_params()
    assert params["n_components"] == 4
    assert params["weight_concentration"] == 0.5
    for key in ("mean_prior_scale", "scale_prior", "standardize"):
        assert key in params
    assert clone(est).get_params() == est.get_params()


def test_dp_mixture_params_and_clone():
    est = BayesianDirichletProcessMixture(max_components=8, concentration=2.0)
    params = est.get_params()
    assert params["max_components"] == 8
    assert params["concentration"] == 2.0
    assert clone(est).get_params() == est.get_params()


def test_num_components_hooks():
    assert BayesianGaussianMixture(n_components=5)._num_components() == 5
    assert BayesianDirichletProcessMixture(max_components=9)._num_components() == 9


# --- not fitted --------------------------------------------------------------------
def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        BayesianGaussianMixture().predict(np.zeros((3, 2)))
    with pytest.raises(NotFittedError):
        BayesianDirichletProcessMixture().predict_proba(np.zeros((3, 2)))


# --- end-to-end (requires PyMC) ----------------------------------------------------
def _make_two_clusters(seed=0, n_per=60):
    rng = np.random.default_rng(seed)
    a = rng.normal(loc=[-4.0, -4.0], scale=0.5, size=(n_per, 2))
    b = rng.normal(loc=[4.0, 4.0], scale=0.5, size=(n_per, 2))
    return np.vstack([a, b])


def test_finite_mixture_end_to_end():
    pytest.importorskip("pymc")
    X = _make_two_clusters()
    gm = BayesianGaussianMixture(
        n_components=2, draws=200, tune=200, chains=2, random_seed=0, progressbar=False
    )
    gm.fit(X)

    assert gm.weights_.shape == (2,)
    assert gm.means_.shape == (2, 2)
    assert gm.covariances_.shape == (2, 2)
    assert gm.labels_.shape == (X.shape[0],)
    assert 1 <= gm.n_components_ <= 2

    proba = gm.predict_proba(X[:10])
    assert proba.shape == (10, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert gm.score_samples(X[:5]).shape == (5,)


def test_dp_mixture_end_to_end():
    pytest.importorskip("pymc")
    X = _make_two_clusters(seed=1)
    dp = BayesianDirichletProcessMixture(
        max_components=6, draws=200, tune=200, chains=2, random_seed=1, progressbar=False
    )
    dp.fit(X)

    assert dp.weights_.shape == (6,)
    assert 1 <= dp.n_components_ <= 6
    assert dp.labels_.shape == (X.shape[0],)
