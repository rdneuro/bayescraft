"""Tests for the hierarchical (multilevel) family.

Unit tests (no PyMC) cover the sklearn surface, family policy, the ``groups`` contract,
and group-label encoding. Two end-to-end tests that sample are guarded by
``importorskip("pymc")``.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from bayescraft import BayesianHierarchicalRegression
from bayescraft.exceptions import NotFittedError
from bayescraft.hierarchical.regression import encode_group_labels

_X = np.zeros((6, 2))
_Y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
_G = np.array([0, 0, 1, 1, 2, 2])


# --- sklearn surface ---------------------------------------------------------------
def test_get_params_and_clone():
    est = BayesianHierarchicalRegression(varying_slopes=True, correlated=False, lkj_eta=3.0)
    params = est.get_params()
    for key in ("family", "varying_slopes", "correlated", "group_scale_prior", "lkj_eta"):
        assert key in params
    cloned = clone(est)
    assert cloned.get_params() == est.get_params()


# --- group-label encoding ----------------------------------------------------------
def test_encode_group_labels_known():
    known = np.array(["a", "b", "c"])
    codes = encode_group_labels(np.array(["c", "a", "b", "a"]), known)
    assert codes.tolist() == [2, 0, 1, 0]
    assert codes.dtype == np.int64


def test_encode_group_labels_unseen_raises():
    known = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="Unseen group labels"):
        encode_group_labels(np.array([0, 1, 9]), known)


# --- fit contract (runs before sampling) -------------------------------------------
def test_fit_requires_groups():
    with pytest.raises(ValueError, match="groups is required"):
        BayesianHierarchicalRegression().fit(_X, _Y)


def test_fit_rejects_unsupported_family():
    with pytest.raises(ValueError, match="supports families"):
        BayesianHierarchicalRegression(family="poisson").fit(_X, _Y, groups=_G)


def test_fit_group_length_mismatch():
    with pytest.raises(ValueError, match="length"):
        BayesianHierarchicalRegression().fit(_X, _Y, groups=np.array([0, 1, 2]))


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        BayesianHierarchicalRegression().predict(_X, groups=_G)


# --- end-to-end (requires PyMC; skipped in minimal environments) -------------------
def _make_grouped_data(seed=0, n_groups=5, n_per=30, n_features=2):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), n_per)
    X = rng.normal(size=(n_groups * n_per, n_features))
    group_intercepts = rng.normal(0.0, 1.0, n_groups)
    beta = np.array([1.0, -0.5])[:n_features]
    mu = 2.0 + group_intercepts[groups] + X @ beta
    y = mu + rng.normal(0.0, 0.5, size=mu.shape[0])
    return X, y, groups, beta


def test_varying_intercept_end_to_end():
    pytest.importorskip("pymc")
    X, y, groups, beta = _make_grouped_data()
    est = BayesianHierarchicalRegression(
        draws=300, tune=300, chains=2, target_accept=0.95, random_seed=0, progressbar=False
    )
    est.fit(X, y, groups=groups)

    assert est.group_effects_.shape == (5,)
    assert est.coef_.shape == (2,)
    assert est.group_effects_hdi_.shape == (5, 2)
    assert hasattr(est, "converged_")
    assert np.allclose(est.coef_, beta, atol=0.4)

    pred = est.predict(X[:10], groups=groups[:10])
    assert pred.shape == (10,)
    pop = est.predict(X[:10])  # population-level
    assert pop.shape == (10,)
    dist = est.predict_dist(X[:10], groups=groups[:10])
    assert dist.shape[-1] == 10

    with pytest.raises(ValueError, match="Unseen group labels"):
        est.predict(X[:5], groups=np.array([999] * 5))


def test_varying_slopes_correlated_end_to_end():
    pytest.importorskip("pymc")
    X, y, groups, _ = _make_grouped_data(seed=1)
    est = BayesianHierarchicalRegression(
        varying_slopes=True,
        correlated=True,
        draws=200,
        tune=200,
        chains=2,
        target_accept=0.95,
        random_seed=1,
        progressbar=False,
    )
    est.fit(X, y, groups=groups)
    assert est.group_slopes_.shape == (5, 2)
    assert est.group_effects_.shape == (5,)
