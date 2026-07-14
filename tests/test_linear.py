"""Tests for the GLM family.

The bulk run without PyMC (family policy, target-domain validation, the HDI helper, and
the sklearn surface). Two end-to-end tests that actually sample are guarded by
``importorskip("pymc")`` so they run in full CI but skip in a minimal environment.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from bayescraft import (
    BayesianGLM,
    BayesianLinearRegression,
    BayesianLogisticRegression,
    BayesianNegativeBinomialRegression,
    BayesianPoissonRegression,
    BayesianRobustRegression,
)
from bayescraft.exceptions import NotFittedError
from bayescraft.linear._families import (
    DEFAULT_LINKS,
    SUPPORTED_FAMILIES,
    validate_family,
    validate_targets,
)
from bayescraft.linear.glm import hdi_1d

_TINY_X = np.zeros((5, 2))
_TINY_Y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])


# --- family registry ---------------------------------------------------------------
def test_supported_families_and_links():
    assert set(SUPPORTED_FAMILIES) == {
        "gaussian",
        "student_t",
        "poisson",
        "negativebinomial",
        "bernoulli",
    }
    assert DEFAULT_LINKS["gaussian"] == "identity"
    assert DEFAULT_LINKS["poisson"] == "log"
    assert DEFAULT_LINKS["bernoulli"] == "logit"


def test_validate_family_rejects_unknown():
    with pytest.raises(ValueError):
        validate_family("banana")


def test_validate_targets_counts():
    validate_targets("poisson", np.array([0, 1, 2, 3]))  # ok
    with pytest.raises(ValueError):
        validate_targets("poisson", np.array([-1, 2, 3]))  # negative
    with pytest.raises(ValueError):
        validate_targets("poisson", np.array([0.5, 1.5]))  # non-integer


def test_validate_targets_continuous():
    validate_targets("gaussian", np.array([1.0, -2.0, 3.5]))  # ok
    with pytest.raises(ValueError):
        validate_targets("gaussian", np.array([1.0, np.inf]))


# --- HDI helper --------------------------------------------------------------------
def test_hdi_1d_basic_properties():
    rng = np.random.default_rng(0)
    draws = rng.normal(size=5000)
    lo, hi = hdi_1d(draws, hdi_prob=0.94)
    assert lo < hi
    assert lo >= draws.min() and hi <= draws.max()
    # roughly symmetric around 0 for a standard normal
    assert abs(lo + hi) < 0.3


def test_hdi_1d_constant_array():
    lo, hi = hdi_1d(np.full(100, 3.0))
    assert lo == 3.0 and hi == 3.0


# --- sklearn surface ---------------------------------------------------------------
def test_glm_get_params_includes_family():
    params = BayesianGLM().get_params()
    assert params["family"] == "gaussian"
    assert "coef_prior_scale" in params


def test_linear_regression_hides_family_param():
    params = BayesianLinearRegression().get_params()
    assert "family" not in params  # family is fixed by this subclass
    assert "sigma_prior_scale" in params


def test_poisson_hides_sigma_param():
    params = BayesianPoissonRegression().get_params()
    assert "sigma_prior_scale" not in params  # irrelevant to the Poisson family
    assert "coef_prior_scale" in params


@pytest.mark.parametrize(
    "estimator",
    [
        BayesianLinearRegression(coef_prior_scale=2.0),
        BayesianRobustRegression(),
        BayesianPoissonRegression(),
        BayesianNegativeBinomialRegression(),
        BayesianLogisticRegression(intercept_prior_scale=3.0),
        BayesianGLM(family="poisson"),
    ],
)
def test_clone_roundtrip(estimator):
    cloned = clone(estimator)
    assert cloned.get_params() == estimator.get_params()


# --- family policy enforcement (runs before any sampling) --------------------------
def test_glm_rejects_bernoulli_family():
    with pytest.raises(ValueError, match="does not support"):
        BayesianGLM(family="bernoulli").fit(_TINY_X, _TINY_Y)


def test_glm_rejects_unknown_family():
    with pytest.raises(ValueError, match="Unknown family"):
        BayesianGLM(family="banana").fit(_TINY_X, _TINY_Y)


# --- not-fitted behavior -----------------------------------------------------------
def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        BayesianLinearRegression().predict(_TINY_X)


def test_logistic_predict_proba_before_fit_raises():
    with pytest.raises(NotFittedError):
        BayesianLogisticRegression().predict_proba(_TINY_X)


# --- end-to-end (requires PyMC; skipped in minimal environments) -------------------
def test_linear_regression_end_to_end():
    pytest.importorskip("pymc")
    rng = np.random.default_rng(0)
    n = 120
    X = rng.normal(size=(n, 2))
    true_beta = np.array([1.5, -2.0])
    y = 0.5 + X @ true_beta + rng.normal(scale=0.5, size=n)

    est = BayesianLinearRegression(
        draws=300, tune=300, chains=2, random_seed=0, progressbar=False
    )
    est.fit(X, y)

    assert est.coef_.shape == (2,)
    assert est.coef_hdi_.shape == (2, 2)
    assert hasattr(est, "converged_")
    assert hasattr(est, "sigma_")
    # coefficients recovered within a loose tolerance
    assert np.allclose(est.coef_, true_beta, atol=0.4)

    pred = est.predict(X[:5])
    assert pred.shape == (5,)
    dist = est.predict_dist(X[:5])
    assert dist.shape[-1] == 5


def test_logistic_regression_end_to_end():
    pytest.importorskip("pymc")
    rng = np.random.default_rng(1)
    n = 160
    X = rng.normal(size=(n, 2))
    logits = 0.3 + X @ np.array([2.0, -1.0])
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logits))).astype(int)

    clf = BayesianLogisticRegression(
        draws=300, tune=300, chains=2, random_seed=1, progressbar=False
    )
    clf.fit(X, y)

    assert set(clf.classes_) == {0, 1}
    proba = clf.predict_proba(X[:10])
    assert proba.shape == (10, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    preds = clf.predict(X[:10])
    assert set(np.unique(preds)).issubset({0, 1})
