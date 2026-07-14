"""Tests for the Gaussian-process family.

Unit tests (no PyMC) cover the sklearn surface, kernel/family validation, and the ``m``
broadcasting helper. Two end-to-end tests that sample are guarded by
``importorskip("pymc")``.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from bayescraft import BayesianGPRegression, BayesianHSGPRegression
from bayescraft.exceptions import NotFittedError
from bayescraft.gp._kernels import SUPPORTED_KERNELS, validate_kernel
from bayescraft.gp.gp import normalize_m

_X = np.zeros((6, 2))
_Y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])


# --- kernel registry ---------------------------------------------------------------
def test_supported_kernels():
    assert set(SUPPORTED_KERNELS) == {"rbf", "matern32", "matern52"}


def test_validate_kernel_rejects_unknown():
    with pytest.raises(ValueError):
        validate_kernel("periodic")  # not supported (yet)


# --- m broadcasting ----------------------------------------------------------------
def test_normalize_m_scalar():
    assert normalize_m(10, 3) == [10, 10, 10]


def test_normalize_m_sequence():
    assert normalize_m([8, 12], 2) == [8, 12]


def test_normalize_m_length_mismatch():
    with pytest.raises(ValueError):
        normalize_m([8, 12], 3)


# --- sklearn surface ---------------------------------------------------------------
def test_gp_get_params_and_clone():
    est = BayesianGPRegression(kernel="matern52", lengthscale_prior_alpha=4.0)
    params = est.get_params()
    assert params["kernel"] == "matern52"
    assert "amplitude_prior_scale" in params
    assert clone(est).get_params() == est.get_params()


def test_hsgp_get_params_and_clone():
    est = BayesianHSGPRegression(m=15, c=2.0, family="student_t")
    params = est.get_params()
    assert params["m"] == 15
    assert params["c"] == 2.0
    assert params["family"] == "student_t"
    assert clone(est).get_params() == est.get_params()


# --- policy enforcement (runs before sampling) -------------------------------------
def test_gp_rejects_unknown_kernel():
    with pytest.raises(ValueError, match="Unknown kernel"):
        BayesianGPRegression(kernel="banana").fit(_X, _Y)


def test_hsgp_rejects_unsupported_family():
    with pytest.raises(ValueError, match="supports families"):
        BayesianHSGPRegression(family="poisson").fit(_X, _Y)


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        BayesianGPRegression().predict(_X)
    with pytest.raises(NotFittedError):
        BayesianHSGPRegression().predict(_X)


# --- end-to-end (requires PyMC; skipped in minimal environments) -------------------
def _make_smooth_data(seed=0, n=60):
    rng = np.random.default_rng(seed)
    x = np.linspace(-3, 3, n)
    y = np.sin(1.3 * x) + 0.1 * rng.normal(size=n)
    return x[:, None], y


def test_exact_gp_end_to_end():
    pytest.importorskip("pymc")
    X, y = _make_smooth_data()
    est = BayesianGPRegression(
        draws=200, tune=200, chains=2, random_seed=0, progressbar=False
    )
    est.fit(X, y)

    assert est.lengthscale_.shape == (1,)
    assert hasattr(est, "amplitude_")
    assert hasattr(est, "converged_")
    assert est.gp_["type"] == "exact"

    Xtest = np.linspace(-3, 3, 15)[:, None]
    pred = est.predict(Xtest)
    assert pred.shape == (15,)
    dist = est.predict_dist(Xtest)
    assert dist.shape[-1] == 15


def test_hsgp_end_to_end():
    pytest.importorskip("pymc")
    X, y = _make_smooth_data(seed=1, n=120)
    est = BayesianHSGPRegression(
        m=25, draws=200, tune=200, chains=2, random_seed=1, progressbar=False
    )
    est.fit(X, y)

    assert est.m_ == [25]
    assert len(est.L_) == 1
    assert est.gp_["type"] == "hsgp"

    Xtest = np.linspace(-3, 3, 20)[:, None]
    pred = est.predict(Xtest)
    assert pred.shape == (20,)
    dist = est.predict_dist(Xtest)
    assert dist.shape[-1] == 20
