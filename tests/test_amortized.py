"""Tests for the amortized (simulation-based) inference family.

Unit tests (no torch/sbi) cover the sklearn surface, method validation before any heavy
import, and the not-fitted guard. The end-to-end NPE train/sample cycle is guarded by
``importorskip("sbi")``.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from bayescraft import AmortizedPosterior
from bayescraft.exceptions import NotFittedError


def _identity_simulator(theta):
    return theta


# --- sklearn surface ---------------------------------------------------------------
def test_get_params_and_clone_scalar_fields():
    est = AmortizedPosterior(
        prior=(np.zeros(2), np.ones(2)),
        simulator=_identity_simulator,
        method="NPE",
        num_simulations=500,
        density_estimator="nsf",
    )
    params = est.get_params()
    assert params["method"] == "NPE"
    assert params["num_simulations"] == 500
    assert params["density_estimator"] == "nsf"
    assert "simulator" in params and "prior" in params
    cloned = clone(est)
    assert cloned.get_params()["method"] == "NPE"
    assert cloned.get_params()["num_simulations"] == 500


# --- method validation before torch/sbi import -------------------------------------
def test_fit_rejects_unknown_method():
    est = AmortizedPosterior(
        prior=(np.zeros(2), np.ones(2)), simulator=_identity_simulator, method="banana"
    )
    with pytest.raises(ValueError, match="Unknown method"):
        est.fit()


# --- not fitted --------------------------------------------------------------------
def test_sample_before_fit_raises():
    est = AmortizedPosterior(prior=(np.zeros(2), np.ones(2)), simulator=_identity_simulator)
    with pytest.raises(NotFittedError):
        est.sample(np.zeros(2))


def test_map_before_fit_raises():
    est = AmortizedPosterior(prior=(np.zeros(2), np.ones(2)), simulator=_identity_simulator)
    with pytest.raises(NotFittedError):
        est.map(np.zeros(2))


# --- end-to-end (requires sbi + torch) ---------------------------------------------
def test_npe_end_to_end():
    pytest.importorskip("sbi")
    import torch

    def simulator(theta):
        # linear-Gaussian: x = theta + small noise
        return theta + 0.1 * torch.randn_like(theta)

    est = AmortizedPosterior(
        prior=(np.zeros(2), np.ones(2)),
        simulator=simulator,
        method="NPE",
        num_simulations=300,
        training_batch_size=100,
        random_seed=0,
        show_progress=False,
    )
    est.fit()

    assert est.n_parameters_ == 2
    assert est.n_simulations_ == 300

    x_obs = np.array([0.5, 0.5])
    samples = est.sample(x_obs, num_samples=100)
    assert samples.shape == (100, 2)
    # posterior mass should concentrate near the observation for this simulator
    assert np.all(np.abs(samples.mean(axis=0) - x_obs) < 0.4)
