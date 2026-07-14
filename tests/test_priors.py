"""Tests for the priors family.

Pure unit tests (no PreliZ/PyMC) cover the pooled-scale helper, parameter extraction, the
ElicitedPrior container, and the holdout guard. Elicitation and holdout fitting are guarded
by ``importorskip``.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from bayescraft import (
    BayesianGPRegression,
    BayesianLinearRegression,
    ElicitedPrior,
    prior_from_holdout,
)
from bayescraft.priors._elicit import _extract_params
from bayescraft.priors._holdout import pooled_scale


# --- pooled scale ------------------------------------------------------------------
def test_pooled_scale_matches_numpy_std():
    draws = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert pooled_scale(draws, inflation=2.0) == pytest.approx(2.0 * np.std(draws))


def test_pooled_scale_inflation_scales_linearly():
    draws = np.random.default_rng(0).normal(size=(10, 5))
    assert pooled_scale(draws, 3.0) == pytest.approx(1.5 * pooled_scale(draws, 2.0))


# --- parameter extraction ----------------------------------------------------------
def test_extract_params_from_params_dict():
    fake = types.SimpleNamespace(params_dict={"mu": 0.0, "sigma": 1.0})
    assert _extract_params(fake) == {"mu": 0.0, "sigma": 1.0}


def test_extract_params_from_names_and_values():
    fake = types.SimpleNamespace(param_names=["a", "b"], params=(1.0, 2.0))
    assert _extract_params(fake) == {"a": 1.0, "b": 2.0}


def test_extract_params_fallback_empty():
    fake = types.SimpleNamespace()
    assert _extract_params(fake) == {}


# --- ElicitedPrior container -------------------------------------------------------
def test_elicited_prior_fields():
    prior = ElicitedPrior(
        distribution="Normal",
        params={"mu": 0.0, "sigma": 1.5},
        mean=0.0,
        std=1.5,
        quantiles={0.5: 0.0},
    )
    assert prior.distribution == "Normal"
    assert prior.std == 1.5
    assert prior.quantiles[0.5] == 0.0


# --- holdout guard (no PyMC needed) ------------------------------------------------
def test_prior_from_holdout_rejects_non_glm_reference():
    # a GP estimator has no coef_prior_scale/intercept_prior_scale
    with pytest.raises(ValueError, match="flat GLM family"):
        prior_from_holdout(BayesianGPRegression(), np.zeros((5, 2)), np.zeros(5))


# --- elicitation (requires PreliZ) -------------------------------------------------
def test_elicit_maxent_normal():
    pytest.importorskip("preliz")
    from bayescraft import elicit_maxent

    prior = elicit_maxent("Normal", lower=-2.0, upper=2.0, mass=0.9)
    assert prior.distribution == "Normal"
    assert prior.std > 0
    assert abs(prior.mean) < 0.5
    assert 0.5 in prior.quantiles


def test_elicit_quartiles_normal():
    pytest.importorskip("preliz")
    from bayescraft import elicit_quartiles

    prior = elicit_quartiles("Normal", -1.0, 0.0, 1.0)
    assert prior.std > 0
    samples = prior.sample(500)
    assert samples.shape == (500,)


# --- prior from holdout (requires PyMC) --------------------------------------------
def test_prior_from_holdout_end_to_end():
    pytest.importorskip("pymc")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = 1.0 + X @ np.array([2.0, -1.0]) + rng.normal(scale=0.5, size=60)

    reference = BayesianLinearRegression(
        draws=100, tune=100, chains=2, random_seed=0, progressbar=False
    )
    result = prior_from_holdout(reference, X, y, inflation=2.0)

    assert result["coef_prior_scale"] > 0
    assert result["intercept_prior_scale"] > 0
    assert isinstance(result["estimator"], BayesianLinearRegression)
    assert result["estimator"].coef_prior_scale == result["coef_prior_scale"]
