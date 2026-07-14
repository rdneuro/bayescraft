"""Tests for the elevated diagnostics toolkit.

Pure unit tests (no PyMC) cover the SBC rank/uniformity helpers, the Pareto-k report, the
predictive-check statistic resolver, and the SBC-unsupported guard. End-to-end tests for
``calibrate``/``compare``/``loo_report``/``ppc_pvalue`` are guarded by ``importorskip``.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from bayescraft import BayesianHierarchicalRegression, BayesianLinearRegression
from bayescraft.diagnostics import (
    SBCResult,
    compute_ranks,
    pareto_k_summary,
    rank_uniformity_pvalue,
)
from bayescraft.diagnostics.predictive import _resolve_statistic
from bayescraft.diagnostics.sbc import _placeholder_y


# --- SBC helpers -------------------------------------------------------------------
def test_compute_ranks_scalar():
    draws = np.array([[1.0], [2.0], [3.0], [4.0]])  # (4 draws, 1 param)
    ranks = compute_ranks(np.array([2.5]), draws)
    assert ranks.tolist() == [2]


def test_compute_ranks_multicomponent():
    draws = np.array([[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]])  # (3, 2)
    ranks = compute_ranks(np.array([1.5, 5.0]), draws)
    assert ranks.tolist() == [2, 0]


def test_rank_uniformity_uniform_high_p():
    rng = np.random.default_rng(0)
    ranks = rng.integers(0, 101, size=2000)  # uniform on 0..100
    p = rank_uniformity_pvalue(ranks, n_draws=100)
    assert 0.0 <= p <= 1.0
    assert p > 0.01  # should not reject uniformity


def test_rank_uniformity_degenerate_low_p():
    ranks = np.zeros(2000, dtype=int)  # all identical -> extremely non-uniform
    p = rank_uniformity_pvalue(ranks, n_draws=100)
    assert p < 0.05


def test_rank_uniformity_too_few_samples_is_nan():
    assert np.isnan(rank_uniformity_pvalue(np.array([1, 2, 3]), n_draws=100))


# --- Pareto-k report ---------------------------------------------------------------
def test_pareto_k_summary_counts():
    fake_loo = types.SimpleNamespace(pareto_k=np.array([0.1, 0.3, 0.6, 0.8, 1.2]))
    report = pareto_k_summary(fake_loo)
    assert report["n_good"] == 2
    assert report["n_ok"] == 1
    assert report["n_bad"] == 2
    assert report["bad_indices"].tolist() == [3, 4]
    assert report["max_k"] == pytest.approx(1.2)


# --- predictive statistic resolver -------------------------------------------------
def test_resolve_statistic_named_and_callable():
    assert _resolve_statistic("mean") is np.mean
    fn = _resolve_statistic(np.std)
    assert fn is np.std
    with pytest.raises(ValueError):
        _resolve_statistic("not-a-stat")


# --- placeholder y -----------------------------------------------------------------
def test_placeholder_y_classifier_has_two_classes():
    fake = types.SimpleNamespace(_is_classifier=True)
    y = _placeholder_y(fake, 4)
    assert set(y.tolist()) == {0, 1}


def test_placeholder_y_regressor_is_zeros():
    fake = types.SimpleNamespace()
    y = _placeholder_y(fake, 4)
    assert np.all(y == 0.0)


# --- SBCResult summary -------------------------------------------------------------
def test_sbc_result_summary_string():
    result = SBCResult(
        ranks={"beta": np.zeros((5, 2))},
        n_posterior_draws=200,
        n_simulations=5,
        n_valid=5,
        uniformity={"beta": 0.5},
    )
    text = result.summary()
    assert "SBC" in text
    assert "beta" in text


# --- SBC-unsupported guard (no PyMC needed) ----------------------------------------
def test_hierarchical_calibrate_not_supported():
    with pytest.raises(NotImplementedError):
        BayesianHierarchicalRegression().calibrate(np.zeros((5, 2)), n_simulations=3)


# --- end-to-end (requires PyMC) ----------------------------------------------------
def _make_linear_data(seed=0, n=60):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = 0.5 + X @ np.array([1.5, -1.0]) + rng.normal(scale=0.5, size=n)
    return X, y


def test_calibrate_end_to_end():
    pytest.importorskip("pymc")
    X, _ = _make_linear_data()
    template = BayesianLinearRegression(
        draws=100, tune=100, chains=2, random_seed=0, progressbar=False
    )
    result = template.calibrate(X, n_simulations=6, random_seed=0)
    assert isinstance(result, SBCResult)
    assert result.n_valid <= 6
    assert "beta" in result.ranks or "intercept" in result.ranks
    for pvalue in result.uniformity.values():
        assert np.isnan(pvalue) or 0.0 <= pvalue <= 1.0


def test_compare_and_loo_report_end_to_end():
    pytest.importorskip("pymc")
    from bayescraft import compare

    X, y = _make_linear_data()
    m1 = BayesianLinearRegression(draws=200, tune=200, chains=2, random_seed=0, progressbar=False)
    m2 = BayesianLinearRegression(
        coef_prior_scale=5.0, draws=200, tune=200, chains=2, random_seed=0, progressbar=False
    )
    m1.fit(X, y)
    m2.fit(X, y)

    table = compare({"m1": m1, "m2": m2}, ic="loo", method="stacking")
    assert "weight" in table.columns

    report = m1.loo_report()
    assert set(report) >= {"n_good", "n_ok", "n_bad", "max_k", "bad_indices"}

    ppc = m1.ppc_pvalue(y, statistic="mean")
    assert 0.0 <= ppc["p_value"] <= 1.0
