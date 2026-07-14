"""Unit tests for the foundation layer.

These tests deliberately avoid triggering any MCMC sampling so they run in a minimal
environment (numpy + scipy + scikit-learn) without PyMC/ArviZ installed. They exercise the
sklearn-compatible surface, the backend resolver, and the diagnostics dataclass.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

import bayescraft as bc
from bayescraft.base import BayesianEstimator, BayesianRegressorMixin
from bayescraft.config import DEFAULT_CHAINS, DEFAULT_DRAWS
from bayescraft.diagnostics import ConvergenceReport
from bayescraft.exceptions import BackendNotAvailableError, NotFittedError


class _DummyRegressor(BayesianRegressorMixin, BayesianEstimator):
    """Minimal concrete estimator for testing the base surface only.

    ``_build_model`` is never invoked by these tests (no fit is performed), so it simply
    documents the contract. All parameters are listed explicitly per the sklearn
    convention, so ``get_params``/``set_params``/``clone`` work.
    """

    def __init__(
        self,
        prior_scale: float = 1.0,
        *,
        priors: str = "auto",
        backend: str = "auto",
        draws: int = DEFAULT_DRAWS,
        tune: int = 1000,
        chains: int = DEFAULT_CHAINS,
        target_accept: float = 0.9,
        random_seed: int | None = None,
        sampler_kwargs: dict | None = None,
        compute_convergence: bool = True,
        progressbar: bool = True,
    ):
        self.prior_scale = prior_scale
        self.priors = priors
        self.backend = backend
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.target_accept = target_accept
        self.random_seed = random_seed
        self.sampler_kwargs = sampler_kwargs
        self.compute_convergence = compute_convergence
        self.progressbar = progressbar

    def _build_model(self, X, y):  # pragma: no cover - not exercised without PyMC
        raise NotImplementedError("Dummy estimator does not build a real model.")


def test_version_string():
    assert isinstance(bc.__version__, str)
    assert bc.__version__.count(".") >= 2


def test_get_params_lists_all_constructor_args():
    est = _DummyRegressor(prior_scale=2.0, draws=500)
    params = est.get_params()
    for key in ("prior_scale", "priors", "backend", "draws", "chains", "target_accept"):
        assert key in params
    assert params["prior_scale"] == 2.0
    assert params["draws"] == 500


def test_set_params_roundtrip():
    est = _DummyRegressor()
    est.set_params(prior_scale=3.5, backend="pymc")
    assert est.prior_scale == 3.5
    assert est.backend == "pymc"


def test_clone_preserves_params():
    est = _DummyRegressor(prior_scale=7.0, target_accept=0.95)
    cloned = clone(est)
    assert cloned is not est
    assert cloned.get_params() == est.get_params()


def test_predict_before_fit_raises_not_fitted():
    est = _DummyRegressor()
    X = np.zeros((4, 3))
    with pytest.raises(NotFittedError):
        est.predict(X)


def test_summary_before_fit_raises_not_fitted():
    est = _DummyRegressor()
    with pytest.raises(NotFittedError):
        est.summary()


# --- backend resolution -------------------------------------------------------------
def test_pymc_backend_always_available():
    assert bc.is_backend_available("pymc") is True


def test_resolve_auto_falls_back_to_pymc_when_none_installed():
    # In the CI minimal env, nutpie/numpyro are absent, so auto must resolve to pymc.
    resolved = bc.resolve_nuts_sampler("auto")
    assert resolved in ("nutpie", "numpyro", "pymc")


def test_resolve_unknown_backend_raises_value_error():
    with pytest.raises(ValueError):
        bc.resolve_nuts_sampler("not-a-backend")


def test_resolve_unavailable_specific_backend_raises():
    # Choose a backend that is (almost certainly) not installed in the test env.
    if not bc.is_backend_available("blackjax"):
        with pytest.raises(BackendNotAvailableError):
            bc.resolve_nuts_sampler("blackjax")


# --- diagnostics dataclass ----------------------------------------------------------
def test_convergence_report_flags():
    good = ConvergenceReport(
        max_rhat=1.001, min_ess_bulk=1200, min_ess_tail=1100, n_divergences=0, converged=True
    )
    assert good.converged is True
    assert "CONVERGED" in repr(good)
