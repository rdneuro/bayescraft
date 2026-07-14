"""Gaussian-process regression: exact and Hilbert-space (HSGP).

Two estimators, both regressors with automatic relevance determination (one lengthscale
per input dimension) and inputs standardized inside/around the model graph:

- :class:`BayesianGPRegression` -- exact GP with a Gaussian likelihood via
  ``pm.gp.Marginal``. Predictions use the GP ``conditional`` (the exact-GP way).
- :class:`BayesianHSGPRegression` -- the Hilbert-space reduced-rank approximation via
  ``pm.gp.HSGP``. It is parametric (a fixed basis), so predictions flow through the
  standard ``set_data`` path and it can be dropped into larger models cheaply.

Both are practical for low input dimension (``d`` <= 3); above that, exact GPs stop
scaling and HSGP's basis grows as the product over dimensions.

Heavy dependencies (PyMC, ArviZ) are imported lazily inside methods.
"""
from __future__ import annotations

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .._scaling import standardize_stats
from .._validation import validate_predict_data
from ..base import BayesianEstimator, BayesianRegressorMixin
from ..config import (
    DEFAULT_BACKEND,
    DEFAULT_CHAINS,
    DEFAULT_DRAWS,
    DEFAULT_TARGET_ACCEPT,
    DEFAULT_TUNE,
)
from ..linear._families import add_likelihood, validate_targets
from ._kernels import build_cov, validate_kernel

__all__ = ["BayesianGPRegression", "BayesianHSGPRegression", "normalize_m"]

_HSGP_FAMILIES = ("gaussian", "student_t")


def normalize_m(m, input_dim: int) -> list[int]:
    """Broadcast the basis-count argument ``m`` to one value per input dimension.

    Parameters
    ----------
    m : int or sequence of int
        Number of basis functions. A scalar is repeated across dimensions.
    input_dim : int
        Number of input dimensions.

    Returns
    -------
    list of int of length ``input_dim``

    Raises
    ------
    ValueError
        If a sequence is given whose length does not match ``input_dim``.
    """
    if np.isscalar(m):
        return [int(m)] * input_dim
    m = list(m)
    if len(m) != input_dim:
        raise ValueError(f"m has length {len(m)} but input has {input_dim} dimensions.")
    return [int(v) for v in m]


class _GPBase(BayesianRegressorMixin, BayesianEstimator):
    """Shared lengthscale/amplitude priors and hyperparameter extraction for GP models."""

    def _check_kernel(self) -> None:
        validate_kernel(self.kernel)

    def _feature_coord(self, n_features):
        names = getattr(self, "feature_names_in_", None)
        return names if names is not None else np.arange(n_features)

    def _add_gp_priors(self, input_dim):
        """Create ARD lengthscale, amplitude, and return them (inside a model context)."""
        import pymc as pm

        ls = pm.InverseGamma(
            "lengthscale",
            alpha=self.lengthscale_prior_alpha,
            beta=self.lengthscale_prior_beta,
            dims="feature",
        )
        amplitude = pm.HalfNormal("amplitude", sigma=self.amplitude_prior_scale)
        cov = build_cov(self.kernel, input_dim, ls, amplitude**2)
        return ls, amplitude, cov

    def _extract_gp_hyperparameters(self, gp_type: str) -> None:
        posterior = self.idata_.posterior
        self.lengthscale_ = np.asarray(
            posterior["lengthscale"].mean(dim=("chain", "draw")).values
        )
        self.lengthscale_orig_ = self.lengthscale_ * self.X_scale_
        self.amplitude_ = float(posterior["amplitude"].mean())
        if "sigma" in posterior:
            self.sigma_ = float(posterior["sigma"].mean())
        if "nu" in posterior:
            self.nu_ = float(posterior["nu"].mean())
        self.gp_ = {
            "type": gp_type,
            "kernel": self.kernel,
            "lengthscale": self.lengthscale_,
            "lengthscale_original_scale": self.lengthscale_orig_,
            "amplitude": self.amplitude_,
        }


class BayesianGPRegression(_GPBase):
    """Exact Gaussian-process regression (Gaussian likelihood, ``pm.gp.Marginal``).

    Parameters
    ----------
    kernel : {"rbf", "matern32", "matern52"}, default="rbf"
        Stationary covariance function.
    standardize : bool, default=True
        Standardize inputs (recommended; lengthscale priors assume unit-scale inputs).
    lengthscale_prior_alpha, lengthscale_prior_beta : float, default=(3.0, 3.0)
        Shape and scale of the ``InverseGamma`` ARD lengthscale prior (per dimension).
    amplitude_prior_scale : float, default=1.0
        Scale of the ``HalfNormal`` prior on the marginal amplitude.
    sigma_prior_scale : float, default=1.0
        Scale of the ``HalfNormal`` observation-noise prior.
    backend, draws, tune, chains, target_accept, random_seed, sampler_kwargs
        Inference controls shared across the library (see :mod:`bayescraft.config`).
    compute_convergence, progressbar
        Whether to run the convergence gate and show a progress bar.

    Attributes
    ----------
    lengthscale_ : np.ndarray of shape (n_features,)
        Posterior-mean lengthscales on the standardized input scale.
    lengthscale_orig_ : np.ndarray of shape (n_features,)
        Lengthscales mapped back to the original input scale.
    amplitude_ : float
        Posterior-mean marginal amplitude.
    sigma_ : float
        Posterior-mean observation noise.
    gp_ : dict
        Summary of the fitted kernel.

    Notes
    -----
    Exact inference costs O(n^3); use :class:`BayesianHSGPRegression` beyond a few
    thousand points. Prediction reverts to the mean (with growing uncertainty) away from
    the training data.
    """

    def __init__(
        self,
        *,
        kernel: str = "rbf",
        standardize: bool = True,
        lengthscale_prior_alpha: float = 3.0,
        lengthscale_prior_beta: float = 3.0,
        amplitude_prior_scale: float = 1.0,
        sigma_prior_scale: float = 1.0,
        backend: str = DEFAULT_BACKEND,
        draws: int = DEFAULT_DRAWS,
        tune: int = DEFAULT_TUNE,
        chains: int = DEFAULT_CHAINS,
        target_accept: float = DEFAULT_TARGET_ACCEPT,
        random_seed: int | None = None,
        sampler_kwargs: dict | None = None,
        compute_convergence: bool = True,
        progressbar: bool = True,
    ):
        self.kernel = kernel
        self.standardize = standardize
        self.lengthscale_prior_alpha = lengthscale_prior_alpha
        self.lengthscale_prior_beta = lengthscale_prior_beta
        self.amplitude_prior_scale = amplitude_prior_scale
        self.sigma_prior_scale = sigma_prior_scale
        self.backend = backend
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.target_accept = target_accept
        self.random_seed = random_seed
        self.sampler_kwargs = sampler_kwargs
        self.compute_convergence = compute_convergence
        self.progressbar = progressbar

    def fit(self, X, y=None):
        """Validate the kernel, then run the standard fit workflow."""
        self._check_kernel()
        return super().fit(X, y)

    def _build_model(self, X, y):
        import pymc as pm

        _n_samples, n_features = X.shape
        x_mean, x_scale = standardize_stats(X, self.standardize)
        self.X_mean_ = x_mean
        self.X_scale_ = x_scale
        X_std = (X - x_mean) / x_scale  # numeric; Marginal takes concrete X

        validate_targets("gaussian", y)
        y_used = np.asarray(y, dtype=float)

        coords = {"feature": np.asarray(self._feature_coord(n_features))}
        with pm.Model(coords=coords) as model:
            _ls, _amplitude, cov = self._add_gp_priors(n_features)
            gp = pm.gp.Marginal(cov_func=cov)
            sigma = pm.HalfNormal("sigma", sigma=self.sigma_prior_scale)
            gp.marginal_likelihood("y_obs", X=X_std, y=y_used, sigma=sigma)

        self._gp_object_ = gp
        self._pred_nodes_built_ = False
        return model

    def _extract_fitted(self) -> None:
        self._extract_gp_hyperparameters("exact")

    # --- prediction via the GP conditional ---------------------------------------
    def _standardize(self, X) -> np.ndarray:
        return (X - self.X_mean_) / self.X_scale_

    def _predict_conditional(self, X, var_name: str):
        import pymc as pm

        X = validate_predict_data(self, X)
        X_std = self._standardize(X)
        if not getattr(self, "_pred_nodes_built_", False):
            # build the conditional prediction nodes once, on a mutable data container
            with self.model_:
                X_pred = pm.Data("X_pred", X_std, dims=("pred_id", "feature"))
                self._gp_object_.conditional("f_pred", X_pred, pred_noise=False)
                self._gp_object_.conditional("y_pred", X_pred, pred_noise=True)
            self._pred_nodes_built_ = True
        else:
            with self.model_:
                pm.set_data(
                    {"X_pred": X_std}, coords={"pred_id": np.arange(X_std.shape[0])}
                )
        with self.model_:
            ppc = pm.sample_posterior_predictive(
                self.idata_,
                var_names=[var_name],
                predictions=True,
                progressbar=False,
                random_seed=self.random_seed,
            )
        return ppc.predictions[var_name]

    def predict(self, X):
        """Return the posterior-mean latent function (noise-free expectation) at ``X``."""
        check_is_fitted(self)
        f = self._predict_conditional(X, "f_pred")
        return np.asarray(f.mean(dim=("chain", "draw")).values)

    def predict_dist(self, X):
        """Return full posterior-predictive draws (including observation noise) at ``X``."""
        check_is_fitted(self)
        return self._predict_conditional(X, "y_pred")


class BayesianHSGPRegression(_GPBase):
    """Hilbert-space (reduced-rank) approximate GP regression via ``pm.gp.HSGP``.

    Parametric and fast: the GP is expanded in a fixed set of basis functions, so cost is
    linear in the number of observations and predictions flow through ``set_data``.

    Parameters
    ----------
    kernel : {"rbf", "matern32", "matern52"}, default="rbf"
        Stationary covariance function (a spectral density is required).
    family : {"gaussian", "student_t"}, default="gaussian"
        Observation family (identity link).
    m : int or sequence of int, default=20
        Number of basis functions per input dimension. Too few oversmooths; too many
        wastes compute. The basis grows as the product over dimensions.
    c : float, default=1.5
        Boundary factor; the approximation domain is ``L = c * max|x|`` per dimension.
    standardize : bool, default=True
        Standardize inputs (recommended).
    lengthscale_prior_alpha, lengthscale_prior_beta : float, default=(3.0, 3.0)
        ARD ``InverseGamma`` lengthscale prior (per dimension).
    amplitude_prior_scale, sigma_prior_scale : float, default=1.0
        Amplitude and noise ``HalfNormal`` prior scales.
    backend, draws, tune, chains, target_accept, random_seed, sampler_kwargs
        Inference controls shared across the library.
    compute_convergence, progressbar
        Whether to run the convergence gate and show a progress bar.

    Attributes
    ----------
    m_ : list of int
        Basis counts per dimension actually used.
    L_ : list of float
        Approximation half-domain per dimension (standardized scale).
    lengthscale_ / lengthscale_orig_ / amplitude_ / sigma_ : see base.
    gp_ : dict
        Summary of the fitted kernel and basis.
    """

    def __init__(
        self,
        *,
        kernel: str = "rbf",
        family: str = "gaussian",
        m=20,
        c: float = 1.5,
        standardize: bool = True,
        lengthscale_prior_alpha: float = 3.0,
        lengthscale_prior_beta: float = 3.0,
        amplitude_prior_scale: float = 1.0,
        sigma_prior_scale: float = 1.0,
        backend: str = DEFAULT_BACKEND,
        draws: int = DEFAULT_DRAWS,
        tune: int = DEFAULT_TUNE,
        chains: int = DEFAULT_CHAINS,
        target_accept: float = DEFAULT_TARGET_ACCEPT,
        random_seed: int | None = None,
        sampler_kwargs: dict | None = None,
        compute_convergence: bool = True,
        progressbar: bool = True,
    ):
        self.kernel = kernel
        self.family = family
        self.m = m
        self.c = c
        self.standardize = standardize
        self.lengthscale_prior_alpha = lengthscale_prior_alpha
        self.lengthscale_prior_beta = lengthscale_prior_beta
        self.amplitude_prior_scale = amplitude_prior_scale
        self.sigma_prior_scale = sigma_prior_scale
        self.backend = backend
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.target_accept = target_accept
        self.random_seed = random_seed
        self.sampler_kwargs = sampler_kwargs
        self.compute_convergence = compute_convergence
        self.progressbar = progressbar

    def _check_family(self) -> None:
        if self.family not in _HSGP_FAMILIES:
            raise ValueError(
                f"BayesianHSGPRegression supports families {_HSGP_FAMILIES}; "
                f"got family={self.family!r}."
            )

    def fit(self, X, y=None):
        """Validate the kernel and family, then run the standard fit workflow."""
        self._check_kernel()
        self._check_family()
        return super().fit(X, y)

    def _build_model(self, X, y):
        import pymc as pm

        n_samples, n_features = X.shape
        x_mean, x_scale = standardize_stats(X, self.standardize)
        self.X_mean_ = x_mean
        self.X_scale_ = x_scale

        validate_targets(self.family, y)
        y_used = np.asarray(y, dtype=float)

        m = normalize_m(self.m, n_features)
        # fix the approximation domain numerically so predictions stay consistent
        X_std_numeric = (X - x_mean) / x_scale
        L = (self.c * np.abs(X_std_numeric).max(axis=0)).astype(float)
        L = np.where(L == 0.0, 1.0, L)  # guard degenerate dimensions
        self.m_ = list(m)
        self.L_ = L.tolist()

        coords = {
            "obs_id": np.arange(n_samples),
            "feature": np.asarray(self._feature_coord(n_features)),
        }
        with pm.Model(coords=coords) as model:
            X_data = pm.Data(self._data_container_name, X, dims=("obs_id", "feature"))
            X_std = (X_data - x_mean) / x_scale
            _ls, _amplitude, cov = self._add_gp_priors(n_features)
            gp = pm.gp.HSGP(m=list(m), L=list(L), cov_func=cov)
            f = gp.prior("f", X=X_std)
            pm.Deterministic("mu_obs", f, dims="obs_id")
            add_likelihood(self.family, f, y_used, "obs_id", sigma_scale=self.sigma_prior_scale)

        self._gp_object_ = gp
        return model

    def _extract_fitted(self) -> None:
        self._extract_gp_hyperparameters("hsgp")
        self.gp_["m"] = self.m_
        self.gp_["L"] = self.L_

    def predict(self, X):
        """Return the posterior-mean latent function (noise-free expectation) at ``X``."""
        check_is_fitted(self)
        mu = self._predict_latent(X, ["mu_obs"])["mu_obs"]
        return np.asarray(mu.mean(dim=("chain", "draw")).values)
