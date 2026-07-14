"""Bayesian mixture models: finite and Dirichlet-process (nonparametric) clustering.

Two estimators share one Gaussian (diagonal-covariance) component model and differ only in
the prior over mixing weights:

- :class:`BayesianGaussianMixture` -- a finite mixture of ``n_components`` clusters with a
  symmetric Dirichlet prior on the weights.
- :class:`BayesianDirichletProcessMixture` -- a nonparametric mixture that infers the
  effective number of clusters via a truncated stick-breaking (Dirichlet-process) prior.

Two design choices make these robust to sample:

1. **Marginalized assignments.** The discrete cluster labels are integrated out with
   ``pm.Mixture`` so NUTS samples a continuous model (NUTS cannot sample discrete latents).
2. **Ordered component means.** Components are ordered by their first-feature mean via an
   ordered transform, which breaks the label-switching symmetry and makes R-hat and the
   reported per-component parameters interpretable.

Cluster responsibilities are computed in numpy from the posterior draws of the parameters,
so prediction needs neither PyMC nor a re-entry into the model graph.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import ClusterMixin
from sklearn.utils.validation import check_is_fitted

from .._scaling import standardize_stats
from ..base import BayesianEstimator
from ..config import (
    DEFAULT_CHAINS,
    DEFAULT_DRAWS,
    DEFAULT_TARGET_ACCEPT,
    DEFAULT_TUNE,
)

__all__ = [
    "BayesianGaussianMixture",
    "BayesianDirichletProcessMixture",
    "compute_responsibilities",
]


def compute_responsibilities(X, weights, means, sigmas):
    """Posterior-averaged cluster responsibilities for diagonal Gaussian components.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Data on the same (standardized) scale as the component parameters.
    weights : np.ndarray of shape (n_draws, n_components)
        Posterior draws of the mixing weights.
    means : np.ndarray of shape (n_draws, n_components, n_features)
        Posterior draws of the component means.
    sigmas : np.ndarray of shape (n_draws, n_components, n_features)
        Posterior draws of the component per-feature standard deviations.

    Returns
    -------
    np.ndarray of shape (n_samples, n_components)
        Responsibilities averaged over posterior draws; each row sums to 1.
    """
    from scipy.special import logsumexp

    X = np.asarray(X, dtype=float)
    weights = np.asarray(weights, dtype=float)
    means = np.asarray(means, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)

    log_w = np.log(np.clip(weights, 1e-12, None))[:, None, :]  # (S, 1, K)
    x = X[None, :, None, :]                                     # (1, n, 1, d)
    mu = means[:, None, :, :]                                   # (S, 1, K, d)
    sig = np.clip(sigmas[:, None, :, :], 1e-12, None)           # (S, 1, K, d)
    z = (x - mu) / sig
    log_pdf = (-0.5 * np.log(2.0 * np.pi) - np.log(sig) - 0.5 * z**2).sum(axis=-1)  # (S,n,K)
    log_joint = log_w + log_pdf                                # (S, n, K)
    log_norm = logsumexp(log_joint, axis=-1, keepdims=True)    # (S, n, 1)
    resp = np.exp(log_joint - log_norm)                        # (S, n, K)
    return resp.mean(axis=0)                                   # (n, K)


def _log_likelihood_per_point(X, weights, means, sigmas):
    """Posterior-mean log mixture density at each point (for score_samples)."""
    from scipy.special import logsumexp

    X = np.asarray(X, dtype=float)
    log_w = np.log(np.clip(weights, 1e-12, None))[:, None, :]
    x = X[None, :, None, :]
    mu = means[:, None, :, :]
    sig = np.clip(sigmas[:, None, :, :], 1e-12, None)
    z = (x - mu) / sig
    log_pdf = (-0.5 * np.log(2.0 * np.pi) - np.log(sig) - 0.5 * z**2).sum(axis=-1)
    log_joint = log_w + log_pdf
    per_draw = logsumexp(log_joint, axis=-1)  # (S, n)
    return per_draw.mean(axis=0)              # (n,)


def _stick_breaking(pt, beta):
    """Truncated stick-breaking weights from stick lengths ``beta`` (last stick == 1)."""
    remaining = pt.concatenate([[1.0], pt.cumprod(1.0 - beta)[:-1]])
    return beta * remaining


class _MixtureBase(ClusterMixin, BayesianEstimator):
    """Shared Gaussian-mixture model, extraction, and numpy prediction."""

    _requires_y = False
    _supports_sbc = False  # unsupervised; label-switching makes generic SBC ill-posed
    _outcome_name = "y_obs"
    _data_container_name = "X_data"
    _obs_dim_name = "obs_id"
    _max_stored_draws = 300

    # --- subclass hooks -----------------------------------------------------------
    def _num_components(self) -> int:
        raise NotImplementedError

    def _build_weights(self, pm, pt, n_components):
        raise NotImplementedError

    # --- model --------------------------------------------------------------------
    def _build_model(self, X, y):
        import pymc as pm
        import pytensor.tensor as pt
        from pymc.distributions.transforms import ordered as ordered_transform

        n_samples, n_features = X.shape
        n_components = self._num_components()
        x_mean, x_scale = standardize_stats(X, self.standardize)
        self.X_mean_ = x_mean
        self.X_scale_ = x_scale
        self._X_train_ = np.asarray(X, dtype=float)
        X_std = (X - x_mean) / x_scale

        coords = {
            "obs_id": np.arange(n_samples),
            "feature": np.arange(n_features),
            "component": np.arange(n_components),
        }
        if n_features > 1:
            coords["feature_rest"] = np.arange(n_features - 1)

        with pm.Model(coords=coords) as model:
            X_data = pm.Data(self._data_container_name, X_std, dims=("obs_id", "feature"))
            weights = self._build_weights(pm, pt, n_components)

            mu0 = pm.Normal(
                "mu0",
                mu=0.0,
                sigma=self.mean_prior_scale,
                dims="component",
                transform=ordered_transform,
                initval=np.linspace(-2.0, 2.0, n_components),
            )
            if n_features > 1:
                mu_rest = pm.Normal(
                    "mu_rest",
                    mu=0.0,
                    sigma=self.mean_prior_scale,
                    dims=("component", "feature_rest"),
                )
                mu = pm.Deterministic(
                    "mu",
                    pt.concatenate([mu0[:, None], mu_rest], axis=1),
                    dims=("component", "feature"),
                )
            else:
                mu = pm.Deterministic("mu", mu0[:, None], dims=("component", "feature"))

            sigma = pm.HalfNormal("sigma", sigma=self.scale_prior, dims=("component", "feature"))
            comp_dists = [
                pm.MvNormal.dist(mu=mu[k], cov=pt.diag(sigma[k] ** 2)) for k in range(n_components)
            ]
            pm.Mixture("y_obs", w=weights, comp_dists=comp_dists, observed=X_data)
        return model

    # --- extraction ---------------------------------------------------------------
    def _thin(self, arr):
        n = arr.shape[0]
        if n <= self._max_stored_draws:
            return arr
        idx = np.linspace(0, n - 1, self._max_stored_draws).astype(int)
        return arr[idx]

    def _extract_fitted(self) -> None:
        posterior = self.idata_.posterior
        w = posterior["w"].stack(sample=("chain", "draw")).transpose("sample", "component").values
        mu = (
            posterior["mu"]
            .stack(sample=("chain", "draw"))
            .transpose("sample", "component", "feature")
            .values
        )
        sigma = (
            posterior["sigma"]
            .stack(sample=("chain", "draw"))
            .transpose("sample", "component", "feature")
            .values
        )
        # store thinned standardized-scale draws for numpy prediction
        self._weight_draws_ = self._thin(w)
        self._mean_draws_ = self._thin(mu)
        self._sigma_draws_ = self._thin(sigma)

        scale = self.X_scale_
        mean = self.X_mean_
        self.weights_ = w.mean(axis=0)                                   # (K,)
        self.means_ = (mu * scale + mean).mean(axis=0)                   # (K, d) original scale
        self.covariances_ = ((sigma * scale) ** 2).mean(axis=0)         # (K, d) diagonal variances
        n_components = self._num_components()
        self.n_components_ = int((self.weights_ > 1.0 / (2.0 * n_components)).sum())
        self.labels_ = self.predict(self._X_train_)

    # --- prediction (pure numpy on the standardized scale) ------------------------
    def _standardize(self, X) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.X_mean_) / self.X_scale_

    def predict_proba(self, X):
        """Return cluster responsibilities (posterior-averaged), shape (n_samples, K)."""
        check_is_fitted(self)
        X_std = self._standardize(X)
        return compute_responsibilities(
            X_std, self._weight_draws_, self._mean_draws_, self._sigma_draws_
        )

    def predict(self, X):
        """Return the most probable cluster label for each row."""
        check_is_fitted(self)
        return self.predict_proba(X).argmax(axis=1)

    def score_samples(self, X):
        """Return the posterior-mean log mixture density at each row."""
        check_is_fitted(self)
        X_std = self._standardize(X)
        return _log_likelihood_per_point(
            X_std, self._weight_draws_, self._mean_draws_, self._sigma_draws_
        )


class BayesianGaussianMixture(_MixtureBase):
    """Finite Bayesian Gaussian mixture (diagonal covariance).

    Parameters
    ----------
    n_components : int, default=3
        Number of mixture components.
    weight_concentration : float, default=1.0
        Symmetric Dirichlet concentration on the mixing weights. Values below 1 favor
        sparse (fewer effective) components.
    mean_prior_scale : float, default=3.0
        Scale of the ``Normal`` prior on component means (standardized scale).
    scale_prior : float, default=1.0
        Scale of the ``HalfNormal`` prior on component standard deviations.
    standardize : bool, default=True
        Standardize features before fitting (recommended).
    draws, tune, chains, target_accept, backend, random_seed, sampler_kwargs, \
compute_convergence, progressbar
        Inference controls shared across the library.

    Attributes
    ----------
    weights_ : np.ndarray of shape (n_components,)
    means_ : np.ndarray of shape (n_components, n_features)
        Component means on the original data scale.
    covariances_ : np.ndarray of shape (n_components, n_features)
        Diagonal component variances on the original data scale.
    n_components_ : int
        Effective number of components (weight above ``1 / (2 n_components)``).
    labels_ : np.ndarray of shape (n_samples,)
        Hard cluster assignment for the training data.

    Notes
    -----
    Mixture components are exchangeable; the ordered-means parameterization gives them a
    stable labeling, but do not over-interpret a single component across unrelated fits.
    """

    def __init__(
        self,
        n_components: int = 3,
        *,
        weight_concentration: float = 1.0,
        mean_prior_scale: float = 3.0,
        scale_prior: float = 1.0,
        standardize: bool = True,
        backend: str = "auto",
        draws: int = DEFAULT_DRAWS,
        tune: int = DEFAULT_TUNE,
        chains: int = DEFAULT_CHAINS,
        target_accept: float = DEFAULT_TARGET_ACCEPT,
        random_seed: int | None = None,
        sampler_kwargs: dict | None = None,
        compute_convergence: bool = True,
        progressbar: bool = True,
    ):
        self.n_components = n_components
        self.weight_concentration = weight_concentration
        self.mean_prior_scale = mean_prior_scale
        self.scale_prior = scale_prior
        self.standardize = standardize
        self.backend = backend
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.target_accept = target_accept
        self.random_seed = random_seed
        self.sampler_kwargs = sampler_kwargs
        self.compute_convergence = compute_convergence
        self.progressbar = progressbar

    def _num_components(self) -> int:
        return self.n_components

    def _build_weights(self, pm, pt, n_components):
        return pm.Dirichlet(
            "w", a=np.full(n_components, self.weight_concentration), dims="component"
        )


class BayesianDirichletProcessMixture(_MixtureBase):
    """Nonparametric Bayesian mixture via a truncated Dirichlet process (stick-breaking).

    The number of clusters is not fixed: a stick-breaking prior with concentration
    ``concentration`` places mass on a small, data-driven number of the ``max_components``
    truncation levels, and unused components receive near-zero weight.

    Parameters
    ----------
    max_components : int, default=10
        Truncation level (an upper bound on the number of clusters). Set generously.
    concentration : float, default=1.0
        Dirichlet-process concentration. Larger values encourage more active clusters.
    mean_prior_scale : float, default=3.0
        Scale of the ``Normal`` prior on component means (standardized scale).
    scale_prior : float, default=1.0
        Scale of the ``HalfNormal`` prior on component standard deviations.
    standardize : bool, default=True
        Standardize features before fitting (recommended).
    draws, tune, chains, target_accept, backend, random_seed, sampler_kwargs, \
compute_convergence, progressbar
        Inference controls shared across the library.

    Attributes
    ----------
    weights_ : np.ndarray of shape (max_components,)
        Stick-breaking weights (most will be near zero).
    means_ : np.ndarray of shape (max_components, n_features)
    covariances_ : np.ndarray of shape (max_components, n_features)
    n_components_ : int
        Effective number of active clusters.
    labels_ : np.ndarray of shape (n_samples,)

    Notes
    -----
    The truncation level must exceed the number of clusters the data support; if all
    ``max_components`` receive appreciable weight, raise it. Stick-breaking weights are
    ordered by construction, so component 0 is the largest.
    """

    def __init__(
        self,
        max_components: int = 10,
        *,
        concentration: float = 1.0,
        mean_prior_scale: float = 3.0,
        scale_prior: float = 1.0,
        standardize: bool = True,
        backend: str = "auto",
        draws: int = DEFAULT_DRAWS,
        tune: int = DEFAULT_TUNE,
        chains: int = DEFAULT_CHAINS,
        target_accept: float = DEFAULT_TARGET_ACCEPT,
        random_seed: int | None = None,
        sampler_kwargs: dict | None = None,
        compute_convergence: bool = True,
        progressbar: bool = True,
    ):
        self.max_components = max_components
        self.concentration = concentration
        self.mean_prior_scale = mean_prior_scale
        self.scale_prior = scale_prior
        self.standardize = standardize
        self.backend = backend
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.target_accept = target_accept
        self.random_seed = random_seed
        self.sampler_kwargs = sampler_kwargs
        self.compute_convergence = compute_convergence
        self.progressbar = progressbar

    def _num_components(self) -> int:
        return self.max_components

    def _build_weights(self, pm, pt, n_components):
        sticks = pm.Beta("sticks", alpha=1.0, beta=self.concentration, dims="component")
        sticks = pt.set_subtensor(sticks[-1], 1.0)  # truncate so weights sum to 1
        return pm.Deterministic("w", _stick_breaking(pt, sticks), dims="component")
