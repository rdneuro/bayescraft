"""Hierarchical (multilevel) regression with partial pooling.

This module implements :class:`BayesianHierarchicalRegression`, a continuous-response
multilevel model that borrows strength across groups. It uses the non-centered
parameterization by default (the standard antidote to the "funnel" geometry that produces
divergences) and offers three random-effect structures:

- varying intercepts (default),
- varying intercepts and slopes with independent scales,
- varying intercepts and slopes with a full LKJ-correlated covariance.

Groups are passed to :meth:`fit` via the ``groups`` argument (a label per observation),
following the scikit-learn convention for group-aware estimators.

Heavy dependencies (PyMC, ArviZ) are imported lazily inside methods.
"""
from __future__ import annotations

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .._scaling import (
    back_transform_coef,
    back_transform_intercept,
    hdi_1d,
    standardize_stats,
)
from .._validation import validate_predict_data
from ..base import BayesianEstimator, BayesianRegressorMixin
from ..config import (
    DEFAULT_BACKEND,
    DEFAULT_CHAINS,
    DEFAULT_DRAWS,
    DEFAULT_TARGET_ACCEPT,
    DEFAULT_TUNE,
)
from ..linear._families import add_likelihood, validate_family, validate_targets

__all__ = ["BayesianHierarchicalRegression", "encode_group_labels"]

_ALLOWED_FAMILIES = ("gaussian", "student_t")


def encode_group_labels(groups, known_groups) -> np.ndarray:
    """Map observation group labels to integer codes against a known set of groups.

    Parameters
    ----------
    groups : array-like of shape (n_samples,)
        Group label per observation.
    known_groups : np.ndarray of shape (n_groups,)
        The ordered set of groups seen at fit time (``groups_``).

    Returns
    -------
    np.ndarray of shape (n_samples,), dtype int64
        Integer codes into ``known_groups``.

    Raises
    ------
    ValueError
        If any label is not among ``known_groups`` (new-group prediction is not
        supported; use ``groups=None`` for a population-level prediction instead).
    """
    groups = np.asarray(groups)
    lookup = {label: code for code, label in enumerate(known_groups)}
    unseen = sorted({g for g in np.unique(groups).tolist() if g not in lookup})
    if unseen:
        raise ValueError(
            f"Unseen group labels at prediction time: {unseen}. New-group prediction is "
            f"not supported; pass groups=None for a population-level prediction."
        )
    return np.array([lookup[g] for g in groups], dtype="int64")


class BayesianHierarchicalRegression(BayesianRegressorMixin, BayesianEstimator):
    """Non-centered multilevel regression with partial pooling.

    Parameters
    ----------
    family : {"gaussian", "student_t"}, default="gaussian"
        Continuous observation family (identity link). Student-t is outlier-robust.
    standardize : bool, default=True
        Standardize predictors inside the model graph (recommended for sampling).
    varying_slopes : bool, default=False
        If True, slopes vary by group in addition to intercepts.
    correlated : bool, default=True
        Only used when ``varying_slopes`` is True. If True, the per-group
        (intercept, slopes) vector is given a full LKJ-correlated covariance; if False,
        the random effects are independent across coefficients.
    coef_prior_scale : float, default=1.0
        Scale of the ``Normal`` prior on population (fixed-effect) coefficients.
    intercept_prior_scale : float, default=5.0
        Scale of the ``Normal`` prior on the population intercept.
    group_scale_prior : float, default=1.0
        Scale of the ``HalfNormal`` prior on the random-effect standard deviations.
    sigma_prior_scale : float, default=1.0
        Scale of the ``HalfNormal`` residual-scale prior.
    lkj_eta : float, default=2.0
        LKJ concentration for the correlated random-effect covariance (``>1`` favors
        weaker correlations). Only used when ``varying_slopes and correlated``.
    priors : str, default="auto"
        Reserved for future PreliZ-based elicitation.
    backend, draws, tune, chains, target_accept, random_seed, sampler_kwargs
        Inference controls shared across the library (see :mod:`bayescraft.config`).
    compute_convergence, progressbar
        Whether to run the convergence gate and show a progress bar.

    Attributes
    ----------
    groups_ : np.ndarray of shape (n_groups,)
        The ordered set of group labels seen at fit time.
    n_groups_ : int
        Number of groups.
    coef_ : np.ndarray of shape (n_features,)
        Posterior-mean population (fixed-effect) coefficients, original scale.
    coef_hdi_ : np.ndarray of shape (n_features, 2)
        94% HDIs for the population coefficients.
    intercept_ : float
        Posterior-mean population intercept, original scale.
    group_effects_ : np.ndarray of shape (n_groups,)
        Posterior-mean per-group intercepts, original scale (aligned with ``groups_``).
    group_effects_hdi_ : np.ndarray of shape (n_groups, 2)
        94% HDIs for the per-group intercepts.
    group_deviations_ : np.ndarray of shape (n_groups,)
        Per-group intercept deviations from the population mean (scale-invariant).
    group_slopes_ : np.ndarray of shape (n_groups, n_features)
        Posterior-mean per-group slopes, original scale (only if ``varying_slopes``).
    population_ : dict
        Population-level summaries (intercept, group scale).
    sigma_ / nu_ : float
        Residual scale and (for Student-t) degrees of freedom.

    See the base class for the shared diagnostic attributes (``idata_``, ``converged_``,
    ``loo_``, ...).
    """

    _outcome_name = "y_obs"
    _data_container_name = "X_data"
    _obs_dim_name = "obs_id"
    _group_container_name = "group_idx"
    _supports_sbc = False  # fit(X, y, groups=...) is non-standard for the generic SBC path

    def __init__(
        self,
        *,
        family: str = "gaussian",
        standardize: bool = True,
        varying_slopes: bool = False,
        correlated: bool = True,
        coef_prior_scale: float = 1.0,
        intercept_prior_scale: float = 5.0,
        group_scale_prior: float = 1.0,
        sigma_prior_scale: float = 1.0,
        lkj_eta: float = 2.0,
        priors: str = "auto",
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
        self.family = family
        self.standardize = standardize
        self.varying_slopes = varying_slopes
        self.correlated = correlated
        self.coef_prior_scale = coef_prior_scale
        self.intercept_prior_scale = intercept_prior_scale
        self.group_scale_prior = group_scale_prior
        self.sigma_prior_scale = sigma_prior_scale
        self.lkj_eta = lkj_eta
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

    def _check_family(self) -> None:
        validate_family(self.family)
        if self.family not in _ALLOWED_FAMILIES:
            raise ValueError(
                f"BayesianHierarchicalRegression supports families {_ALLOWED_FAMILIES}; "
                f"got family={self.family!r}."
            )

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, groups=None):
        """Fit the multilevel model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        groups : array-like of shape (n_samples,)
            Group label for each observation. Required.

        Returns
        -------
        self : object
        """
        self._check_family()
        if groups is None:
            raise ValueError("groups is required for a hierarchical model.")
        groups = np.asarray(groups)
        y_arr = np.asarray(y)
        if groups.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"groups has length {groups.shape[0]} but y has length {y_arr.shape[0]}."
            )
        self.groups_, group_index = np.unique(groups, return_inverse=True)
        self._group_idx_ = group_index.astype("int64")
        self.n_groups_ = int(self.groups_.shape[0])
        return super().fit(X, y)

    # ------------------------------------------------------------------ model
    def _build_model(self, X, y):
        import pymc as pm

        n_samples, n_features = X.shape
        x_mean, x_scale = standardize_stats(X, self.standardize)
        self.X_mean_ = x_mean
        self.X_scale_ = x_scale

        validate_targets(self.family, y)
        y_used = np.asarray(y, dtype=float)

        feature_names = getattr(self, "feature_names_in_", None)
        feature_coord = feature_names if feature_names is not None else np.arange(n_features)
        coords = {
            "obs_id": np.arange(n_samples),
            "feature": np.asarray(feature_coord),
            "group": np.asarray(self.groups_),
        }
        if self.varying_slopes and self.correlated:
            coords["re"] = np.arange(n_features + 1)  # intercept + slopes

        with pm.Model(coords=coords) as model:
            X_data = pm.Data(self._data_container_name, X, dims=("obs_id", "feature"))
            group_idx = pm.Data(self._group_container_name, self._group_idx_, dims="obs_id")
            X_std = (X_data - x_mean) / x_scale

            # population-level (fixed) effects
            mu_alpha = pm.Normal("mu_alpha", mu=0.0, sigma=self.intercept_prior_scale)
            mu_beta = pm.Normal("mu_beta", mu=0.0, sigma=self.coef_prior_scale, dims="feature")

            if not self.varying_slopes:
                sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=self.group_scale_prior)
                z_alpha = pm.Normal("z_alpha", mu=0.0, sigma=1.0, dims="group")
                alpha = pm.Deterministic("alpha", mu_alpha + sigma_alpha * z_alpha, dims="group")
                eta = pm.Deterministic(
                    "eta", alpha[group_idx] + pm.math.dot(X_std, mu_beta), dims="obs_id"
                )
            else:
                if self.correlated:
                    n_re = n_features + 1
                    sd_dist = pm.HalfNormal.dist(self.group_scale_prior, size=n_re)
                    chol, _corr, _stds = pm.LKJCholeskyCov(
                        "chol_cov", n=n_re, eta=self.lkj_eta, sd_dist=sd_dist, compute_corr=True
                    )
                    z = pm.Normal("z", mu=0.0, sigma=1.0, dims=("re", "group"))  # (n_re, n_groups)
                    re = pm.Deterministic(
                        "re", pm.math.dot(chol, z).T, dims=("group", "re")
                    )  # (n_groups, n_re)
                    alpha = pm.Deterministic("alpha", mu_alpha + re[:, 0], dims="group")
                    beta_g = pm.Deterministic(
                        "beta_g", mu_beta + re[:, 1:], dims=("group", "feature")
                    )
                else:
                    sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=self.group_scale_prior)
                    sigma_beta = pm.HalfNormal(
                        "sigma_beta", sigma=self.group_scale_prior, dims="feature"
                    )
                    z_alpha = pm.Normal("z_alpha", mu=0.0, sigma=1.0, dims="group")
                    z_beta = pm.Normal("z_beta", mu=0.0, sigma=1.0, dims=("group", "feature"))
                    alpha = pm.Deterministic(
                        "alpha", mu_alpha + sigma_alpha * z_alpha, dims="group"
                    )
                    beta_g = pm.Deterministic(
                        "beta_g", mu_beta + z_beta * sigma_beta, dims=("group", "feature")
                    )
                beta_rows = beta_g[group_idx]  # (n_samples, n_features)
                eta = pm.Deterministic(
                    "eta",
                    alpha[group_idx] + (X_std * beta_rows).sum(axis=-1),
                    dims="obs_id",
                )

            # population-level linear predictor (group-independent), for new-group prediction
            pm.Deterministic("mu_pop", mu_alpha + pm.math.dot(X_std, mu_beta), dims="obs_id")
            # response-scale mean (identity link for the continuous families)
            pm.Deterministic("mu_obs", eta, dims="obs_id")

            add_likelihood(self.family, eta, y_used, "obs_id", sigma_scale=self.sigma_prior_scale)
        return model

    # ------------------------------------------------------------------ extraction
    def _extract_fitted(self) -> None:
        posterior = self.idata_.posterior
        scale = self.X_scale_
        mean = self.X_mean_

        mu_beta_std = (
            posterior["mu_beta"]
            .stack(sample=("chain", "draw"))
            .transpose("sample", "feature")
            .values
        )  # (n_draws, n_features)
        mu_alpha_std = posterior["mu_alpha"].stack(sample=("chain", "draw")).values  # (n_draws,)

        coef_draws = back_transform_coef(mu_beta_std, scale)  # (n_draws, n_features)
        intercept_draws = back_transform_intercept(mu_alpha_std, mu_beta_std, mean, scale)

        self.coef_ = coef_draws.mean(axis=0)
        self.coef_hdi_ = np.vstack([hdi_1d(coef_draws[:, j]) for j in range(coef_draws.shape[1])])
        self.intercept_ = float(intercept_draws.mean())
        self.intercept_hdi_ = hdi_1d(intercept_draws)

        alpha_std = (
            posterior["alpha"].stack(sample=("chain", "draw")).transpose("sample", "group").values
        )  # (n_draws, n_groups)

        if not self.varying_slopes:
            offset = (mu_beta_std * (mean / scale)).sum(axis=1)  # (n_draws,)
            group_intercepts = alpha_std - offset[:, None]  # (n_draws, n_groups)
        else:
            beta_g_std = (
                posterior["beta_g"]
                .stack(sample=("chain", "draw"))
                .transpose("sample", "group", "feature")
                .values
            )  # (n_draws, n_groups, n_features)
            self.group_slopes_ = back_transform_coef(beta_g_std, scale).mean(axis=0)  # (G, p)
            # per-group intercept uses each group's own slopes
            group_intercepts = back_transform_intercept(alpha_std, beta_g_std, mean, scale)

        self.group_effects_ = group_intercepts.mean(axis=0)  # (n_groups,)
        self.group_effects_hdi_ = np.vstack(
            [hdi_1d(group_intercepts[:, g]) for g in range(group_intercepts.shape[1])]
        )
        self.group_deviations_ = (alpha_std - mu_alpha_std[:, None]).mean(axis=0)

        self.population_ = {
            "intercept": self.intercept_,
            "group_scale": float(posterior["sigma_alpha"].mean())
            if "sigma_alpha" in posterior
            else None,
        }
        for aux in ("sigma", "nu"):
            if aux in posterior:
                setattr(self, f"{aux}_", float(posterior[aux].mean()))

    # ------------------------------------------------------------------ prediction
    def _predict_latent_grouped(self, X, group_idx, var_names):
        """Posterior-predictive sampling with both the design matrix and group index swapped."""
        X = validate_predict_data(self, X)
        import pymc as pm

        with self.model_:
            pm.set_data(
                {self._data_container_name: X, self._group_container_name: group_idx},
                coords={self._obs_dim_name: np.arange(X.shape[0])},
            )
            pred = pm.sample_posterior_predictive(
                self.idata_,
                var_names=list(var_names),
                predictions=True,
                progressbar=False,
                random_seed=self.random_seed,
            )
        return pred.predictions

    def predict(self, X, groups=None):
        """Predict expected responses.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        groups : array-like of shape (n_samples,), optional
            Group label per row. If provided, all labels must be groups seen at fit time
            and the prediction uses each row's group-specific effect. If omitted, the
            prediction is population-level (the expected response for a new/average group).

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        check_is_fitted(self)
        n = np.asarray(X).shape[0]
        if groups is None:
            dummy = np.zeros(n, dtype="int64")  # unused by mu_pop, keeps shapes consistent
            preds = self._predict_latent_grouped(X, dummy, ["mu_pop"])["mu_pop"]
        else:
            group_idx = encode_group_labels(groups, self.groups_)
            preds = self._predict_latent_grouped(X, group_idx, ["mu_obs"])["mu_obs"]
        return np.asarray(preds.mean(dim=("chain", "draw")).values)

    def predict_dist(self, X, groups):
        """Return the full posterior predictive distribution for known groups.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        groups : array-like of shape (n_samples,)
            Group label per row; all must be groups seen at fit time.

        Returns
        -------
        xarray.DataArray of shape (chain, draw, n_samples)
        """
        check_is_fitted(self)
        if groups is None:
            raise ValueError(
                "predict_dist requires known groups. A population-level predictive "
                "distribution (marginalizing over a new group) is not yet supported."
            )
        group_idx = encode_group_labels(groups, self.groups_)
        return self._predict_latent_grouped(X, group_idx, [self._outcome_name])[self._outcome_name]
