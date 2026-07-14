"""Bayesian generalized linear models with an sklearn-style API.

This module implements the workhorse of the library: a family of GLM estimators that share
a single linear-predictor core and differ only in their observation family. Predictors are
standardized inside the model graph for sampling efficiency, and coefficients are reported
back on the original data scale (like scikit-learn's ``coef_``).

Public estimators
-----------------
- :class:`BayesianLinearRegression` -- Gaussian family, identity link.
- :class:`BayesianRobustRegression` -- Student-t family (outlier-robust).
- :class:`BayesianPoissonRegression` -- Poisson family, log link (counts).
- :class:`BayesianNegativeBinomialRegression` -- overdispersed counts.
- :class:`BayesianLogisticRegression` -- Bernoulli family, logit link (binary classifier).
- :class:`BayesianGLM` -- generic regressor with a selectable family.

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
from ..base import BayesianClassifierMixin, BayesianEstimator, BayesianRegressorMixin
from ..config import (
    DEFAULT_BACKEND,
    DEFAULT_CHAINS,
    DEFAULT_DRAWS,
    DEFAULT_TARGET_ACCEPT,
    DEFAULT_TUNE,
)
from ._families import SUPPORTED_FAMILIES, add_likelihood, validate_family, validate_targets

__all__ = [
    "BayesianGLM",
    "BayesianLinearRegression",
    "BayesianRobustRegression",
    "BayesianPoissonRegression",
    "BayesianNegativeBinomialRegression",
    "BayesianLogisticRegression",
]

_REGRESSION_FAMILIES = ("gaussian", "student_t", "poisson", "negativebinomial")


class _GLMBase(BayesianEstimator):
    """Shared implementation for all GLM estimators.

    Subclasses fix or restrict the ``family`` and pick the appropriate sklearn mixin.
    Not part of the public API.
    """

    # subclasses narrow this to enforce which families they accept
    _allowed_families: tuple[str, ...] = SUPPORTED_FAMILIES

    def __init__(
        self,
        family: str = "gaussian",
        *,
        standardize: bool = True,
        coef_prior_scale: float = 1.0,
        intercept_prior_scale: float = 5.0,
        sigma_prior_scale: float = 1.0,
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
        self.coef_prior_scale = coef_prior_scale
        self.intercept_prior_scale = intercept_prior_scale
        self.sigma_prior_scale = sigma_prior_scale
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

    # --- family policy ------------------------------------------------------------
    @property
    def _is_classifier(self) -> bool:
        return self.family == "bernoulli"

    @property
    def _y_numeric(self) -> bool:  # classifiers accept label arrays
        return not self._is_classifier

    def _check_family(self) -> None:
        validate_family(self.family)
        if self.family not in self._allowed_families:
            raise ValueError(
                f"{type(self).__name__} does not support family={self.family!r}. "
                f"Allowed: {self._allowed_families}."
            )

    def fit(self, X, y=None):
        """Validate the family, then run the standard fit workflow (see base class)."""
        self._check_family()
        return super().fit(X, y)

    # --- model construction -------------------------------------------------------
    def _build_model(self, X, y):
        import pymc as pm

        n_samples, n_features = X.shape

        x_mean, x_scale = standardize_stats(X, self.standardize)
        self.X_mean_ = x_mean
        self.X_scale_ = x_scale

        if self._is_classifier:
            classes, y_index = np.unique(y, return_inverse=True)
            if classes.shape[0] != 2:
                raise ValueError(
                    f"{type(self).__name__} supports binary targets only; "
                    f"got {classes.shape[0]} classes."
                )
            self.classes_ = classes
            y_used = y_index.astype("int64")
        else:
            validate_targets(self.family, y)
            y_used = np.asarray(y, dtype=float)

        feature_names = getattr(self, "feature_names_in_", None)
        feature_coord = feature_names if feature_names is not None else np.arange(n_features)
        coords = {"obs_id": np.arange(n_samples), "feature": np.asarray(feature_coord)}

        with pm.Model(coords=coords) as model:
            X_data = pm.Data(self._data_container_name, X, dims=("obs_id", "feature"))
            # standardization lives inside the graph so predictions accept raw X
            X_std = (X_data - x_mean) / x_scale
            intercept = pm.Normal("intercept", mu=0.0, sigma=self.intercept_prior_scale)
            beta = pm.Normal("beta", mu=0.0, sigma=self.coef_prior_scale, dims="feature")
            eta = pm.Deterministic(
                "eta", intercept + pm.math.dot(X_std, beta), dims="obs_id"
            )
            add_likelihood(self.family, eta, y_used, "obs_id", sigma_scale=self.sigma_prior_scale)
        return model

    # --- fitted-attribute extraction ---------------------------------------------
    def _extract_fitted(self) -> None:
        posterior = self.idata_.posterior
        beta_draws = (
            posterior["beta"].stack(sample=("chain", "draw")).transpose("sample", "feature").values
        )  # (n_draws, n_features)
        intercept_draws = (
            posterior["intercept"].stack(sample=("chain", "draw")).values
        )  # (n_draws,)

        scale = self.X_scale_
        mean = self.X_mean_
        # back-transform to the original predictor scale
        beta_orig = back_transform_coef(beta_draws, scale)  # (n_draws, n_features)
        intercept_orig = back_transform_intercept(intercept_draws, beta_draws, mean, scale)

        self.coef_ = beta_orig.mean(axis=0)
        self.coef_hdi_ = np.vstack(
            [hdi_1d(beta_orig[:, j]) for j in range(beta_orig.shape[1])]
        )  # (n_features, 2)
        self.coef_std_ = beta_draws.mean(axis=0)  # standardized-scale means
        self.intercept_ = float(intercept_orig.mean())
        self.intercept_hdi_ = hdi_1d(intercept_orig)

        for aux in ("sigma", "nu", "alpha"):
            if aux in posterior:
                setattr(self, f"{aux}_", float(posterior[aux].mean()))


class BayesianGLM(BayesianRegressorMixin, _GLMBase):
    """Bayesian generalized linear model with a selectable regression family.

    Supports ``{"gaussian", "student_t", "poisson", "negativebinomial"}``. For binary
    classification use :class:`BayesianLogisticRegression`.

    Parameters
    ----------
    family : {"gaussian", "student_t", "poisson", "negativebinomial"}, default="gaussian"
        Observation family. Gaussian for continuous responses, Student-t for
        outlier-robust regression, Poisson/Negative-Binomial for counts.
    standardize : bool, default=True
        Standardize predictors inside the model graph (recommended for sampling).
    coef_prior_scale : float, default=1.0
        Scale of the ``Normal`` prior on standardized-scale coefficients.
    intercept_prior_scale : float, default=5.0
        Scale of the ``Normal`` prior on the intercept.
    sigma_prior_scale : float, default=1.0
        Scale of the ``HalfNormal`` residual-scale prior (continuous families only).
    priors : str, default="auto"
        Reserved for future PreliZ-based elicitation; currently only ``"auto"``.
    backend, draws, tune, chains, target_accept, random_seed, sampler_kwargs
        Inference controls shared across the library (see :mod:`bayescraft.config`).
    compute_convergence, progressbar
        Whether to run the convergence gate and show a progress bar.

    Attributes
    ----------
    coef_ : np.ndarray of shape (n_features,)
        Posterior-mean coefficients on the original predictor scale.
    coef_hdi_ : np.ndarray of shape (n_features, 2)
        94% highest-density intervals for the coefficients.
    intercept_ : float
        Posterior-mean intercept on the original scale.
    sigma_ / nu_ / alpha_ : float
        Family-specific auxiliary parameters (present depending on family).

    See the base class for the shared diagnostic attributes (``idata_``, ``converged_``,
    ``loo_``, ...).
    """

    _allowed_families = _REGRESSION_FAMILIES


class BayesianLinearRegression(BayesianRegressorMixin, _GLMBase):
    """Bayesian linear regression (Gaussian family, identity link)."""

    _allowed_families = ("gaussian",)

    def __init__(
        self,
        *,
        standardize: bool = True,
        coef_prior_scale: float = 1.0,
        intercept_prior_scale: float = 5.0,
        sigma_prior_scale: float = 1.0,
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
        super().__init__(
            family="gaussian",
            standardize=standardize,
            coef_prior_scale=coef_prior_scale,
            intercept_prior_scale=intercept_prior_scale,
            sigma_prior_scale=sigma_prior_scale,
            priors=priors,
            backend=backend,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            sampler_kwargs=sampler_kwargs,
            compute_convergence=compute_convergence,
            progressbar=progressbar,
        )


class BayesianRobustRegression(BayesianRegressorMixin, _GLMBase):
    """Outlier-robust Bayesian regression (Student-t family, identity link)."""

    _allowed_families = ("student_t",)

    def __init__(
        self,
        *,
        standardize: bool = True,
        coef_prior_scale: float = 1.0,
        intercept_prior_scale: float = 5.0,
        sigma_prior_scale: float = 1.0,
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
        super().__init__(
            family="student_t",
            standardize=standardize,
            coef_prior_scale=coef_prior_scale,
            intercept_prior_scale=intercept_prior_scale,
            sigma_prior_scale=sigma_prior_scale,
            priors=priors,
            backend=backend,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            sampler_kwargs=sampler_kwargs,
            compute_convergence=compute_convergence,
            progressbar=progressbar,
        )


class BayesianPoissonRegression(BayesianRegressorMixin, _GLMBase):
    """Bayesian Poisson regression for equidispersed counts (log link)."""

    _allowed_families = ("poisson",)

    def __init__(
        self,
        *,
        standardize: bool = True,
        coef_prior_scale: float = 1.0,
        intercept_prior_scale: float = 5.0,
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
        super().__init__(
            family="poisson",
            standardize=standardize,
            coef_prior_scale=coef_prior_scale,
            intercept_prior_scale=intercept_prior_scale,
            priors=priors,
            backend=backend,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            sampler_kwargs=sampler_kwargs,
            compute_convergence=compute_convergence,
            progressbar=progressbar,
        )


class BayesianNegativeBinomialRegression(BayesianRegressorMixin, _GLMBase):
    """Bayesian Negative-Binomial regression for overdispersed counts (log link)."""

    _allowed_families = ("negativebinomial",)

    def __init__(
        self,
        *,
        standardize: bool = True,
        coef_prior_scale: float = 1.0,
        intercept_prior_scale: float = 5.0,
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
        super().__init__(
            family="negativebinomial",
            standardize=standardize,
            coef_prior_scale=coef_prior_scale,
            intercept_prior_scale=intercept_prior_scale,
            priors=priors,
            backend=backend,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            sampler_kwargs=sampler_kwargs,
            compute_convergence=compute_convergence,
            progressbar=progressbar,
        )


class BayesianLogisticRegression(BayesianClassifierMixin, _GLMBase):
    """Bayesian logistic regression for binary classification (Bernoulli, logit link).

    Unlike the base classifier mixin, :meth:`predict_proba` here averages the latent class
    probability ``p`` (smoother and lower-variance) rather than posterior-predictive label
    frequencies.

    Attributes
    ----------
    classes_ : np.ndarray of shape (2,)
        The two class labels, in the order used for the probability columns.
    coef_ : np.ndarray of shape (n_features,)
        Posterior-mean log-odds coefficients on the original predictor scale.
    """

    _allowed_families = ("bernoulli",)

    def __init__(
        self,
        *,
        standardize: bool = True,
        coef_prior_scale: float = 1.0,
        intercept_prior_scale: float = 5.0,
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
        super().__init__(
            family="bernoulli",
            standardize=standardize,
            coef_prior_scale=coef_prior_scale,
            intercept_prior_scale=intercept_prior_scale,
            sigma_prior_scale=1.0,  # unused by the Bernoulli family
            priors=priors,
            backend=backend,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            sampler_kwargs=sampler_kwargs,
            compute_convergence=compute_convergence,
            progressbar=progressbar,
        )

    def predict_proba(self, X):
        """Return class probabilities by averaging the latent probability ``p``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, 2)
            Columns correspond to ``classes_[0]`` and ``classes_[1]``.
        """
        check_is_fitted(self)
        p_draws = self._predict_latent(X, ["p"])["p"]  # (chain, draw, n_samples)
        p1 = np.asarray(p_draws.mean(dim=("chain", "draw")).values)  # P(classes_[1])
        return np.column_stack([1.0 - p1, p1])
