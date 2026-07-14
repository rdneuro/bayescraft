"""Bayesian Additive Regression Trees (BART) over ``pymc-bart``.

BART is a nonparametric sum-of-trees model: a flexible fit built from many deliberately
weak trees, with calibrated Bayesian uncertainty and minimal tuning. It is the natural
choice for interaction-heavy responses where you do not want to specify a functional form.

Two estimators are provided, mirroring scikit-learn's tree API:

- :class:`BayesianBARTRegressor` -- continuous/count responses.
- :class:`BayesianBARTClassifier` -- binary responses.

Interpretability tools are exposed as methods: :meth:`variable_importance` (native
``pymc-bart`` importance from the tree-inclusion record) and :meth:`partial_dependence`
(computed model-agnostically from the prediction path, so it does not depend on
``pymc-bart``'s plotting internals).

Notes
-----
BART is sampled by the Particle-Gibbs (PGBART) step method, which runs in native PyMC and
cannot be mixed with the JAX NUTS backends. These estimators therefore always use the
native sampler and do not expose a ``backend`` argument. BART also does not extrapolate:
predictions flatten outside the training range.
"""
from __future__ import annotations

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .._scaling import hdi_1d
from .._validation import validate_predict_data
from ..base import BayesianClassifierMixin, BayesianEstimator, BayesianRegressorMixin
from ..config import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TARGET_ACCEPT, DEFAULT_TUNE
from ..linear._families import add_likelihood, validate_targets

__all__ = ["BayesianBARTRegressor", "BayesianBARTClassifier"]

_REGRESSION_FAMILIES = ("gaussian", "student_t", "poisson", "negativebinomial")


class _BARTBase(BayesianEstimator):
    """Shared BART model construction, sampling, and interpretability."""

    _allowed_families: tuple[str, ...] = _REGRESSION_FAMILIES

    def __init__(
        self,
        family: str = "gaussian",
        *,
        m: int = 50,
        alpha: float = 0.95,
        beta: float = 2.0,
        response: str = "constant",
        separate_trees: bool = False,
        sigma_prior_scale: float = 1.0,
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
        self.m = m
        self.alpha = alpha
        self.beta = beta
        self.response = response
        self.separate_trees = separate_trees
        self.sigma_prior_scale = sigma_prior_scale
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.target_accept = target_accept
        self.random_seed = random_seed
        self.sampler_kwargs = sampler_kwargs
        self.compute_convergence = compute_convergence
        self.progressbar = progressbar

    # BART is sampled natively (PGBART); the shared base still reads self.backend in
    # _sample, so provide a fixed value here for API compatibility.
    backend = "pymc"

    @property
    def _is_classifier(self) -> bool:
        return self.family == "bernoulli"

    @property
    def _y_numeric(self) -> bool:
        return not self._is_classifier

    def _check_family(self) -> None:
        if self.family not in self._allowed_families:
            raise ValueError(
                f"{type(self).__name__} does not support family={self.family!r}. "
                f"Allowed: {self._allowed_families}."
            )

    def fit(self, X, y=None):
        """Validate the family, then run the standard fit workflow."""
        self._check_family()
        return super().fit(X, y)

    # --- native sampling (PGBART + NUTS on any continuous parameters) --------------
    def _sample(self, model):
        import pymc as pm

        sample_kwargs = dict(
            draws=self.draws,
            tune=self.tune,
            chains=self.chains,
            target_accept=self.target_accept,
            random_seed=self.random_seed,
            progressbar=self.progressbar,
            idata_kwargs={"log_likelihood": True},
        )
        if self.sampler_kwargs:
            sample_kwargs.update(self.sampler_kwargs)
        with model:
            idata = pm.sample(**sample_kwargs)  # PyMC auto-assigns PGBART to the BART RV
            pm.sample_posterior_predictive(
                idata, extend_inferencedata=True, progressbar=False, random_seed=self.random_seed
            )
        return idata

    # --- model construction -------------------------------------------------------
    def _build_model(self, X, y):
        import pymc as pm
        import pymc_bart as pmb

        n_samples, n_features = X.shape  # BART is scale-invariant: no standardization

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
            mu = pmb.BART(
                "mu",
                X=X_data,
                Y=y_used,
                m=self.m,
                alpha=self.alpha,
                beta=self.beta,
                response=self.response,
                separate_trees=self.separate_trees,
            )
            if not self._is_classifier:
                if self.family in ("gaussian", "student_t"):
                    response = mu
                else:  # count families use a log link
                    response = pm.math.exp(mu)
                pm.Deterministic("mu_obs", response, dims="obs_id")
            add_likelihood(self.family, mu, y_used, "obs_id", sigma_scale=self.sigma_prior_scale)

        self._bart_rv_ = mu
        self._X_fit_ = np.asarray(X, dtype=float)
        self.n_trees_ = self.m
        return model

    def _extract_fitted(self) -> None:
        posterior = self.idata_.posterior
        # "alpha" here is the Negative-Binomial dispersion RV, not the tree-depth prior.
        for src_name, attr in (("sigma", "sigma_"), ("nu", "nu_"), ("alpha", "dispersion_")):
            if src_name in posterior:
                setattr(self, attr, float(posterior[src_name].mean()))

    # --- interpretability ---------------------------------------------------------
    def _resolve_feature_index(self, feature) -> int:
        if isinstance(feature, (int, np.integer)):
            if not 0 <= int(feature) < self.n_features_in_:
                raise ValueError(f"feature index {feature} out of range.")
            return int(feature)
        names = getattr(self, "feature_names_in_", None)
        if names is None:
            raise ValueError("Feature names unavailable; pass an integer feature index.")
        matches = np.where(names == feature)[0]
        if matches.size == 0:
            raise ValueError(f"Unknown feature name {feature!r}.")
        return int(matches[0])

    def variable_importance(self, X=None, *, method: str = "VI", samples: int = 50):
        """Estimate variable importance from the BART posterior (native ``pymc-bart``).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features), optional
            Covariate matrix; defaults to the training data.
        method : str, default="VI"
            Ranking method passed to ``pymc_bart.compute_variable_importance``.
        samples : int, default=50
            Number of posterior samples used for the importance estimate.

        Returns
        -------
        dict
            The native ``pymc-bart`` importance structure (keys are returned as-is).
        """
        check_is_fitted(self)
        import pymc_bart as pmb

        X = self._X_fit_ if X is None else np.asarray(X, dtype=float)
        return pmb.compute_variable_importance(
            self.idata_,
            self._bart_rv_,
            X,
            model=self.model_,
            method=method,
            samples=samples,
            random_seed=self.random_seed,
        )

    def _pdp_target(self) -> str:
        return "p" if self._is_classifier else "mu_obs"

    def partial_dependence(
        self, feature, X=None, *, grid_resolution: int = 20, hdi_prob: float = 0.94
    ):
        """Compute a 1-D partial-dependence curve for one feature.

        Uses the textbook definition: vary the target feature over a grid while holding
        the rest of each observation fixed, then average the model prediction over the
        dataset. Computed from the prediction path, so it is agnostic to ``pymc-bart``'s
        plotting internals.

        Parameters
        ----------
        feature : int or str
            Feature index, or name if the model was fit on a DataFrame.
        X : array-like of shape (n_samples, n_features), optional
            Reference set to average over; defaults to the training data.
        grid_resolution : int, default=20
            Number of grid points between the 5th and 95th percentiles of the feature.
        hdi_prob : float, default=0.94
            Mass of the returned highest-density interval.

        Returns
        -------
        dict
            ``{"grid": (g,), "mean": (g,), "hdi": (g, 2)}`` on the response scale.
        """
        check_is_fitted(self)
        j = self._resolve_feature_index(feature)
        ref = self._X_fit_ if X is None else validate_predict_data(self, X)
        col = ref[:, j]
        grid = np.linspace(np.percentile(col, 5), np.percentile(col, 95), grid_resolution)
        target = self._pdp_target()

        mean_curve = np.empty(grid.shape[0])
        hdi_curve = np.empty((grid.shape[0], 2))
        for i, value in enumerate(grid):
            X_grid = ref.copy()
            X_grid[:, j] = value
            draws = self._predict_latent(X_grid, [target])[target]  # (chain, draw, obs)
            per_draw = draws.mean(dim=draws.dims[-1])  # average over observations
            flat = per_draw.stack(sample=("chain", "draw")).values
            mean_curve[i] = float(flat.mean())
            hdi_curve[i] = hdi_1d(flat, hdi_prob=hdi_prob)
        return {"grid": grid, "mean": mean_curve, "hdi": hdi_curve}


class BayesianBARTRegressor(BayesianRegressorMixin, _BARTBase):
    """BART for continuous and count responses.

    Parameters
    ----------
    family : {"gaussian", "student_t", "poisson", "negativebinomial"}, default="gaussian"
        Observation family. Counts use a log link; continuous families an identity link.
    m : int, default=50
        Number of trees. More trees give a smoother fit at higher cost.
    alpha, beta : float, default=(0.95, 2.0)
        Tree-depth regularizing prior (deeper trees are penalized).
    response : {"constant", "linear", "mix"}, default="constant"
        Leaf-response type (``linear``/``mix`` are experimental in ``pymc-bart``).
    separate_trees : bool, default=False
        Fit independent tree ensembles (slower; can reduce predictive variance).
    sigma_prior_scale : float, default=1.0
        Scale of the ``HalfNormal`` residual-scale prior (continuous families).
    draws, tune, chains, target_accept, random_seed, sampler_kwargs, \
compute_convergence, progressbar
        Inference controls (BART always uses the native PGBART + NUTS sampler).

    Attributes
    ----------
    n_trees_ : int
        Number of trees in the ensemble.
    sigma_ / nu_ : float
        Family-specific auxiliary parameters when present.

    See the base class for the shared diagnostic attributes.
    """

    _allowed_families = _REGRESSION_FAMILIES

    def predict(self, X):
        """Return the posterior-mean response (expected value) at ``X``."""
        check_is_fitted(self)
        mu = self._predict_latent(X, ["mu_obs"])["mu_obs"]
        return np.asarray(mu.mean(dim=("chain", "draw")).values)


class BayesianBARTClassifier(BayesianClassifierMixin, _BARTBase):
    """BART for binary classification (Bernoulli likelihood, logit link).

    ``predict_proba`` averages the latent class probability ``p`` rather than
    posterior-predictive label frequencies.

    Attributes
    ----------
    classes_ : np.ndarray of shape (2,)
        Class labels in probability-column order.
    n_trees_ : int
        Number of trees in the ensemble.
    """

    _allowed_families = ("bernoulli",)

    def __init__(
        self,
        *,
        m: int = 50,
        alpha: float = 0.95,
        beta: float = 2.0,
        response: str = "constant",
        separate_trees: bool = False,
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
            m=m,
            alpha=alpha,
            beta=beta,
            response=response,
            separate_trees=separate_trees,
            sigma_prior_scale=1.0,  # unused by the Bernoulli family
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
        """Return class probabilities by averaging the latent probability ``p``."""
        check_is_fitted(self)
        p_draws = self._predict_latent(X, ["p"])["p"]  # (chain, draw, n_samples)
        p1 = np.asarray(p_draws.mean(dim=("chain", "draw")).values)
        return np.column_stack([1.0 - p1, p1])
