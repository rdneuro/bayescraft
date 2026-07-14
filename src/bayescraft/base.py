"""Core estimator machinery for the PyMC-based family.

This module defines :class:`BayesianEstimator`, the abstract base that gives every
continuous-family model its sklearn-compatible surface (``fit``/``predict`` and rich
underscore attributes) while centralizing the tedious-but-essential parts of the Bayesian
workflow: backend-agnostic sampling, an automatic convergence gate, in-sample posterior
predictive draws, and prediction on new data.

Concrete estimators implement a single method, :meth:`BayesianEstimator._build_model`,
subject to a small contract (see its docstring). Everything else is inherited.

Heavy dependencies (PyMC, ArviZ) are imported lazily inside methods so that importing this
module only requires numpy and scikit-learn.
"""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from . import diagnostics
from ._validation import validate_fit_data, validate_predict_data
from .backends import resolve_nuts_sampler
from .exceptions import ConvergenceWarning

__all__ = [
    "BayesianEstimator",
    "BayesianRegressorMixin",
    "BayesianClassifierMixin",
]


class BayesianEstimator(BaseEstimator, ABC):
    """Abstract base for PyMC-backed, sklearn-style Bayesian estimators.

    Subclasses must implement :meth:`_build_model`. The contract is:

    1. Register the design matrix as *mutable* data named ``self._data_container_name``
       via ``pm.Data(...)``, so predictions on new data work through ``pm.set_data``.
    2. Give the observed random variable the name ``self._outcome_name``.
    3. Tie the observation-level dimension to the coordinate ``self._obs_dim_name`` so the
       number of observations can change at prediction time.

    Subclasses may override :meth:`_extract_fitted` to expose model-specific attributes
    (e.g. ``coef_``) after sampling.

    Notes
    -----
    Following the scikit-learn convention, subclass ``__init__`` methods must list *all*
    parameters explicitly (common sampling controls plus model-specific ones) and store
    each unchanged as an attribute of the same name. This is what makes ``get_params``,
    ``set_params``, and ``sklearn.base.clone`` work. Reference the defaults in
    :mod:`bayescraft.config` to keep signatures in sync.

    Attributes
    ----------
    idata_ : arviz.InferenceData
        Full posterior, sample statistics, log-likelihood, and posterior predictive.
    model_ : pymc.Model
        The built model (retained to enable prediction on new data).
    summary_ : pandas.DataFrame
        ``az.summary`` table for the posterior.
    rhat_ : float
        Maximum split-R-hat across parameters.
    ess_ : float
        Minimum bulk effective sample size across parameters.
    n_divergences_ : int
        Number of divergent transitions.
    converged_ : bool
        Whether the fit passed every convergence gate in :mod:`bayescraft.config`.
    convergence_report_ : bayescraft.diagnostics.ConvergenceReport
        Structured convergence diagnostics.
    loo_ : arviz.ELPDData or None
        PSIS-LOO estimate, or ``None`` if it could not be computed.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : np.ndarray of shape (n_features_in_,), optional
        Feature names, set only if ``X`` was a DataFrame at fit time.
    """

    # --- contract names (subclasses may override) ---------------------------------
    _outcome_name: str = "y_obs"
    _data_container_name: str = "X_data"
    _obs_dim_name: str = "obs_id"

    # whether y is required by fit (False for purely unsupervised models)
    _requires_y: bool = True
    # whether y must be numeric (False for classifiers accepting label arrays)
    _y_numeric: bool = True
    # whether the generic SBC path applies (False for non-standard fit signatures)
    _supports_sbc: bool = True

    # ------------------------------------------------------------------ build hook
    @abstractmethod
    def _build_model(self, X, y):
        """Construct and return the ``pm.Model`` for validated ``(X, y)``.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Validated, float64 design matrix.
        y : np.ndarray of shape (n_samples,) or None
            Validated targets (``None`` for unsupervised models).

        Returns
        -------
        pymc.Model
            A model satisfying the contract described in the class docstring.
        """
        raise NotImplementedError

    def _extract_fitted(self) -> None:
        """Hook to set model-specific fitted attributes after sampling. Optional."""
        return None

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        """Build the model, sample the posterior, and run the convergence gate.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,), optional
            Required unless the estimator is unsupervised.

        Returns
        -------
        self : object
            The fitted estimator.
        """
        if self._requires_y and y is None:
            raise ValueError(
                f"{type(self).__name__} requires y; got y=None."
            )
        if y is None:
            X = self._validate_design_matrix(X)
            y_arr = None
        else:
            X, y_arr = validate_fit_data(self, X, y, y_numeric=self._y_numeric)

        model = self._build_model(X, y_arr)
        self.model_ = model
        self.idata_ = self._sample(model)
        self._run_diagnostics()
        self._extract_fitted()
        return self

    def _validate_design_matrix(self, X) -> np.ndarray:
        """Validate ``X`` for unsupervised fit, setting ``n_features_in_``."""
        from sklearn.utils.validation import check_array

        feature_names = getattr(X, "columns", None)
        X = check_array(X, dtype=np.float64, ensure_2d=True, allow_nd=False)
        self.n_features_in_ = X.shape[1]
        if feature_names is not None:
            self.feature_names_in_ = np.asarray(feature_names, dtype=object)
        return X

    # ------------------------------------------------------------------ sampling
    def _sample(self, model):
        """Sample the posterior with the resolved backend and add posterior predictive."""
        import pymc as pm

        nuts_sampler = resolve_nuts_sampler(self.backend)
        sample_kwargs = dict(
            draws=self.draws,
            tune=self.tune,
            chains=self.chains,
            target_accept=self.target_accept,
            random_seed=self.random_seed,
            progressbar=self.progressbar,
            nuts_sampler=nuts_sampler,
            idata_kwargs={"log_likelihood": True},
        )
        if getattr(self, "sampler_kwargs", None):
            sample_kwargs.update(self.sampler_kwargs)

        with model:
            idata = pm.sample(**sample_kwargs)
            pm.sample_posterior_predictive(
                idata,
                extend_inferencedata=True,
                progressbar=False,
                random_seed=self.random_seed,
            )
        return idata

    # ------------------------------------------------------------------ diagnostics
    def _run_diagnostics(self) -> None:
        """Populate diagnostic attributes and warn if the convergence gate fails."""
        if not getattr(self, "compute_convergence", True):
            return
        report = diagnostics.convergence_report(self.idata_)
        self.convergence_report_ = report
        self.rhat_ = report.max_rhat
        self.ess_ = report.min_ess_bulk
        self.n_divergences_ = report.n_divergences
        self.converged_ = report.converged
        self.summary_ = diagnostics.summarize(self.idata_)
        self.loo_ = diagnostics.compute_loo(self.idata_)

        if not report.converged:
            warnings.warn(
                f"{type(self).__name__} did not pass the convergence gate "
                f"({report!r}). Treat the posterior as unreliable until resolved: "
                f"raise target_accept, reparameterize, or draw more samples.",
                ConvergenceWarning,
                stacklevel=2,
            )

    # ------------------------------------------------------------------ prediction
    def _predict_latent(self, X, var_names):
        """Sample the posterior predictive of arbitrary variables on new ``X``.

        This is the shared out-of-sample plumbing: it validates ``X``, swaps in the new
        design matrix, updates the observation coordinate, and draws from the requested
        variables' predictive distribution. Estimators use it both for the outcome and
        for latent quantities (e.g. a class probability ``"p"``).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        var_names : sequence of str
            Names of the model variables to sample predictively.

        Returns
        -------
        xarray.Dataset
            The ``predictions`` group, containing one DataArray per requested variable.
        """
        X = validate_predict_data(self, X)  # checks fitted state before heavy imports
        import pymc as pm

        with self.model_:
            pm.set_data(
                {self._data_container_name: X},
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

    def _posterior_predict(self, X):
        """Return posterior-predictive draws of the outcome for new ``X``.

        Returns
        -------
        xarray.DataArray of shape (chain, draw, n_samples)
            Predictive draws of the observed variable on the new data.
        """
        return self._predict_latent(X, [self._outcome_name])[self._outcome_name]

    def predict_dist(self, X):
        """Return the full posterior predictive distribution for new ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        xarray.DataArray of shape (chain, draw, n_samples)
            Predictive draws; summarize with ``.mean(("chain", "draw"))`` or
            ``arviz.hdi`` as needed.
        """
        return self._posterior_predict(X)

    def posterior_predictive(self):
        """Return the in-sample posterior predictive draws stored at fit time."""
        check_is_fitted(self)
        return self.idata_.posterior_predictive[self._outcome_name]

    def prior_predictive(self, X, y=None, samples: int = 500):
        """Draw from the prior predictive distribution (a prior check, pre-inference).

        Builds the model for ``(X, y)`` and samples the prior predictive without running
        MCMC. Use this to verify that the priors imply plausible data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like, optional
            Only its shape/dtype is used to wire the observed node; values are ignored.
        samples : int, default=500
            Number of prior predictive draws.

        Returns
        -------
        arviz.InferenceData
            With a ``prior`` and ``prior_predictive`` group.
        """
        import pymc as pm

        if y is None and self._requires_y:
            X_arr = self._validate_design_matrix(X)
            y_arr = None
        elif y is None:
            X_arr = self._validate_design_matrix(X)
            y_arr = None
        else:
            X_arr, y_arr = validate_fit_data(self, X, y, y_numeric=self._y_numeric)

        model = self._build_model(X_arr, y_arr)
        with model:
            idata = pm.sample_prior_predictive(samples=samples, random_seed=self.random_seed)
        return idata

    # ------------------------------------------------------------------ utilities
    def summary(self):
        """Return the posterior summary table (mean, sd, HDI, ESS, R-hat)."""
        check_is_fitted(self)
        return self.summary_

    # ------------------------------------------------------------------ rigor toolkit
    def calibrate(
        self, X, *, n_simulations: int = 100, var_names=None, random_seed=None, **fit_kwargs
    ):
        """Run simulation-based calibration (SBC) for this estimator's configuration.

        Draws parameters from the prior, simulates data, refits clones of this estimator,
        and checks that the true parameters' ranks among the posterior draws are uniform.
        Does not require ``self`` to be fitted (it is used as a template).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        n_simulations : int, default=100
        var_names : list of str, optional
            Parameters to check; defaults to the model's free parameters.
        random_seed : int, optional
        **fit_kwargs
            Extra arguments forwarded to each refit's ``fit``.

        Returns
        -------
        bayescraft.diagnostics.SBCResult
        """
        return diagnostics.simulation_based_calibration(
            self,
            X,
            n_simulations=n_simulations,
            var_names=var_names,
            random_seed=random_seed,
            fit_kwargs=fit_kwargs or None,
        )

    def loo_report(self):
        """Return an actionable PSIS-LOO Pareto-k summary for the fitted model."""
        check_is_fitted(self)
        return diagnostics.pareto_k_summary(self)

    def ppc_pvalue(self, y, statistic="mean"):
        """Return a posterior-predictive Bayesian p-value for a test statistic."""
        check_is_fitted(self)
        return diagnostics.bayesian_p_value(self, y, statistic=statistic)


class BayesianRegressorMixin(RegressorMixin):
    """Mixin adding a point ``predict`` (posterior-predictive mean) for regressors."""

    def predict(self, X):
        """Return the posterior-predictive mean for new ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        draws = self._posterior_predict(X)  # (chain, draw, n_samples)
        return np.asarray(draws.mean(dim=("chain", "draw")).values)


class BayesianClassifierMixin(ClassifierMixin):
    """Mixin adding ``predict``/``predict_proba`` for classifiers.

    The default implementation estimates class probabilities from the frequency of the
    posterior-predictive label draws. Concrete classifiers that expose a latent class
    probability are encouraged to override :meth:`predict_proba` to average that latent
    quantity instead, which is smoother and lower-variance.
    """

    def predict_proba(self, X):
        """Estimate class probabilities from posterior-predictive label frequencies.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
        """
        check_is_fitted(self)
        draws = self._posterior_predict(X)  # (chain, draw, n_samples) integer labels
        arr = np.asarray(draws.values).reshape(-1, draws.shape[-1])  # (n_draws, n_samples)
        classes = np.asarray(self.classes_)
        n_samples = arr.shape[1]
        proba = np.zeros((n_samples, classes.shape[0]), dtype=float)
        for k in range(classes.shape[0]):
            proba[:, k] = (arr == k).mean(axis=0)
        # guard against all-zero rows from unseen label indices
        row_sums = proba.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return proba / row_sums

    def predict(self, X):
        """Return the most probable class label for new ``X``.

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        proba = self.predict_proba(X)
        indices = proba.argmax(axis=1)
        return np.asarray(self.classes_)[indices]
