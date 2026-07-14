"""Simulation-Based Calibration (SBC): the "am I doing this right?" check.

SBC exploits a self-consistency property of Bayesian inference: if a parameter is drawn
from the prior, data are simulated from it, and the model is refit, then the rank of the
true parameter among the posterior draws is uniformly distributed over many repetitions.
Departures from uniformity diagnose miscalibration (a ``U`` shape means the posterior is
too narrow; a ``n`` shape too wide; a slope means bias).

This module provides pure, unit-testable helpers (rank computation and a uniformity test)
plus the full refit loop, which fits many clones of an estimator on prior-simulated data.
The loop needs PyMC; the helpers do not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "SBCResult",
    "simulation_based_calibration",
    "compute_ranks",
    "rank_uniformity_pvalue",
]


def compute_ranks(true_value, posterior_draws) -> np.ndarray:
    """Rank of the true value among posterior draws, componentwise.

    Parameters
    ----------
    true_value : np.ndarray of shape (*param_shape,)
        The prior-drawn ground-truth parameter value.
    posterior_draws : np.ndarray of shape (n_draws, *param_shape)
        Posterior draws from refitting on the simulated data.

    Returns
    -------
    np.ndarray of shape (*param_shape,), dtype int
        For each component, the number of posterior draws strictly below the truth
        (an integer in ``[0, n_draws]``).
    """
    posterior_draws = np.asarray(posterior_draws)
    true_value = np.asarray(true_value)
    return (posterior_draws < true_value).sum(axis=0).astype(int)


def rank_uniformity_pvalue(ranks, n_draws: int, n_bins: int = 20) -> float:
    """Chi-square goodness-of-fit p-value for rank uniformity.

    Parameters
    ----------
    ranks : array-like
        Ranks in ``[0, n_draws]`` (flattened across components and simulations).
    n_draws : int
        Maximum possible rank (number of posterior draws).
    n_bins : int, default=20
        Number of histogram bins.

    Returns
    -------
    float
        The p-value; small values indicate miscalibration. Returns ``nan`` if there are
        too few samples to test.
    """
    from scipy import stats

    ranks = np.asarray(ranks, dtype=float).ravel()
    n = ranks.size
    if n < n_bins:
        return float("nan")
    # normalize ranks to [0, 1) and bin
    normalized = np.clip(ranks / (n_draws + 1), 0.0, 1.0 - 1e-12)
    counts, _ = np.histogram(normalized, bins=n_bins, range=(0.0, 1.0))
    expected = n / n_bins
    chi2_stat = float(((counts - expected) ** 2 / expected).sum())
    return float(stats.chi2.sf(chi2_stat, df=n_bins - 1))


@dataclass
class SBCResult:
    """Result of a simulation-based calibration run.

    Attributes
    ----------
    ranks : dict[str, np.ndarray]
        Per-parameter rank arrays of shape ``(n_valid, *param_shape)``.
    n_posterior_draws : int
        Number of posterior draws used per refit (the maximum rank).
    n_simulations : int
        Number of simulations requested.
    n_valid : int
        Number of simulations that fit successfully.
    uniformity : dict[str, float]
        Per-parameter chi-square uniformity p-value (flattened over components).
    """

    ranks: dict
    n_posterior_draws: int
    n_simulations: int
    n_valid: int
    uniformity: dict

    def summary(self) -> str:
        lines = [
            f"SBC: {self.n_valid}/{self.n_simulations} valid fits, "
            f"L={self.n_posterior_draws} draws/refit"
        ]
        for name, pvalue in self.uniformity.items():
            verdict = "ok" if (np.isnan(pvalue) or pvalue > 0.05) else "MISCALIBRATED"
            lines.append(f"  {name}: uniformity p={pvalue:.3f} [{verdict}]")
        return "\n".join(lines)


def _placeholder_y(estimator, n_samples: int) -> np.ndarray:
    """A dummy target only used to wire the observed node's shape when building the model."""
    if getattr(estimator, "_is_classifier", False):
        return (np.arange(n_samples) % 2).astype("int64")  # ensure two classes
    return np.zeros(n_samples, dtype=float)


def _default_var_names(model, prior_group, max_size: int = 100) -> list[str]:
    """Free model parameters present in the prior group, excluding very large ones."""
    names = []
    for rv in model.free_RVs:
        name = rv.name
        if name not in prior_group:
            continue
        if int(np.prod(prior_group[name].shape[2:])) > max_size:  # skip high-dim latents
            continue
        names.append(name)
    return names


def simulation_based_calibration(
    estimator,
    X,
    *,
    n_simulations: int = 100,
    var_names=None,
    random_seed: int | None = None,
    fit_kwargs: dict | None = None,
) -> SBCResult:
    """Run simulation-based calibration for a fitted-or-unfitted estimator template.

    Parameters
    ----------
    estimator : BayesianEstimator
        The estimator whose calibration is being checked; it is cloned for each refit, so
        its own state is left untouched.
    X : array-like of shape (n_samples, n_features)
        Design matrix reused across all simulations.
    n_simulations : int, default=100
        Number of prior draws / refits.
    var_names : list of str, optional
        Parameters to check. Defaults to the model's free parameters (excluding very
        high-dimensional latents).
    random_seed : int, optional
        Seed for the prior draws.
    fit_kwargs : dict, optional
        Extra keyword arguments forwarded to each refit's ``fit`` (e.g. grouping info).

    Returns
    -------
    SBCResult
    """
    if not getattr(estimator, "_supports_sbc", True):
        raise NotImplementedError(
            f"{type(estimator).__name__} does not support calibrate()/SBC through this "
            f"generic path (its fit signature is non-standard)."
        )

    import pymc as pm
    from sklearn.base import clone

    X = np.asarray(X, dtype=float)
    fit_kwargs = dict(fit_kwargs or {})
    n_samples = X.shape[0]

    # 1) build the model once to sample prior + prior predictive and read parameter names
    template = clone(estimator)
    y_placeholder = _placeholder_y(estimator, n_samples)
    model = template._build_model(X, y_placeholder)
    with model:
        prior_idata = pm.sample_prior_predictive(samples=n_simulations, random_seed=random_seed)
    prior = prior_idata.prior
    prior_pred = prior_idata.prior_predictive
    outcome = estimator._outcome_name

    if var_names is None:
        var_names = _default_var_names(model, prior)
    if not var_names:
        raise ValueError("No parameters selected for SBC; pass var_names explicitly.")

    y_sim = np.asarray(prior_pred[outcome].values)[0]  # (n_simulations, n_obs)

    rank_lists: dict[str, list] = {name: [] for name in var_names}
    n_valid = 0
    n_draws = None
    for i in range(n_simulations):
        est_i = clone(estimator)
        est_i.set_params(compute_convergence=False, progressbar=False)
        try:
            est_i.fit(X, y_sim[i], **fit_kwargs)
        except Exception:  # noqa: BLE001 - a bad simulated dataset should not abort SBC
            continue
        posterior = est_i.idata_.posterior
        for name in var_names:
            true_value = np.asarray(prior[name].values)[0, i]  # (*param_shape,)
            draws = (
                posterior[name]
                .stack(sample=("chain", "draw"))
                .transpose("sample", ...)
                .values
            )  # (n_draws, *param_shape)
            n_draws = draws.shape[0]
            rank_lists[name].append(compute_ranks(true_value, draws))
        n_valid += 1

    ranks = {name: np.asarray(values) for name, values in rank_lists.items()}
    uniformity = {
        name: rank_uniformity_pvalue(ranks[name], n_draws if n_draws else 1)
        for name in var_names
    }
    return SBCResult(
        ranks=ranks,
        n_posterior_draws=int(n_draws) if n_draws else 0,
        n_simulations=n_simulations,
        n_valid=n_valid,
        uniformity=uniformity,
    )
