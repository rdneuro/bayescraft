"""Prior elicitation via PreliZ.

Turn domain knowledge -- an interval that should hold most of the mass, or a set of
quartiles -- into a concrete probability distribution. These are thin wrappers over
PreliZ's ``maxent`` and ``quartile`` algorithms that return a small, self-describing
result. Distribution summaries are computed by sampling, which is robust across PreliZ
versions rather than depending on internal attribute names.

The elicited standard deviation is directly usable as a prior *scale* for the library's
estimators (e.g. ``coef_prior_scale``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["ElicitedPrior", "elicit_maxent", "elicit_quartiles"]

_SUMMARY_QUANTILES = (0.03, 0.5, 0.97)
_SUMMARY_SAMPLES = 4000


@dataclass
class ElicitedPrior:
    """An elicited prior distribution and a concise summary of it.

    Attributes
    ----------
    distribution : str
        Name of the PreliZ distribution (e.g. ``"Normal"``).
    params : dict
        Fitted distribution parameters (best-effort extraction).
    mean : float
        Sample mean of the distribution.
    std : float
        Sample standard deviation -- usable as a prior scale.
    quantiles : dict
        Selected quantiles of the distribution.
    dist : object
        The underlying PreliZ distribution object (for plotting or ``.rvs``).
    """

    distribution: str
    params: dict
    mean: float
    std: float
    quantiles: dict
    dist: object = field(default=None, repr=False)

    def sample(self, size: int = 1000, random_state=0) -> np.ndarray:
        """Draw samples from the elicited distribution."""
        return _rvs(self.dist, size, random_state)


def _make_dist(pz, distribution, fixed_params):
    """Resolve a distribution name (or pass through a PreliZ distribution instance)."""
    if isinstance(distribution, str):
        cls = getattr(pz, distribution, None)
        if cls is None:
            raise ValueError(f"Unknown PreliZ distribution {distribution!r}.")
        return cls(**(fixed_params or {}))
    return distribution


def _extract_params(pz_dist) -> dict:
    """Best-effort extraction of a PreliZ distribution's parameters as a dict."""
    params_dict = getattr(pz_dist, "params_dict", None)
    if isinstance(params_dict, dict):
        return dict(params_dict)
    names = getattr(pz_dist, "param_names", None)
    values = getattr(pz_dist, "params", None)
    if names is not None and values is not None:
        try:
            return dict(zip(names, values, strict=False))
        except TypeError:
            pass
    return {}


def _rvs(pz_dist, size, random_state) -> np.ndarray:
    try:
        return np.asarray(pz_dist.rvs(size, random_state=random_state), dtype=float)
    except TypeError:
        return np.asarray(pz_dist.rvs(size), dtype=float)


def _summarize(pz_dist, random_seed) -> dict:
    samples = _rvs(pz_dist, _SUMMARY_SAMPLES, random_seed)
    return {
        "mean": float(np.mean(samples)),
        "std": float(np.std(samples)),
        "quantiles": {q: float(np.quantile(samples, q)) for q in _SUMMARY_QUANTILES},
    }


def _elicited(pz_dist, random_seed) -> ElicitedPrior:
    summary = _summarize(pz_dist, random_seed)
    return ElicitedPrior(
        distribution=type(pz_dist).__name__,
        params=_extract_params(pz_dist),
        dist=pz_dist,
        **summary,
    )


def elicit_maxent(
    distribution, lower, upper, mass: float = 0.94, *, fixed_params=None, random_seed: int = 0
) -> ElicitedPrior:
    """Find the maximum-entropy distribution with ``mass`` between ``lower`` and ``upper``.

    Parameters
    ----------
    distribution : str or PreliZ distribution
        Distribution family, by name (``"Normal"``, ``"Gamma"``, ...) or as an instance.
    lower, upper : float
        Interval bounds.
    mass : float, default=0.94
        Probability mass to place within the interval.
    fixed_params : dict, optional
        Parameters to fix (e.g. ``{"mu": 4}`` to also constrain the mean).
    random_seed : int, default=0
        Seed for the summary sampling.

    Returns
    -------
    ElicitedPrior
    """
    import preliz as pz

    dist = _make_dist(pz, distribution, fixed_params)
    pz.maxent(dist, lower, upper, mass, plot=False)
    return _elicited(dist, random_seed)


def elicit_quartiles(
    distribution, q1, q2, q3, *, fixed_params=None, random_seed: int = 0
) -> ElicitedPrior:
    """Find the distribution whose quartiles match ``q1`` (25%), ``q2`` (50%), ``q3`` (75%).

    Parameters
    ----------
    distribution : str or PreliZ distribution
        Distribution family, by name or as an instance.
    q1, q2, q3 : float
        The first quartile, median, and third quartile.
    fixed_params : dict, optional
        Parameters to fix.
    random_seed : int, default=0

    Returns
    -------
    ElicitedPrior
    """
    import preliz as pz

    dist = _make_dist(pz, distribution, fixed_params)
    pz.quartile(dist, q1, q2, q3, plot=False)
    return _elicited(dist, random_seed)
