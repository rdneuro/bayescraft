"""GLM observation-model families for :mod:`bayescraft.linear`.

Each family bundles three things: a canonical link, a target-domain validator (pure numpy,
so it runs without PyMC), and a likelihood constructor that attaches the observed random
variable to the active PyMC model. Keeping these together makes the set of supported
families explicit and easy to extend.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "SUPPORTED_FAMILIES",
    "CONTINUOUS_FAMILIES",
    "COUNT_FAMILIES",
    "BINARY_FAMILIES",
    "DEFAULT_LINKS",
    "validate_family",
    "validate_targets",
    "add_likelihood",
]

SUPPORTED_FAMILIES: tuple[str, ...] = (
    "gaussian",
    "student_t",
    "poisson",
    "negativebinomial",
    "bernoulli",
)
CONTINUOUS_FAMILIES = frozenset({"gaussian", "student_t"})
COUNT_FAMILIES = frozenset({"poisson", "negativebinomial"})
BINARY_FAMILIES = frozenset({"bernoulli"})

DEFAULT_LINKS: dict[str, str] = {
    "gaussian": "identity",
    "student_t": "identity",
    "poisson": "log",
    "negativebinomial": "log",
    "bernoulli": "logit",
}


def validate_family(family: str) -> None:
    """Raise ``ValueError`` if ``family`` is not supported."""
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(
            f"Unknown family {family!r}. Supported families: {SUPPORTED_FAMILIES}."
        )


def validate_targets(family: str, y: np.ndarray) -> None:
    """Validate that targets fall in the family's support (numpy-only, no PyMC).

    Parameters
    ----------
    family : str
        One of :data:`SUPPORTED_FAMILIES` (except ``"bernoulli"``, whose labels are
        integer-encoded upstream and so are not checked here).
    y : np.ndarray
        Target values.

    Raises
    ------
    ValueError
        If the targets violate the family's domain (e.g. negative or non-integer counts,
        non-finite continuous responses).
    """
    y = np.asarray(y)
    if family in COUNT_FAMILIES:
        if np.any(y < 0) or not np.allclose(y, np.round(y)):
            raise ValueError(
                f"family={family!r} requires non-negative integer counts; "
                f"got values outside that domain."
            )
    elif family in CONTINUOUS_FAMILIES:
        if not np.all(np.isfinite(y)):
            raise ValueError(f"family={family!r} requires finite continuous targets.")


def add_likelihood(family: str, eta, y, obs_dim: str, *, sigma_scale: float = 1.0):
    """Attach the observed random variable for ``family`` to the active PyMC model.

    Must be called inside a ``with pm.Model():`` context. For ``bernoulli`` it also
    registers a deterministic class probability ``"p"`` so classifiers can average the
    latent probability instead of sampled labels.

    Parameters
    ----------
    family : str
        Observation family.
    eta : pytensor tensor
        The linear predictor on the link scale, with dimension ``obs_dim``.
    y : np.ndarray
        Observed targets (integer-encoded for ``bernoulli``).
    obs_dim : str
        Name of the observation coordinate/dimension.
    sigma_scale : float, default=1.0
        Scale of the ``HalfNormal`` prior on the residual scale (continuous families).

    Returns
    -------
    pymc random variable
        The observed variable, named ``"y_obs"``.
    """
    import pymc as pm

    if family == "gaussian":
        sigma = pm.HalfNormal("sigma", sigma=sigma_scale)
        return pm.Normal("y_obs", mu=eta, sigma=sigma, observed=y, dims=obs_dim)

    if family == "student_t":
        sigma = pm.HalfNormal("sigma", sigma=sigma_scale)
        nu = pm.Gamma("nu", alpha=2.0, beta=0.1)  # weakly informative, mean ~20
        return pm.StudentT("y_obs", nu=nu, mu=eta, sigma=sigma, observed=y, dims=obs_dim)

    if family == "poisson":
        mu = pm.math.exp(eta)
        return pm.Poisson("y_obs", mu=mu, observed=y, dims=obs_dim)

    if family == "negativebinomial":
        alpha = pm.Gamma("alpha", alpha=2.0, beta=0.1)  # dispersion; larger => less overdispersion
        mu = pm.math.exp(eta)
        return pm.NegativeBinomial("y_obs", mu=mu, alpha=alpha, observed=y, dims=obs_dim)

    if family == "bernoulli":
        pm.Deterministic("p", pm.math.sigmoid(eta), dims=obs_dim)
        return pm.Bernoulli("y_obs", logit_p=eta, observed=y, dims=obs_dim)

    raise ValueError(f"Unknown family {family!r}.")
