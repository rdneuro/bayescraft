"""Custom exceptions and warnings for bayescraft.

``NotFittedError`` is re-exported from scikit-learn so that downstream code can catch a
single, familiar exception type regardless of whether it originates here or in sklearn's
own validation utilities.
"""
from __future__ import annotations

from sklearn.exceptions import NotFittedError  # re-exported for convenience

__all__ = [
    "NotFittedError",
    "BayescraftWarning",
    "ConvergenceWarning",
    "BackendNotAvailableError",
    "PriorSpecificationError",
]


class BayescraftWarning(UserWarning):
    """Base class for all warnings emitted by bayescraft."""


class ConvergenceWarning(BayescraftWarning):
    """Raised (as a warning) when a fitted model fails its convergence gate.

    The fit still completes and all attributes are populated; this warning signals that
    ``converged_`` is ``False`` and that the posterior should not be trusted until the
    underlying issue (divergences, low ESS, high R-hat) is resolved.
    """


class BackendNotAvailableError(RuntimeError):
    """Raised when a specific inference backend is requested but not importable."""


class PriorSpecificationError(ValueError):
    """Raised when a user-supplied prior specification is malformed or inconsistent."""
