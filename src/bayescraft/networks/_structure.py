"""Validators and name registries for the Bayesian-network family.

These are pure (no pgmpy) so estimator configuration can be validated -- and unit-tested --
before any heavy import. The scoring-method strings match pgmpy 1.0's API.
"""
from __future__ import annotations

__all__ = [
    "STRUCTURE_LEARNERS",
    "PARAMETER_ESTIMATORS",
    "DISCRETE_SCORES",
    "CONTINUOUS_SCORES",
    "MIXED_SCORES",
    "ALL_SCORES",
    "validate_structure_learner",
    "validate_parameter_estimator",
    "validate_scoring_method",
]

STRUCTURE_LEARNERS: tuple[str, ...] = ("hillclimb", "pc", "ges")
PARAMETER_ESTIMATORS: tuple[str, ...] = ("mle", "bayesian")

# pgmpy 1.0 scoring-method identifiers, by data type
DISCRETE_SCORES: tuple[str, ...] = ("bic-d", "aic-d", "k2", "bdeu", "bds")
CONTINUOUS_SCORES: tuple[str, ...] = ("ll-g", "aic-g", "bic-g")
MIXED_SCORES: tuple[str, ...] = ("aic-cg", "bic-cg")
ALL_SCORES: tuple[str, ...] = DISCRETE_SCORES + CONTINUOUS_SCORES + MIXED_SCORES


def validate_structure_learner(name: str) -> None:
    """Raise ``ValueError`` if ``name`` is not a supported structure learner."""
    if name not in STRUCTURE_LEARNERS:
        raise ValueError(
            f"Unknown structure_learner {name!r}. Supported: {STRUCTURE_LEARNERS}."
        )


def validate_parameter_estimator(name: str) -> None:
    """Raise ``ValueError`` if ``name`` is not a supported parameter estimator."""
    if name not in PARAMETER_ESTIMATORS:
        raise ValueError(
            f"Unknown parameter_estimator {name!r}. Supported: {PARAMETER_ESTIMATORS}."
        )


def validate_scoring_method(name: str) -> None:
    """Raise ``ValueError`` if ``name`` is not a recognized pgmpy scoring method."""
    if name not in ALL_SCORES:
        raise ValueError(
            f"Unknown scoring_method {name!r}. Supported: {ALL_SCORES}."
        )
