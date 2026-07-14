"""Package-wide default settings and diagnostic thresholds.

Centralizing these constants keeps estimator ``__init__`` signatures in sync: every
estimator references the same default value, so changing a default here changes it
everywhere. The convergence thresholds encode the project's non-negotiable quality gate
used to populate the ``converged_`` fitted attribute.
"""
from __future__ import annotations

# --- default sampling controls (shared across the PyMC estimator family) ----------
DEFAULT_DRAWS: int = 1000
DEFAULT_TUNE: int = 1000
DEFAULT_CHAINS: int = 4
DEFAULT_TARGET_ACCEPT: float = 0.9
DEFAULT_BACKEND: str = "auto"
DEFAULT_PRIORS: str = "auto"

# --- convergence gate (drives ``converged_``) -------------------------------------
# A fit is considered converged only if ALL of these hold.
RHAT_THRESHOLD: float = 1.01          # max split-R-hat must be below this
ESS_THRESHOLD: float = 400.0          # min bulk/tail ESS must be at or above this
MAX_DIVERGENCES: int = 0              # number of divergent transitions tolerated

# --- PSIS-LOO Pareto-k interpretation bands ---------------------------------------
PARETO_K_GOOD: float = 0.5            # k below this: reliable
PARETO_K_OK: float = 0.7             # k in [good, ok]: borderline; above ok: unreliable

# --- inference backends recognized by the PyMC family -----------------------------
# These map directly onto PyMC's ``nuts_sampler`` argument (plus "auto").
VALID_BACKENDS: tuple[str, ...] = ("auto", "pymc", "nutpie", "numpyro", "blackjax")

# Preference order used when backend="auto" (first importable wins; "pymc" is the
# always-available fallback and is therefore not listed here).
AUTO_BACKEND_PREFERENCE: tuple[str, ...] = ("nutpie", "numpyro")
