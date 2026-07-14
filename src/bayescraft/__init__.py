"""bayescraft: an sklearn-style API over the modern Bayesian workflow.

bayescraft wraps PyMC (and, for the discrete-graph family, pgmpy) behind scikit-learn's
estimator conventions: build a model, call ``.fit(X, y)``, and read the results off rich
attributes ending in an underscore (``.idata_``, ``.coef_``, ``.rhat_``, ``.converged_``,
``.loo_``, ...). Coherent defaults work out of the box; explicit escape hatches let power
users override priors, backends, and sampler settings.

This is the foundation layer. Concrete model families (``linear``, ``hierarchical``,
``gp``, ``timeseries``, ``trees``, ``mixture``, ``networks``, ``selection``, ``priors``,
``diagnostics``, ``ensemble``, ``amortized``) are added as installments and imported from
their submodules.
"""
from __future__ import annotations

from .amortized import AmortizedPosterior, box_uniform
from .backends import is_backend_available, resolve_nuts_sampler
from .base import (
    BayesianClassifierMixin,
    BayesianEstimator,
    BayesianRegressorMixin,
)
from .diagnostics import (
    ConvergenceReport,
    SBCResult,
    bayesian_p_value,
    compare,
    compute_loo,
    compute_waic,
    convergence_report,
    pareto_k_summary,
    simulation_based_calibration,
    summarize,
)
from .ensemble import StackingEnsemble
from .exceptions import (
    BackendNotAvailableError,
    BayescraftWarning,
    ConvergenceWarning,
    NotFittedError,
    PriorSpecificationError,
)
from .gp import BayesianGPRegression, BayesianHSGPRegression
from .hierarchical import BayesianHierarchicalRegression
from .linear import (
    BayesianGLM,
    BayesianLinearRegression,
    BayesianLogisticRegression,
    BayesianNegativeBinomialRegression,
    BayesianPoissonRegression,
    BayesianRobustRegression,
)
from .mixture import BayesianDirichletProcessMixture, BayesianGaussianMixture
from .networks import BayesianNetwork
from .priors import (
    ElicitedPrior,
    elicit_maxent,
    elicit_quartiles,
    prior_from_holdout,
)
from .selection import PredictiveVariableSelector
from .trees import BayesianBARTClassifier, BayesianBARTRegressor

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # base
    "BayesianEstimator",
    "BayesianRegressorMixin",
    "BayesianClassifierMixin",
    # linear family
    "BayesianGLM",
    "BayesianLinearRegression",
    "BayesianRobustRegression",
    "BayesianPoissonRegression",
    "BayesianNegativeBinomialRegression",
    "BayesianLogisticRegression",
    # hierarchical family
    "BayesianHierarchicalRegression",
    # gaussian-process family
    "BayesianGPRegression",
    "BayesianHSGPRegression",
    # tree family (BART)
    "BayesianBARTRegressor",
    "BayesianBARTClassifier",
    # bayesian-network family (pgmpy)
    "BayesianNetwork",
    # mixture family
    "BayesianGaussianMixture",
    "BayesianDirichletProcessMixture",
    # variable selection
    "PredictiveVariableSelector",
    # ensemble
    "StackingEnsemble",
    # amortized / simulation-based inference
    "AmortizedPosterior",
    "box_uniform",
    # priors
    "elicit_maxent",
    "elicit_quartiles",
    "ElicitedPrior",
    "prior_from_holdout",
    # diagnostics
    "ConvergenceReport",
    "convergence_report",
    "summarize",
    "compute_loo",
    "compute_waic",
    "compare",
    "pareto_k_summary",
    "simulation_based_calibration",
    "SBCResult",
    "bayesian_p_value",
    # backends
    "resolve_nuts_sampler",
    "is_backend_available",
    # exceptions
    "NotFittedError",
    "BayescraftWarning",
    "ConvergenceWarning",
    "BackendNotAvailableError",
    "PriorSpecificationError",
]
