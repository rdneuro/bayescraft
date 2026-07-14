"""Bayesian networks and the causal layer over ``pgmpy``.

This is the library's *second* family: discrete probabilistic graphical models, distinct in
API and fitted structure from the PyMC continuous family. There is no MCMC here -- a
Bayesian network is learned by structure search plus parameter estimation, and it answers
conditional queries and interventional (do-calculus) queries over the learned graph.

Because the fitted object is a graph rather than a posterior sample, this estimator does
not inherit the PyMC base: it has no ``idata_``/``converged_``. Instead it exposes
``structure_`` (the learned DAG), ``cpds_`` (conditional probability tables), and
``score_``, with :meth:`query` and :meth:`do` for inference and intervention.

Requires the optional ``pgmpy`` dependency (``pip install bayescraft[networks]``).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ._structure import (
    validate_parameter_estimator,
    validate_scoring_method,
    validate_structure_learner,
)

__all__ = ["BayesianNetwork"]


class BayesianNetwork(BaseEstimator):
    """Discrete Bayesian network with structure learning, CPDs, and do-calculus.

    Parameters
    ----------
    structure_learner : {"hillclimb", "pc", "ges"}, default="hillclimb"
        Structure-learning algorithm. ``hillclimb``/``ges`` are score-based; ``pc`` is
        constraint-based (and may return a CPDAG, i.e. structure only up to a Markov
        equivalence class). Ignored when ``edges`` is provided.
    scoring_method : str, default="bic-d"
        Score used by ``hillclimb``/``ges`` (e.g. ``"bic-d"``, ``"k2"``, ``"bdeu"`` for
        discrete data; ``"bic-g"`` for continuous). See :mod:`bayescraft.networks._structure`.
    parameter_estimator : {"mle", "bayesian"}, default="bayesian"
        How conditional probability tables are estimated. Bayesian estimation uses a BDeu
        prior with ``equivalent_sample_size``.
    equivalent_sample_size : int, default=10
        BDeu equivalent sample size (Bayesian parameter estimation only).
    ci_test : str, default="chi_square"
        Conditional-independence test for the ``pc`` learner.
    significance_level : float, default=0.01
        Significance level for the ``pc`` learner's independence tests.
    discretize : int or None, default=None
        If set, quantile-bin numeric columns with more than this many unique values into
        this many bins before learning (a convenience; discretization choices matter).
    edges : list of tuple or None, default=None
        If provided, use this fixed DAG structure and skip structure learning.

    Attributes
    ----------
    structure_ : list of tuple
        Learned directed edges of the DAG.
    nodes_ : list
        Node (variable) names.
    cpds_ : list of pgmpy.factors.discrete.TabularCPD
        Estimated conditional probability tables.
    score_ : float or None
        Structure score of the learned graph (``None`` for fixed/constraint-based).
    model_ : pgmpy.models.DiscreteBayesianNetwork
        The fitted pgmpy model (used by :meth:`query` and :meth:`do`).
    n_features_in_ : int
    feature_names_in_ : np.ndarray

    Notes
    -----
    Constraint-based learning recovers structure only up to a Markov equivalence class
    under the faithfulness assumption; report the equivalence class, not a single "true"
    DAG. Causal (do-calculus) claims additionally require untestable assumptions such as no
    unmeasured confounding and a correct adjustment set.
    """

    def __init__(
        self,
        *,
        structure_learner: str = "hillclimb",
        scoring_method: str = "bic-d",
        parameter_estimator: str = "bayesian",
        equivalent_sample_size: int = 10,
        ci_test: str = "chi_square",
        significance_level: float = 0.01,
        discretize: int | None = None,
        edges=None,
    ):
        self.structure_learner = structure_learner
        self.scoring_method = scoring_method
        self.parameter_estimator = parameter_estimator
        self.equivalent_sample_size = equivalent_sample_size
        self.ci_test = ci_test
        self.significance_level = significance_level
        self.discretize = discretize
        self.edges = edges

    # ------------------------------------------------------------------ validation
    def _validate_params(self) -> None:
        validate_parameter_estimator(self.parameter_estimator)
        if self.edges is None:
            validate_structure_learner(self.structure_learner)
            if self.structure_learner in ("hillclimb", "ges"):
                validate_scoring_method(self.scoring_method)

    def _to_dataframe(self, X):
        import pandas as pd

        if isinstance(X, pd.DataFrame):
            df = X.copy()
            names = np.asarray(df.columns, dtype=object)
        else:
            X = np.asarray(X)
            if X.ndim != 2:
                raise ValueError("X must be 2-D (n_samples, n_variables).")
            names = np.array([f"V{i}" for i in range(X.shape[1])], dtype=object)
            df = pd.DataFrame(X, columns=list(names))
        self.n_features_in_ = df.shape[1]
        self.feature_names_in_ = names
        return df

    def _discretize(self, df):
        import pandas as pd

        out = df.copy()
        for col in out.columns:
            if pd.api.types.is_numeric_dtype(out[col]) and out[col].nunique() > self.discretize:
                out[col] = pd.qcut(out[col], q=self.discretize, labels=False, duplicates="drop")
        return out

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        """Learn the structure (unless ``edges`` is given) and estimate the CPDs.

        Parameters
        ----------
        X : pandas.DataFrame or array-like of shape (n_samples, n_variables)
            Discrete (or discretized) data; each column is a network variable.
        y : ignored
            Present for API consistency.

        Returns
        -------
        self : object
        """
        self._validate_params()
        from pgmpy.estimators import (
            GES,
            PC,
            BayesianEstimator,
            HillClimbSearch,
            MaximumLikelihoodEstimator,
        )
        from pgmpy.models import DiscreteBayesianNetwork

        data = self._to_dataframe(X)
        if self.discretize is not None:
            data = self._discretize(data)

        self.score_ = None
        if self.edges is not None:
            learned_edges = list(self.edges)
        elif self.structure_learner == "hillclimb":
            learned = HillClimbSearch(data).estimate(scoring_method=self.scoring_method)
            learned_edges = list(learned.edges())
        elif self.structure_learner == "ges":
            learned = GES(data).estimate(scoring_method=self.scoring_method)
            learned_edges = list(learned.edges())
        else:  # pc (constraint-based); may return a CPDAG
            learned = PC(data).estimate(
                ci_test=self.ci_test,
                significance_level=self.significance_level,
                show_progress=False,
            )
            learned_edges = list(learned.edges())

        model = DiscreteBayesianNetwork()
        model.add_nodes_from(list(data.columns))
        model.add_edges_from(learned_edges)

        if self.parameter_estimator == "bayesian":
            model.fit(
                data,
                estimator=BayesianEstimator,
                prior_type="BDeu",
                equivalent_sample_size=self.equivalent_sample_size,
            )
        else:
            model.fit(data, estimator=MaximumLikelihoodEstimator)

        self.model_ = model
        self.structure_ = list(model.edges())
        self.nodes_ = list(model.nodes())
        self.cpds_ = model.get_cpds()
        return self

    # ------------------------------------------------------------------ inference
    def query(self, variables, evidence=None):
        """Answer a conditional query ``P(variables | evidence)``.

        Parameters
        ----------
        variables : list of str
            Target variables.
        evidence : dict, optional
            Observed variable -> value.

        Returns
        -------
        pgmpy.factors.discrete.DiscreteFactor
            The (joint) conditional distribution over ``variables``.
        """
        check_is_fitted(self)
        from pgmpy.inference import VariableElimination

        infer = VariableElimination(self.model_)
        return infer.query(variables=list(variables), evidence=evidence, show_progress=False)

    def do(self, variables, do, evidence=None):
        """Answer an interventional query ``P(variables | do(...), evidence)``.

        Parameters
        ----------
        variables : list of str
            Outcome variables.
        do : dict
            Intervention: variable -> value forced by the do-operator.
        evidence : dict, optional
            Additional observed evidence.

        Returns
        -------
        pgmpy.factors.discrete.DiscreteFactor
        """
        check_is_fitted(self)
        from pgmpy.inference import CausalInference

        causal = CausalInference(self.model_)
        return causal.query(
            variables=list(variables), do=do, evidence=evidence, show_progress=False
        )

    def markov_blanket(self, node):
        """Return the Markov blanket of a node (parents, children, children's parents)."""
        check_is_fitted(self)
        return list(self.model_.get_markov_blanket(node))
