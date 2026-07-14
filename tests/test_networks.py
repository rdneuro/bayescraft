"""Tests for the Bayesian-network family.

Unit tests (no pgmpy; pandas is available) cover the sklearn surface, the pure validators,
parameter validation before any heavy import, and data coercion. End-to-end structure
learning, querying, and do-calculus are guarded by ``importorskip``.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from bayescraft import BayesianNetwork
from bayescraft.exceptions import NotFittedError
from bayescraft.networks._structure import (
    validate_parameter_estimator,
    validate_scoring_method,
    validate_structure_learner,
)

_ARR = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0]])


# --- pure validators ---------------------------------------------------------------
def test_validate_structure_learner():
    validate_structure_learner("hillclimb")
    with pytest.raises(ValueError):
        validate_structure_learner("banana")


def test_validate_parameter_estimator():
    validate_parameter_estimator("bayesian")
    with pytest.raises(ValueError):
        validate_parameter_estimator("foo")


def test_validate_scoring_method():
    validate_scoring_method("bic-d")
    validate_scoring_method("k2")
    with pytest.raises(ValueError):
        validate_scoring_method("not-a-score")


# --- sklearn surface ---------------------------------------------------------------
def test_get_params_and_clone():
    est = BayesianNetwork(structure_learner="ges", scoring_method="k2", parameter_estimator="mle")
    params = est.get_params()
    for key in (
        "structure_learner",
        "scoring_method",
        "parameter_estimator",
        "equivalent_sample_size",
        "ci_test",
        "significance_level",
        "discretize",
        "edges",
    ):
        assert key in params
    assert clone(est).get_params() == est.get_params()


# --- parameter validation happens before any heavy import --------------------------
def test_fit_rejects_unknown_structure_learner():
    with pytest.raises(ValueError, match="structure_learner"):
        BayesianNetwork(structure_learner="banana").fit(_ARR)


def test_fit_rejects_unknown_parameter_estimator():
    with pytest.raises(ValueError, match="parameter_estimator"):
        BayesianNetwork(parameter_estimator="foo").fit(_ARR)


def test_fit_rejects_unknown_scoring_method():
    with pytest.raises(ValueError, match="scoring_method"):
        BayesianNetwork(scoring_method="xxx").fit(_ARR)


# --- data coercion (pandas available) ----------------------------------------------
def test_to_dataframe_from_array_sets_metadata():
    est = BayesianNetwork()
    df = est._to_dataframe(_ARR)
    assert list(df.columns) == ["V0", "V1", "V2"]
    assert est.n_features_in_ == 3
    assert est.feature_names_in_.tolist() == ["V0", "V1", "V2"]


def test_to_dataframe_from_dataframe_preserves_columns():
    import pandas as pd

    frame = pd.DataFrame(_ARR, columns=["A", "B", "C"])
    est = BayesianNetwork()
    df = est._to_dataframe(frame)
    assert list(df.columns) == ["A", "B", "C"]
    assert est.feature_names_in_.tolist() == ["A", "B", "C"]


# --- not fitted --------------------------------------------------------------------
def test_query_before_fit_raises():
    with pytest.raises(NotFittedError):
        BayesianNetwork().query(["V0"])


def test_do_before_fit_raises():
    with pytest.raises(NotFittedError):
        BayesianNetwork().do(["V0"], do={"V1": 1})


# --- end-to-end (requires pgmpy + pandas; skipped otherwise) ------------------------
def test_bayesian_network_end_to_end():
    pytest.importorskip("pgmpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 800
    a = rng.integers(0, 2, n)
    b = a ^ rng.integers(0, 2, n)  # B depends on A
    c = ((a + b) > 0).astype(int)  # C depends on A and B
    frame = pd.DataFrame({"A": a, "B": b, "C": c})

    bn = BayesianNetwork(
        structure_learner="hillclimb", scoring_method="bic-d", parameter_estimator="bayesian"
    )
    bn.fit(frame)

    assert isinstance(bn.structure_, list)
    assert set(bn.nodes_) == {"A", "B", "C"}
    assert len(bn.cpds_) >= 1

    factor = bn.query(["C"], evidence={"A": 1})
    assert hasattr(factor, "values")

    do_factor = bn.do(["C"], do={"A": 1})
    assert hasattr(do_factor, "values")
