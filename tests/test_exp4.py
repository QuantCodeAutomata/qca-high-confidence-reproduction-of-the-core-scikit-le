"""Pytest tests for Experiment 4: Hyperparameter Search Reproduction."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from exp4_hyperparameter_search import (
    build_pipeline,
    load_data,
    run,
    run_grid_search_canonical,
    run_grid_search_literal,
    run_random_search_canonical,
    run_random_search_literal,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def pipeline():
    return build_pipeline()


@pytest.fixture(scope="module")
def gs_literal(data):
    X_train, X_test, y_train, y_test = data
    return run_grid_search_literal(X_train, y_train)


@pytest.fixture(scope="module")
def rs_literal(data):
    X_train, X_test, y_train, y_test = data
    return run_random_search_literal(X_train, y_train)


@pytest.fixture(scope="module")
def gs_canonical(data):
    X_train, X_test, y_train, y_test = data
    return run_grid_search_canonical(X_train, y_train)


@pytest.fixture(scope="module")
def rs_canonical(data):
    X_train, X_test, y_train, y_test = data
    return run_random_search_canonical(X_train, y_train)


@pytest.fixture(scope="module")
def full_results():
    return run()


# --- Data loading ---

def test_data_shape(data):
    X_train, X_test, y_train, y_test = data
    assert X_train.shape[0] + X_test.shape[0] == 150
    assert X_train.shape[1] == 4


# --- Pipeline ---

def test_pipeline_is_sklearn_pipeline(pipeline):
    assert isinstance(pipeline, Pipeline)


def test_pipeline_has_scaler_and_knn(pipeline):
    step_names = [name for name, _ in pipeline.steps]
    assert "scaler" in step_names
    assert "knn" in step_names


# --- Grid search literal ---

def test_gs_literal_success(gs_literal):
    assert gs_literal["success"]
    assert gs_literal["search_type"] == "GridSearchCV"
    assert gs_literal["mode"] == "literal"


def test_gs_literal_best_k_in_range(gs_literal):
    k = gs_literal["best_params"]["knn__n_neighbors"]
    assert 1 <= k <= 3  # literal range np.arange(1,3) → [1, 2]


def test_gs_literal_best_score_valid(gs_literal):
    assert 0.0 <= gs_literal["best_cv_score"] <= 1.0


def test_gs_literal_contains_best_estimator(gs_literal):
    assert isinstance(gs_literal["best_estimator"], Pipeline)


# --- Randomized search literal ---

def test_rs_literal_success(rs_literal):
    assert rs_literal["success"]
    assert rs_literal["search_type"] == "RandomizedSearchCV"
    assert rs_literal["mode"] == "literal"


def test_rs_literal_n_iter(rs_literal):
    """n_iter=8 but parameter support is range(1,5)=4, so evaluations = min(8,4)."""
    assert rs_literal["n_iter_configured"] == 8


def test_rs_literal_random_state(rs_literal):
    assert rs_literal["random_state"] == 5


def test_rs_literal_best_k_in_range(rs_literal):
    k = rs_literal["best_params"]["knn__n_neighbors"]
    assert 1 <= k <= 4  # literal range range(1,5)


def test_rs_literal_best_score_valid(rs_literal):
    assert 0.0 <= rs_literal["best_cv_score"] <= 1.0


# --- Grid search canonical ---

def test_gs_canonical_success(gs_canonical):
    assert gs_canonical["success"]
    assert gs_canonical["mode"] == "canonical"


def test_gs_canonical_best_score_valid(gs_canonical):
    assert 0.0 <= gs_canonical["best_cv_score"] <= 1.0


def test_gs_canonical_best_k_in_range(gs_canonical):
    k = gs_canonical["best_params"]["knn__n_neighbors"]
    assert 1 <= k <= 30


# --- Randomized search canonical ---

def test_rs_canonical_success(rs_canonical):
    assert rs_canonical["success"]
    assert rs_canonical["mode"] == "canonical"


def test_rs_canonical_best_score_valid(rs_canonical):
    assert 0.0 <= rs_canonical["best_cv_score"] <= 1.0


def test_rs_canonical_best_k_in_range(rs_canonical):
    k = rs_canonical["best_params"]["knn__n_neighbors"]
    assert 1 <= k <= 30


# --- Test accuracy from holdout evaluation ---

def test_all_searches_have_test_accuracy(full_results):
    for s in full_results["searches"]:
        assert "test_accuracy" in s
        assert 0.0 <= s["test_accuracy"] <= 1.0


def test_best_params_has_n_neighbors(full_results):
    for s in full_results["searches"]:
        assert "knn__n_neighbors" in s["best_params"]


# --- Full run ---

def test_run_returns_four_searches(full_results):
    assert len(full_results["searches"]) == 4


def test_run_experiment_id(full_results):
    assert full_results["experiment_id"] == "exp_4"


def test_run_assumption_log_present(full_results):
    assert "assumption_log" in full_results
    assert len(full_results["assumption_log"]) > 0


def test_run_reproducibility():
    """Two sequential runs must produce identical best CV scores."""
    r1 = run()
    r2 = run()
    for s1, s2 in zip(r1["searches"], r2["searches"]):
        assert abs(s1["best_cv_score"] - s2["best_cv_score"]) < 1e-10
