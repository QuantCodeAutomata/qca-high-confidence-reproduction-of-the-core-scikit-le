"""Pytest tests for Experiment 3: Model and Metric Validation."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from exp3_model_metric_validation import (
    run,
    run_classification_models,
    run_crossval_validation,
    run_kmeans_validation,
    run_pca_validation,
    run_regression_model,
)


@pytest.fixture(scope="module")
def clf_results():
    return run_classification_models()


@pytest.fixture(scope="module")
def reg_results():
    return run_regression_model()


@pytest.fixture(scope="module")
def pca_results():
    return run_pca_validation()


@pytest.fixture(scope="module")
def kmeans_results():
    return run_kmeans_validation()


@pytest.fixture(scope="module")
def cv_results():
    return run_crossval_validation()


@pytest.fixture(scope="module")
def full_results():
    return run()


# --- Classification ---

def test_classification_three_models(clf_results):
    assert len(clf_results["models"]) == 3


def test_classification_model_names(clf_results):
    models = clf_results["models"]
    assert "SVC_linear" in models
    assert "GaussianNB" in models
    assert "KNeighborsClassifier" in models


def test_classification_accuracy_in_range(clf_results):
    for name, info in clf_results["models"].items():
        acc = info["accuracy"]
        assert 0.0 <= acc <= 1.0, f"{name}: accuracy {acc} not in [0,1]"


def test_classification_confusion_matrix_shape(clf_results):
    for name, info in clf_results["models"].items():
        cm = np.array(info["confusion_matrix"])
        assert cm.shape == (3, 3), f"{name}: confusion matrix must be 3×3"


def test_classification_confusion_matrix_sum(clf_results):
    """Confusion matrix entries must sum to n_test."""
    n_test = clf_results["n_test"]
    for name, info in clf_results["models"].items():
        cm = np.array(info["confusion_matrix"])
        assert cm.sum() == n_test, f"{name}: CM sum must equal n_test"


def test_classification_iris_dataset(clf_results):
    assert clf_results["dataset"] == "iris"


# --- Regression ---

def test_regression_metrics_finite(reg_results):
    assert np.isfinite(reg_results["mae"])
    assert np.isfinite(reg_results["mse"])
    assert np.isfinite(reg_results["r2"])


def test_regression_mae_nonnegative(reg_results):
    assert reg_results["mae"] >= 0
    assert reg_results["mse"] >= 0


def test_regression_estimator_name(reg_results):
    assert reg_results["estimator"] == "LinearRegression"


def test_regression_dataset(reg_results):
    assert reg_results["dataset"] == "diabetes"


def test_regression_r2_reasonable(reg_results):
    """LinearRegression on diabetes should produce positive R²."""
    assert reg_results["r2"] > 0


# --- PCA ---

def test_pca_variance_threshold_met(pca_results):
    assert pca_results["variance_threshold_met"]
    assert pca_results["cumulative_explained_variance"] >= 0.95 - 1e-10


def test_pca_output_row_count(pca_results):
    assert pca_results["output_shape"][0] == 150  # all Iris samples


def test_pca_output_columns_equal_retained(pca_results):
    assert pca_results["output_shape"][1] == pca_results["n_components_retained"]


def test_pca_components_fewer_than_original(pca_results):
    """PCA(0.95) on Iris should retain fewer than 4 components."""
    assert pca_results["n_components_retained"] < 4


def test_pca_explained_variance_ratios_sum(pca_results):
    """Sum of individual EVRs must match cumulative_explained_variance."""
    assert abs(
        sum(pca_results["explained_variance_ratio"]) - pca_results["cumulative_explained_variance"]
    ) < 1e-10


# --- KMeans ---

def test_kmeans_three_unique_clusters(kmeans_results):
    assert kmeans_results["unique_cluster_count"] == 3


def test_kmeans_ari_in_range(kmeans_results):
    assert -1.0 <= kmeans_results["adjusted_rand_score"] <= 1.0


def test_kmeans_homogeneity_in_range(kmeans_results):
    assert 0.0 <= kmeans_results["homogeneity_score"] <= 1.0


def test_kmeans_v_measure_in_range(kmeans_results):
    assert 0.0 <= kmeans_results["v_measure_score"] <= 1.0


def test_kmeans_n_clusters(kmeans_results):
    assert kmeans_results["n_clusters"] == 3


def test_kmeans_label_count(kmeans_results):
    """Labels array must have 150 entries (all Iris samples)."""
    assert len(kmeans_results["cluster_labels"]) == 150


# --- Cross-validation ---

def test_crossval_fold_count(cv_results):
    assert len(cv_results["fold_scores"]) == 5


def test_crossval_scores_in_range(cv_results):
    for score in cv_results["fold_scores"]:
        assert 0.0 <= score <= 1.0


def test_crossval_mean_equals_average(cv_results):
    expected_mean = np.mean(cv_results["fold_scores"])
    assert abs(cv_results["mean_score"] - expected_mean) < 1e-10


def test_crossval_cv_setting(cv_results):
    assert cv_results["cv"] == 5


# --- Full run ---

def test_run_returns_all_sections(full_results):
    for key in ["experiment_id", "classification", "regression", "pca", "kmeans", "cross_validation"]:
        assert key in full_results, f"Missing key: {key}"


def test_run_experiment_id(full_results):
    assert full_results["experiment_id"] == "exp_3"
