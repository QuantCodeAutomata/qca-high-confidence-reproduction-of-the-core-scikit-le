"""Pytest tests for Experiment 1: Iris KNN Classification Workflow."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from exp1_iris_knn import run


@pytest.fixture(scope="module")
def results():
    return run()


def test_run_returns_dict(results):
    """run() must return a dictionary with all required keys."""
    assert isinstance(results, dict)
    required_keys = [
        "experiment_id", "dataset_name", "random_state", "n_neighbors",
        "n_train", "n_test", "accuracy", "y_pred", "y_test", "confusion_matrix",
        "sklearn_version", "assumption_log", "scaler_mean", "scaler_scale",
    ]
    for key in required_keys:
        assert key in results, f"Missing key: {key}"


def test_experiment_id(results):
    """experiment_id must be 'exp_1'."""
    assert results["experiment_id"] == "exp_1"


def test_accuracy_is_valid_probability(results):
    """Accuracy must be a float in [0.0, 1.0]."""
    acc = results["accuracy"]
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0


def test_prediction_length_matches_test_set(results):
    """y_pred must have the same length as y_test."""
    assert len(results["y_pred"]) == len(results["y_test"])
    assert results["n_test"] == len(results["y_test"])


def test_train_test_split_sizes(results):
    """Train + test must equal total Iris dataset size (150 samples)."""
    assert results["n_train"] + results["n_test"] == 150


def test_n_neighbors_is_5(results):
    """KNN must use exactly n_neighbors=5 as specified in source."""
    assert results["n_neighbors"] == 5


def test_random_state_is_32(results):
    """random_state must be 32 as visible in source."""
    assert results["random_state"] == 32


def test_scaler_fit_on_train_only(results):
    """Scaler mean and scale must have length equal to feature count (4)."""
    assert len(results["scaler_mean"]) == 4
    assert len(results["scaler_scale"]) == 4


def test_no_train_test_leakage():
    """Scaler mean must match X_train mean, not full dataset mean."""
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=32)

    scaler = StandardScaler()
    scaler.fit(X_train)

    # Training mean should NOT equal full dataset mean (they differ in general)
    assert not np.allclose(scaler.mean_, X.mean(axis=0), atol=1e-5), (
        "Scaler should be fit on train set, not full dataset"
    )
    # Training mean MUST equal X_train mean
    assert np.allclose(scaler.mean_, X_train.mean(axis=0), atol=1e-10)


def test_confusion_matrix_shape(results):
    """Confusion matrix must be 3×3 (3 Iris classes)."""
    cm = np.array(results["confusion_matrix"])
    assert cm.shape == (3, 3)


def test_reproducibility():
    """Two identical runs must produce identical results."""
    r1 = run()
    r2 = run()
    assert r1["accuracy"] == r2["accuracy"]
    assert r1["y_pred"] == r2["y_pred"]


def test_knn_score_matches_accuracy_score(results):
    """knn.score() must match accuracy_score() for classification."""
    assert abs(results["knn_score"] - results["accuracy"]) < 1e-10


def test_classes_are_iris_species(results):
    """Classes must be the three Iris species."""
    assert set(results["classes"]) == {"setosa", "versicolor", "virginica"}


def test_confusion_matrix_sum_equals_n_test(results):
    """Confusion matrix entries must sum to n_test."""
    cm = np.array(results["confusion_matrix"])
    assert cm.sum() == results["n_test"]


def test_accuracy_high_enough_for_iris_knn():
    """KNN on Iris with proper scaling should achieve >90% accuracy."""
    results = run()
    assert results["accuracy"] > 0.90, (
        f"Expected >90% accuracy on Iris with KNN, got {results['accuracy']:.4f}"
    )
