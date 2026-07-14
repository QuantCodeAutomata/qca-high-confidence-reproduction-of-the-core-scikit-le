"""Pytest tests for Experiment 2: Preprocessing API Validation."""

import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from exp2_preprocessing_validation import (
    run,
    test_binarization,
    test_imputation,
    test_label_encoding,
    test_normalization,
    test_polynomial_features,
    test_standardization,
)

# Prevent pytest from collecting these imported src helpers as standalone tests.
# They are called explicitly via fixtures below; direct collection fails because
# they require positional arguments that pytest cannot infer.
test_normalization.__test__ = False
test_standardization.__test__ = False
test_binarization.__test__ = False
test_imputation.__test__ = False
test_label_encoding.__test__ = False
test_polynomial_features.__test__ = False


@pytest.fixture(scope="module")
def iris_splits():
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, _, _ = train_test_split(X, y, random_state=32)
    return X_train, X_test


@pytest.fixture(scope="module")
def full_report():
    return run()


# --- StandardScaler ---

def test_standardization_success(iris_splits):
    X_train, X_test = iris_splits
    result = test_standardization(X_train, X_test)
    assert result["success"]
    assert result["train_col_means_near_zero"]


def test_standardization_shape_preserved(iris_splits):
    X_train, X_test = iris_splits
    result = test_standardization(X_train, X_test)
    assert result["input_shape"] == list(X_train.shape)
    assert result["output_shape"] == list(X_train.shape)
    assert result["input_shape"][1] == result["output_shape"][1]


def test_standardization_fit_on_train_only(iris_splits):
    """Fit on X_train only; means must equal X_train means."""
    from sklearn.preprocessing import StandardScaler
    X_train, X_test = iris_splits
    scaler = StandardScaler()
    scaler.fit(X_train)
    assert np.allclose(scaler.mean_, X_train.mean(axis=0), atol=1e-10)


# --- Normalizer ---

def test_normalization_success(iris_splits):
    X_train, X_test = iris_splits
    result = test_normalization(X_train, X_test)
    assert result["success"]
    assert result["row_norms_near_one"]


def test_normalization_norm_type(iris_splits):
    X_train, X_test = iris_splits
    result = test_normalization(X_train, X_test)
    assert result["norm"] == "l2"


# --- Binarizer ---

def test_binarization_success():
    result = test_binarization()
    assert result["success"]


def test_binarization_values_binary():
    result = test_binarization()
    assert set(result["unique_output_values"]).issubset({0.0, 1.0})


def test_binarization_ocr_fields_present():
    result = test_binarization()
    assert "raw_ocr_parameter" in result
    assert "interpreted_parameter" in result
    assert "confidence_level" in result
    assert result["confidence_level"] == "low"


# --- LabelEncoder ---

def test_label_encoding_success():
    result = test_label_encoding()
    assert result["success"]
    assert result["inverse_transform_correct"]


def test_label_encoding_three_classes():
    result = test_label_encoding()
    assert len(result["classes"]) == 3


def test_label_encoding_consecutive_integers():
    result = test_label_encoding()
    encoded = result["encoded_labels"]
    assert set(encoded) == {0, 1, 2}


# --- SimpleImputer ---

def test_imputation_success():
    result = test_imputation()
    assert result["success"]
    assert result["no_nan_after_transform"]


def test_imputation_column_means_finite():
    result = test_imputation()
    for mean_val in result["column_means"]:
        assert np.isfinite(mean_val)


def test_imputation_three_column_means():
    """Demo matrix has 3 columns; imputer must produce 3 column statistics."""
    result = test_imputation()
    assert len(result["column_means"]) == 3


# --- PolynomialFeatures ---

def test_polynomial_features_success():
    result = test_polynomial_features()
    assert result["success"]
    assert result["feature_count_increased"]


def test_polynomial_features_degree5_count():
    """For 3-feature input with degree=5: output features = C(3+5, 5)."""
    n_features, degree = 3, 5
    expected = comb(n_features + degree, degree)
    result = test_polynomial_features()
    assert result["n_output_features"] == expected


def test_polynomial_features_input_shape():
    result = test_polynomial_features()
    assert result["n_input_features"] == 3


# --- Full run ---

def test_run_all_transformers_succeed(full_report):
    assert full_report["all_transformers_succeeded"]
    assert len(full_report["transformer_results"]) == 6


def test_run_has_required_keys(full_report):
    for key in ["experiment_id", "sklearn_version", "all_transformers_succeeded", "transformer_results"]:
        assert key in full_report, f"Missing key: {key}"


def test_all_individual_results_have_success_field(full_report):
    for r in full_report["transformer_results"]:
        assert "success" in r
        assert r["success"] is True
