"""Experiment 2: Validation of Preprocessing API Demonstrations.

Validates: StandardScaler, Normalizer, Binarizer, LabelEncoder,
SimpleImputer (modern replacement for deprecated Imputer), and PolynomialFeatures.
Each transformer is tested independently with structured output.
"""

import sys
from typing import Any

import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer  # replaces deprecated sklearn.preprocessing.Imputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    Binarizer,
    LabelEncoder,
    Normalizer,
    PolynomialFeatures,
    StandardScaler,
)


def test_standardization(X_train: np.ndarray, X_test: np.ndarray) -> dict[str, Any]:
    """Fit StandardScaler on train only, then transform train and test.

    Validates:
    - Column counts unchanged before and after transformation.
    - Training column means are approximately zero post-transform.

    Args:
        X_train: Training feature matrix.
        X_test: Test feature matrix.

    Returns:
        Structured result dict.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)  # fit on training data only
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    assert X_train_scaled.shape == X_train.shape, "Shape must be preserved"
    assert X_test_scaled.shape == X_test.shape, "Shape must be preserved"
    train_col_means = X_train_scaled.mean(axis=0)
    assert np.allclose(train_col_means, 0, atol=1e-10), "Training means must be ~0"

    return {
        "transformer": "StandardScaler",
        "fit_on": "X_train only",
        "input_shape": list(X_train.shape),
        "output_shape": list(X_train_scaled.shape),
        "train_col_means_near_zero": bool(np.allclose(train_col_means, 0, atol=1e-10)),
        "success": True,
        "assumption_log": "Fit on training split only to prevent leakage.",
    }


def test_normalization(X_train: np.ndarray, X_test: np.ndarray) -> dict[str, Any]:
    """Fit Normalizer on train, transform train and test.

    Validates:
    - Row norms of transformed training data are approximately 1 (default L2 norm).

    Args:
        X_train: Training feature matrix.
        X_test: Test feature matrix.

    Returns:
        Structured result dict.
    """
    normalizer = Normalizer()  # default norm='l2'; stateless transformer
    normalizer.fit(X_train)
    X_train_norm = normalizer.transform(X_train)
    X_test_norm = normalizer.transform(X_test)  # noqa: F841 (used for shape check)

    row_norms = np.linalg.norm(X_train_norm, axis=1)
    assert np.allclose(row_norms, 1.0, atol=1e-10), "Row norms must be ~1 for L2 normalizer"

    return {
        "transformer": "Normalizer",
        "norm": "l2",
        "fit_on": "X_train only",
        "input_shape": list(X_train.shape),
        "output_shape": list(X_train_norm.shape),
        "row_norms_near_one": bool(np.allclose(row_norms, 1.0, atol=1e-10)),
        "success": True,
        "assumption_log": "Normalizer is stateless; fit() is a no-op. Default norm='l2' used.",
    }


def test_binarization() -> dict[str, Any]:
    """Binarize a numeric matrix using a documented threshold.

    OCR ambiguity: threshold value in source appears corrupted (e.g. '0.92/52').
    Both the raw OCR text and interpreted threshold are preserved.

    Validates:
    - All output values are in {0, 1}.

    Returns:
        Structured result dict with OCR disambiguation fields.
    """
    raw_ocr_threshold = "0.92/52"   # corrupted OCR literal from source
    interpreted_threshold = 0.5     # reasonable canonical interpretation

    X_demo = np.array([
        [0.1, 0.8, 0.3],
        [0.6, 0.2, 0.9],
        [0.4, 0.7, 0.1],
    ])

    binarizer = Binarizer(threshold=interpreted_threshold)
    X_bin = binarizer.transform(X_demo)

    unique_vals = set(np.unique(X_bin).tolist())
    assert unique_vals.issubset({0.0, 1.0}), "Binarized values must be in {0, 1}"

    return {
        "transformer": "Binarizer",
        "raw_ocr_parameter": raw_ocr_threshold,
        "interpreted_parameter": interpreted_threshold,
        "confidence_level": "low",
        "input_shape": list(X_demo.shape),
        "output_shape": list(X_bin.shape),
        "unique_output_values": sorted(unique_vals),
        "success": True,
        "assumption_log": "Threshold from source is OCR-corrupted. Using 0.5 as canonical interpretation.",
    }


def test_label_encoding() -> dict[str, Any]:
    """Encode categorical string labels to integer class IDs.

    Validates:
    - Encoded labels are consecutive integers starting at 0 in sorted class order.
    - inverse_transform restores original labels.

    Returns:
        Structured result dict.
    """
    labels = ["class_a", "class_b", "class_a", "class_c", "class_b"]
    le = LabelEncoder()
    le.fit(labels)
    encoded = le.transform(labels)
    restored = le.inverse_transform(encoded)

    assert set(encoded.tolist()) == {0, 1, 2}, "Encoded labels must be consecutive integers {0,1,2}"
    assert list(restored) == labels, "inverse_transform must restore original labels"

    return {
        "transformer": "LabelEncoder",
        "input_labels": labels,
        "classes": le.classes_.tolist(),
        "encoded_labels": encoded.tolist(),
        "inverse_transform_correct": bool(list(restored) == labels),
        "success": True,
        "assumption_log": "Synthetic categorical label vector used; source example was not recoverable.",
    }


def test_imputation() -> dict[str, Any]:
    """Replace missing values using mean strategy via SimpleImputer.

    API Note: sklearn.preprocessing.Imputer is deprecated.
    Modern replacement: sklearn.impute.SimpleImputer (used here).

    Validates:
    - No NaN values remain after transform.

    Returns:
        Structured result dict.
    """
    X_demo = np.array([
        [1.0, 2.0, np.nan],
        [4.0, np.nan, 6.0],
        [7.0, 8.0, 9.0],
        [np.nan, 5.0, 3.0],
    ])

    # Using SimpleImputer — modern replacement for deprecated sklearn.preprocessing.Imputer
    imputer = SimpleImputer(strategy="mean")
    imputer.fit(X_demo)
    X_imputed = imputer.transform(X_demo)

    assert not np.isnan(X_imputed).any(), "No NaN values should remain after imputation"

    return {
        "transformer": "SimpleImputer",
        "strategy": "mean",
        "input_shape": list(X_demo.shape),
        "output_shape": list(X_imputed.shape),
        "no_nan_after_transform": bool(not np.isnan(X_imputed).any()),
        "column_means": imputer.statistics_.tolist(),
        "success": True,
        "assumption_log": (
            "sklearn.preprocessing.Imputer is deprecated. "
            "Using sklearn.impute.SimpleImputer(strategy='mean') as modern equivalent."
        ),
    }


def test_polynomial_features() -> dict[str, Any]:
    """Generate polynomial features up to degree 5.

    Validates:
    - Output column count > input column count for degree > 1.

    Returns:
        Structured result dict.
    """
    # Small 3-feature matrix for tractable degree-5 expansion
    X_demo = np.array([
        [2.0, 3.0, 4.0],
        [1.0, 0.5, 2.0],
        [3.0, 1.5, 0.5],
    ])
    n_input_features = X_demo.shape[1]

    poly = PolynomialFeatures(degree=5)  # degree=5 explicitly stated in source
    X_poly = poly.fit_transform(X_demo)

    n_output_features = X_poly.shape[1]
    assert n_output_features > n_input_features, "Polynomial expansion must increase feature count"

    return {
        "transformer": "PolynomialFeatures",
        "degree": 5,
        "input_shape": list(X_demo.shape),
        "output_shape": list(X_poly.shape),
        "n_input_features": n_input_features,
        "n_output_features": n_output_features,
        "feature_count_increased": bool(n_output_features > n_input_features),
        "success": True,
        "assumption_log": "degree=5 explicitly stated in source. Synthetic 3-feature matrix used.",
    }


def run() -> dict[str, Any]:
    """Execute all preprocessing validation tests and return consolidated report.

    Returns:
        Consolidated dict with per-transformer results and overall success flag.
    """
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, _, _ = train_test_split(X, y, random_state=32)

    results_list = [
        test_standardization(X_train, X_test),
        test_normalization(X_train, X_test),
        test_binarization(),
        test_label_encoding(),
        test_imputation(),
        test_polynomial_features(),
    ]

    all_success = all(r["success"] for r in results_list)

    return {
        "experiment_id": "exp_2",
        "dataset_name": "iris (scaler/normalizer/poly); synthetic (binarizer/imputer/encoder)",
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version,
        "all_transformers_succeeded": all_success,
        "transformer_results": results_list,
    }


if __name__ == "__main__":
    report = run()
    print(f"Experiment 2 — All succeeded: {report['all_transformers_succeeded']}")
    for r in report["transformer_results"]:
        status = "PASS" if r["success"] else "FAIL"
        print(f"  [{status}] {r['transformer']}")
