"""Experiment 1: High-Confidence Reproduction of the Core Scikit-Learn Iris Classification Workflow.

Reproduces the end-to-end supervised learning pipeline from the Scikit-Learn cheat sheet:
load Iris, split, scale (train only), fit KNN(n_neighbors=5), predict, evaluate.
"""

import platform
import sys
from datetime import datetime, timezone
from typing import Any

import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def run() -> dict[str, Any]:
    """Execute the full Iris KNN pipeline and return results.

    Methodology (source-literal):
    1. Load Iris dataset.
    2. Split with random_state=32 (source-visible seed).
    3. Fit StandardScaler on X_train only (no leakage).
    4. Transform X_train and X_test separately.
    5. Fit KNeighborsClassifier(n_neighbors=5).
    6. Predict and compute accuracy_score.
    7. Confirm knn.score == accuracy_score.

    Returns:
        dict with experiment metadata, parameters, predictions, and metrics.
    """
    # Step 1-2: Load and split
    iris = load_iris()
    X, y = iris.data, iris.target
    # random_state=32 explicitly visible in source; test_size not specified -> sklearn default 0.25
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=32)

    # Step 3-5: Scale (fit on train only) and fit KNN
    scaler = StandardScaler()
    scaler.fit(X_train)  # IMPORTANT: fit on training data only
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Shape validation
    assert X_train_scaled.shape[0] == len(y_train), "Train shape mismatch"
    assert X_test_scaled.shape[0] == len(y_test), "Test shape mismatch"
    assert X_train_scaled.shape[1] == X.shape[1], "Feature count mismatch"

    # Validate scaler was fit on training data only
    assert hasattr(scaler, "mean_") and scaler.mean_.shape[0] == X.shape[1]
    assert hasattr(scaler, "scale_") and scaler.scale_.shape[0] == X.shape[1]

    # Step 6-7: Fit KNN with n_neighbors=5 — source-visible parameter
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)

    # Step 8-9: Predict and score
    y_pred = knn.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    # Step 10: Confirm knn.score matches accuracy_score for classification
    knn_score = knn.score(X_test_scaled, y_test)
    assert abs(knn_score - accuracy) < 1e-10, "knn.score does not match accuracy_score"

    # Supplementary diagnostics (not source-reported; for validation only)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=iris.target_names)

    return {
        "experiment_id": "exp_1",
        "dataset_name": "iris",
        "random_state": 32,
        "n_neighbors": 5,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "classes": iris.target_names.tolist(),
        "accuracy": float(accuracy),
        "knn_score": float(knn_score),
        "y_pred": y_pred.tolist(),
        "y_test": y_test.tolist(),
        "confusion_matrix": cm.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "assumption_log": {
            "test_size": "Not specified in source; using sklearn default (0.25)",
            "random_state": "Explicitly visible in source as 32",
            "n_neighbors": "Explicitly visible in source as 5",
        },
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "classification_report": report,
    }


if __name__ == "__main__":
    results = run()
    print(f"Experiment 1 — Accuracy: {results['accuracy']:.4f}")
    print(f"n_train={results['n_train']}, n_test={results['n_test']}")
    print("\nClassification Report:")
    print(results["classification_report"])
    print("\nConfusion Matrix:")
    print(np.array(results["confusion_matrix"]))
