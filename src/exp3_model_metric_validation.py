"""Experiment 3: Validation of Supervised, Unsupervised, and Metric API Examples.

Validates: LinearRegression, SVC, GaussianNB, KNeighborsClassifier, PCA, KMeans,
and task-appropriate metrics (classification, regression, clustering, cross-validation).
"""

import sys
from typing import Any

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_diabetes, load_iris
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    homogeneity_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    v_measure_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def run_classification_models() -> dict[str, Any]:
    """Fit SVC(kernel='linear'), GaussianNB, and KNN(n_neighbors=5) on Iris.

    Computes per-model accuracy, confusion matrix, and classification report.
    OCR note: 'GaussianRB' in source interpreted as GaussianNB.

    Returns:
        Dictionary with per-model metrics and metadata.
    """
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=32)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    classifiers = {
        "SVC_linear": SVC(kernel="linear", random_state=42),         # source-visible: kernel='linear'
        "GaussianNB": GaussianNB(),                                   # OCR 'GaussianRB' -> GaussianNB
        "KNeighborsClassifier": KNeighborsClassifier(n_neighbors=5),  # source-visible: n_neighbors=5
    }

    model_results: dict[str, Any] = {}
    for name, clf in classifiers.items():
        clf.fit(X_train_sc, y_train)
        y_pred = clf.predict(X_test_sc)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=iris.target_names)

        assert 0.0 <= acc <= 1.0, f"{name}: accuracy must be in [0,1]"
        assert cm.shape == (3, 3), f"{name}: confusion matrix must be 3x3"

        model_results[name] = {
            "estimator": name,
            "dataset": "iris",
            "task": "classification",
            "accuracy": float(acc),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }

    return {
        "task": "classification",
        "dataset": "iris",
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "models": model_results,
        "assumption_log": {
            "GaussianNB": "OCR-corrupted 'GaussianRB' interpreted as GaussianNB.",
            "SVC": "kernel='linear' used as source-visible parameter.",
            "scaling": "StandardScaler applied; fit on train only.",
        },
    }


def run_regression_model() -> dict[str, Any]:
    """Fit LinearRegression on the diabetes dataset; compute MAE, MSE, R².

    Returns:
        Dictionary with regression metrics.
    """
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=32)

    lr = LinearRegression()  # modern defaults; no deprecated OCR params applied
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    assert np.isfinite(mae), "MAE must be finite"
    assert np.isfinite(mse), "MSE must be finite"
    assert np.isfinite(r2), "R2 must be finite"

    return {
        "task": "regression",
        "estimator": "LinearRegression",
        "dataset": "diabetes",
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "mae": float(mae),
        "mse": float(mse),
        "r2": float(r2),
        "assumption_log": "Modern LinearRegression defaults; no deprecated params from OCR applied.",
    }


def run_pca_validation() -> dict[str, Any]:
    """Apply PCA(n_components=0.95) to Iris features.

    Retains components explaining at least 95% of variance.

    Returns:
        Dictionary with PCA component count and explained variance.
    """
    iris = load_iris()
    X = iris.data

    # n_components=0.95: retain components until cumulative variance >= 95%
    pca = PCA(n_components=0.95)
    X_pca = pca.fit_transform(X)

    n_components_retained = pca.n_components_
    cumulative_var = float(pca.explained_variance_ratio_.sum())

    assert cumulative_var >= 0.95 - 1e-10, (
        f"Retained variance {cumulative_var:.4f} < 0.95"
    )

    return {
        "task": "dimensionality_reduction",
        "estimator": "PCA",
        "dataset": "iris",
        "n_components_requested": 0.95,
        "n_components_retained": int(n_components_retained),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "cumulative_explained_variance": cumulative_var,
        "input_shape": list(X.shape),
        "output_shape": list(X_pca.shape),
        "variance_threshold_met": bool(cumulative_var >= 0.95),
        "assumption_log": "n_components=0.95 explicitly stated in source. Iris dataset used.",
    }


def run_kmeans_validation() -> dict[str, Any]:
    """Fit KMeans(n_clusters=3) on Iris features; compute clustering metrics.

    OCR note: random_state appears as 8 in source (medium confidence).
    n_init=10 set explicitly for reproducibility across sklearn versions.

    Returns:
        Dictionary with cluster assignments and clustering metrics.
    """
    iris = load_iris()
    X, y_true = iris.data, iris.target

    # n_clusters=3, random_state=8 (OCR-visible, medium confidence)
    kmeans = KMeans(n_clusters=3, random_state=8, n_init=10)
    kmeans.fit(X)
    labels = kmeans.labels_

    unique_labels = np.unique(labels)
    assert len(unique_labels) == 3, f"Expected 3 clusters, got {len(unique_labels)}"

    ari = adjusted_rand_score(y_true, labels)
    h_score = homogeneity_score(y_true, labels)
    v_score = v_measure_score(y_true, labels)

    return {
        "task": "clustering",
        "estimator": "KMeans",
        "dataset": "iris",
        "n_clusters": 3,
        "random_state": 8,
        "n_init": 10,
        "cluster_labels": labels.tolist(),
        "adjusted_rand_score": float(ari),
        "homogeneity_score": float(h_score),
        "v_measure_score": float(v_score),
        "unique_cluster_count": int(len(unique_labels)),
        "assumption_log": {
            "random_state": "OCR-visible value 8; medium confidence.",
            "n_init": "Explicitly set to 10 for sklearn version stability.",
        },
    }


def run_crossval_validation() -> dict[str, Any]:
    """Run 5-fold cross-validation on KNN classifier over Iris dataset.

    Assumption: cv=5 not specified in source; documented as assumption.

    Returns:
        Dictionary with per-fold scores, mean, and std.
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    knn = KNeighborsClassifier(n_neighbors=5)

    # cv=5 set as explicit assumption; not visible in source
    cv_scores = cross_val_score(knn, X_scaled, y, cv=5)

    assert len(cv_scores) == 5, "Should have 5 fold scores"
    assert all(0.0 <= s <= 1.0 for s in cv_scores), "All scores must be in [0,1]"

    return {
        "task": "cross_validation",
        "estimator": "KNeighborsClassifier",
        "dataset": "iris",
        "cv": 5,
        "fold_scores": cv_scores.tolist(),
        "mean_score": float(cv_scores.mean()),
        "std_score": float(cv_scores.std()),
        "assumption_log": "cv=5 set as assumption; fold count not specified in source.",
    }


def run() -> dict[str, Any]:
    """Execute all model and metric validation tasks and return consolidated report.

    Returns:
        Consolidated dict with results for all task types.
    """
    return {
        "experiment_id": "exp_3",
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version,
        "classification": run_classification_models(),
        "regression": run_regression_model(),
        "pca": run_pca_validation(),
        "kmeans": run_kmeans_validation(),
        "cross_validation": run_crossval_validation(),
    }


if __name__ == "__main__":
    results = run()
    print("Experiment 3 Results:")
    print(f"  Classification models: {list(results['classification']['models'].keys())}")
    for name, info in results["classification"]["models"].items():
        print(f"    {name}: accuracy={info['accuracy']:.4f}")
    r = results["regression"]
    print(f"  Regression (MAE={r['mae']:.4f}, MSE={r['mse']:.4f}, R2={r['r2']:.4f})")
    p = results["pca"]
    print(f"  PCA: {p['n_components_retained']} components, var={p['cumulative_explained_variance']:.4f}")
    k = results["kmeans"]
    print(f"  KMeans ARI={k['adjusted_rand_score']:.4f}, V-measure={k['v_measure_score']:.4f}")
    cv = results["cross_validation"]
    print(f"  CrossVal mean={cv['mean_score']:.4f} +/- {cv['std_score']:.4f}")
