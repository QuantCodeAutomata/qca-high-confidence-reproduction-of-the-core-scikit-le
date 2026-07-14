"""Experiment 4: Hyperparameter Search Reproduction for KNN Using Grid Search and Randomized Search.

Reproduces the hyperparameter tuning section of the cheat sheet:
- GridSearchCV with KNN pipeline (source-visible: np.arange(1,3))
- RandomizedSearchCV with n_iter=8, random_state=5 (both source-visible)
Both use leakage-safe Pipeline(StandardScaler + KNN) with inner CV.
"""

import sys
from typing import Any

import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_data(
    random_state: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Iris dataset and split into train/test subsets.

    Args:
        random_state: Seed for train/test split (default 32, source-visible).

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    iris = load_iris()
    X, y = iris.data, iris.target
    return train_test_split(X, y, random_state=random_state)


def build_pipeline() -> Pipeline:
    """Build leakage-safe Pipeline with StandardScaler and KNN.

    Scaling occurs inside CV folds, preventing data leakage.
    # Using Pipeline — Context7 confirmed correct modern pattern for search + preprocessing.

    Returns:
        Unfitted sklearn Pipeline.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])


def run_grid_search_literal(
    X_train: np.ndarray, y_train: np.ndarray, cv: int = 5
) -> dict[str, Any]:
    """Source-literal Grid Search reconstruction.

    OCR-visible parameter fragment: n_neighbors ~ np.arange(1,3).
    Logged as potentially truncated due to OCR corruption.

    Args:
        X_train: Training features.
        y_train: Training labels.
        cv: Number of CV folds (not specified in source; documented as assumption).

    Returns:
        Dictionary with best params, score, and assumption log.
    """
    pipeline = build_pipeline()
    # OCR fragment: np.arange(1,3) — likely truncated; preserved literally
    param_grid = {"knn__n_neighbors": np.arange(1, 3).tolist()}

    gs = GridSearchCV(pipeline, param_grid, cv=cv)
    gs.fit(X_train, y_train)

    assert hasattr(gs, "best_params_"), "GridSearchCV must have best_params_"
    assert hasattr(gs, "best_score_"), "GridSearchCV must have best_score_"
    assert "knn__n_neighbors" in gs.best_params_

    return {
        "success": True,
        "search_type": "GridSearchCV",
        "mode": "literal",
        "param_grid": {"knn__n_neighbors": param_grid["knn__n_neighbors"]},
        "cv": cv,
        "best_params": {
            k: int(v) if isinstance(v, (np.integer,)) else v
            for k, v in gs.best_params_.items()
        },
        "best_cv_score": float(gs.best_score_),
        "n_candidates_evaluated": len(gs.cv_results_["mean_test_score"]),
        "best_estimator": gs.best_estimator_,
        "assumption_log": {
            "param_range": "np.arange(1,3) from OCR fragment; likely truncated.",
            "cv": f"cv={cv} not specified in source; documented assumption.",
        },
    }


def run_random_search_literal(
    X_train: np.ndarray, y_train: np.ndarray, cv: int = 5
) -> dict[str, Any]:
    """Source-literal Randomized Search reconstruction.

    Source-visible settings: n_iter=8, random_state=5 (both high confidence).
    OCR fragment for distribution: range(1,5).

    Args:
        X_train: Training features.
        y_train: Training labels.
        cv: Number of CV folds.

    Returns:
        Dictionary with best params, score, and assumption log.
    """
    pipeline = build_pipeline()
    # n_iter=8, random_state=5 explicitly visible in source
    # range(1,5) from OCR fragment for parameter distribution
    param_dist = {"knn__n_neighbors": list(range(1, 5))}

    rs = RandomizedSearchCV(pipeline, param_dist, n_iter=8, random_state=5, cv=cv)
    rs.fit(X_train, y_train)

    # Support size=4 < n_iter=8; sklearn samples min(8, support_size)=4 unique values
    n_evaluated = len(rs.cv_results_["mean_test_score"])

    assert hasattr(rs, "best_params_"), "RandomizedSearchCV must have best_params_"
    assert "knn__n_neighbors" in rs.best_params_

    return {
        "success": True,
        "search_type": "RandomizedSearchCV",
        "mode": "literal",
        "param_distributions": {"knn__n_neighbors": "range(1,5)"},
        "n_iter_configured": 8,
        "n_iter": 8,
        "random_state": 5,
        "cv": cv,
        "best_params": {
            k: int(v) if isinstance(v, (np.integer,)) else v
            for k, v in rs.best_params_.items()
        },
        "best_cv_score": float(rs.best_score_),
        "n_candidates_evaluated": int(n_evaluated),
        "best_estimator": rs.best_estimator_,
        "assumption_log": {
            "n_iter": "Explicitly visible in source as 8.",
            "random_state": "Explicitly visible in source as 5.",
            "param_range": "range(1,5) from OCR fragment.",
            "effective_n_iter": f"Support size 4 < n_iter=8; sklearn evaluates {n_evaluated} candidates.",
            "cv": f"cv={cv} not specified in source; documented assumption.",
        },
    }


def run_grid_search_canonical(
    X_train: np.ndarray, y_train: np.ndarray, cv: int = 5
) -> dict[str, Any]:
    """Canonical Grid Search with broader neighbor range for realistic demonstration.

    Separated from literal mode to preserve transparency.

    Args:
        X_train: Training features.
        y_train: Training labels.
        cv: Number of CV folds.

    Returns:
        Dictionary with best params, score, and assumption log.
    """
    pipeline = build_pipeline()
    param_grid = {"knn__n_neighbors": list(range(1, 21))}

    gs = GridSearchCV(pipeline, param_grid, cv=cv)
    gs.fit(X_train, y_train)

    return {
        "success": True,
        "search_type": "GridSearchCV",
        "mode": "canonical",
        "param_grid": {"knn__n_neighbors": param_grid["knn__n_neighbors"]},
        "cv": cv,
        "best_params": {
            k: int(v) if isinstance(v, (np.integer,)) else v
            for k, v in gs.best_params_.items()
        },
        "best_cv_score": float(gs.best_score_),
        "n_candidates_evaluated": len(gs.cv_results_["mean_test_score"]),
        "assumption_log": "Canonical mode: range(1,21) used for realistic demonstration.",
    }


def run_random_search_canonical(
    X_train: np.ndarray, y_train: np.ndarray, cv: int = 5
) -> dict[str, Any]:
    """Canonical Randomized Search with broader distribution for realistic demonstration.

    Args:
        X_train: Training features.
        y_train: Training labels.
        cv: Number of CV folds.

    Returns:
        Dictionary with best params, score, and assumption log.
    """
    pipeline = build_pipeline()
    param_dist = {"knn__n_neighbors": list(range(1, 31))}

    rs = RandomizedSearchCV(pipeline, param_dist, n_iter=8, random_state=5, cv=cv)
    rs.fit(X_train, y_train)

    return {
        "success": True,
        "search_type": "RandomizedSearchCV",
        "mode": "canonical",
        "param_distributions": {"knn__n_neighbors": "range(1,31)"},
        "n_iter": 8,
        "random_state": 5,
        "cv": cv,
        "best_params": {
            k: int(v) if isinstance(v, (np.integer,)) else v
            for k, v in rs.best_params_.items()
        },
        "best_cv_score": float(rs.best_score_),
        "n_candidates_evaluated": len(rs.cv_results_["mean_test_score"]),
        "assumption_log": "Canonical mode: range(1,31) with n_iter=8 for broader demonstration.",
    }


def evaluate_best_on_holdout(
    search_result: dict[str, Any],
    best_estimator: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Evaluate best estimator from search on held-out test set.

    Args:
        search_result: Output dict from a search function.
        best_estimator: Fitted best_estimator_ from search object.
        X_test: Held-out test features (unscaled; pipeline handles scaling).
        y_test: Held-out test labels.

    Returns:
        Dict with test_accuracy field appended.
    """
    y_pred = best_estimator.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    result = dict(search_result)
    result["test_accuracy"] = float(test_acc)
    return result


def run() -> dict[str, Any]:
    """Execute all hyperparameter search experiments and return consolidated report.

    Returns:
        Consolidated dict with results for all 4 search configurations.
    """
    X_train, X_test, y_train, y_test = load_data(random_state=32)

    # Literal mode — GridSearchCV
    param_grid_lit = {"knn__n_neighbors": np.arange(1, 3).tolist()}
    gs_lit = GridSearchCV(build_pipeline(), param_grid_lit, cv=5)
    gs_lit.fit(X_train, y_train)
    lit_grid = run_grid_search_literal(X_train, y_train)
    lit_grid = evaluate_best_on_holdout(lit_grid, gs_lit.best_estimator_, X_test, y_test)

    # Literal mode — RandomizedSearchCV
    param_dist_lit = {"knn__n_neighbors": list(range(1, 5))}
    rs_lit = RandomizedSearchCV(build_pipeline(), param_dist_lit, n_iter=8, random_state=5, cv=5)
    rs_lit.fit(X_train, y_train)
    lit_rand = run_random_search_literal(X_train, y_train)
    lit_rand = evaluate_best_on_holdout(lit_rand, rs_lit.best_estimator_, X_test, y_test)

    # Canonical mode — GridSearchCV
    param_grid_can = {"knn__n_neighbors": list(range(1, 21))}
    gs_can = GridSearchCV(build_pipeline(), param_grid_can, cv=5)
    gs_can.fit(X_train, y_train)
    can_grid = run_grid_search_canonical(X_train, y_train)
    can_grid = evaluate_best_on_holdout(can_grid, gs_can.best_estimator_, X_test, y_test)

    # Canonical mode — RandomizedSearchCV
    param_dist_can = {"knn__n_neighbors": list(range(1, 31))}
    rs_can = RandomizedSearchCV(build_pipeline(), param_dist_can, n_iter=8, random_state=5, cv=5)
    rs_can.fit(X_train, y_train)
    can_rand = run_random_search_canonical(X_train, y_train)
    can_rand = evaluate_best_on_holdout(can_rand, rs_can.best_estimator_, X_test, y_test)

    return {
        "experiment_id": "exp_4",
        "dataset": "iris",
        "random_state_split": 32,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version,
        "searches": [lit_grid, lit_rand, can_grid, can_rand],
        "assumption_log": {
            "test_size": "Scikit-learn default (0.25); not specified in source.",
            "cv": "cv=5 used throughout; not specified in source.",
            "n_iter": "n_iter=8 and random_state=5 are source-visible (high confidence).",
            "grid_range_literal": "np.arange(1,3) from OCR fragment; likely truncated.",
            "rand_range_literal": "range(1,5) from OCR fragment.",
        },
    }


if __name__ == "__main__":
    results = run()
    print("Experiment 4 — Hyperparameter Search Results:")
    for s in results["searches"]:
        test_acc = s.get("test_accuracy", float("nan"))
        print(
            f"  [{s['mode']}] {s['search_type']}: "
            f"best={s['best_params']}, cv_score={s['best_cv_score']:.4f}, "
            f"test_acc={test_acc:.4f}"
        )
