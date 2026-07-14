# RESULTS.md — Scikit-Learn Cheat Sheet Reproduction

Generated from four independent experiment modules. All results are deterministic
given the fixed `random_state` values documented below.

---

## EXP 1 — Iris KNN Classification (Core Workflow)

**Goal**: Reproduce the end-to-end supervised-learning pipeline from the cheat sheet
using `KNeighborsClassifier(n_neighbors=5)` and `StandardScaler`, with no data
leakage.

| Parameter | Value |
|-----------|-------|
| Dataset | Iris (150 samples, 4 features, 3 classes) |
| random_state | 32 |
| n_neighbors | 5 |
| Train / Test split | 112 / 38 |
| **Test Accuracy** | **0.9737** |
| knn.score() | 0.9737 |

**Scaler mean\_  (fit on X\_train only)**: `[5.9089, 3.0482, 3.8902, 1.25]`

**Confusion Matrix** (rows = true, cols = predicted):

|  | setosa | versicolor | virginica |
|--|--|--|--|
| **setosa** | 16 | 0 | 0 |
| **versicolor** | 0 | 11 | 0 |
| **virginica** | 0 | 1 | 10 |

**Assumptions**: `test_size` not specified in OCR source → sklearn default used
(`test_size=0.25`).

**Plot**: `results/exp1_knn_results.png`

---

## EXP 2 — Preprocessing API Validation

**Goal**: Validate six preprocessing transformers named in the cheat sheet, including
modern replacement of deprecated `Imputer` with `SimpleImputer`.

| Transformer | Result |
|-------------|--------|
| StandardScaler | ✓ Pass |
| Normalizer | ✓ Pass |
| Binarizer | ✓ Pass |
| LabelEncoder | ✓ Pass |
| SimpleImputer | ✓ Pass |
| PolynomialFeatures | ✓ Pass |

**All transformers succeeded**: `True`

**Key checks**:
- `StandardScaler`: training-column means ≈ 0 after transform ✓
- `Normalizer`: row-wise L2 norms ≈ 1 ✓
- `Binarizer`: outputs ∈ {0, 1} ✓
- `LabelEncoder`: integer IDs 0…N-1 in sorted class order; `inverse_transform` correct ✓
- `SimpleImputer(strategy='mean')`: zero missing values after transform ✓
- `PolynomialFeatures(degree=5)`: output column count > input column count ✓

**OCR assumptions**:
- Binarizer threshold OCR text was ambiguous; interpreted as `threshold=0.5`.
- Deprecated `sklearn.preprocessing.Imputer` replaced by `sklearn.impute.SimpleImputer`.

**Plot**: `results/exp2_preprocessing_validation.png`

---

## EXP 3 — Supervised, Unsupervised, and Metric API Validation

**Goal**: Confirm every model family and metric named in the cheat sheet can be
instantiated and evaluated on a task-appropriate dataset.

### 3A — Classification (Iris, random_state=32)

| Estimator | Accuracy |
|-----------|---------|
| SVC_linear | 1.0000 |
| GaussianNB | 0.9737 |
| KNeighborsClassifier | 0.9737 |

### 3B — Regression (Diabetes dataset)

| Metric | Value |
|--------|-------|
| MAE | 41.8869 |
| MSE | 2898.5869 |
| R² | 0.4664 |
| Estimator | LinearRegression (modern defaults) |
| n_train / n_test | 331 / 111 |

### 3C — PCA (n_components=0.95, Iris)

| Property | Value |
|----------|-------|
| Components retained | 2 of 4 |
| Cumulative explained variance | 0.9777 |
| Threshold met (≥0.95) | True |

### 3D — KMeans (n_clusters=3, random_state=8, Iris)

| Metric | Value |
|--------|-------|
| Adjusted Rand Score | 0.7302 |
| Homogeneity Score | 0.7515 |
| V-Measure Score | 0.7582 |
| Unique clusters found | 3 |

**Note**: `random_state=8` from OCR source (medium confidence).

### 3E — Cross-Validation (KNN, 5-fold, Iris)

| Stat | Value |
|------|-------|
| Fold scores | `[0.9666666666666667, 0.9666666666666667, 0.9333333333333333, 0.9333333333333333, 1.0]` |
| Mean CV score | 0.9600 |
| Std | 0.0249 |

**Assumption**: cv=5 (fold count not specified in source).

**Plot**: `results/exp3_model_metric_dashboard.png`

---

## EXP 4 — Hyperparameter Search (GridSearchCV vs RandomizedSearchCV)

**Goal**: Reproduce the KNN hyperparameter-tuning section. Two modes are used:
- **Literal**: OCR-recoverable parameter fragments (`np.arange(1,3)` / `range(1,5)`).
- **Canonical**: Broader, source-consistent range (1–30) for realistic comparison.

| Search Type | Mode | Best n_neighbors | Best CV Score | Test Accuracy |
|-------------|------|-----------------|--------------|--------------|
| GridSearchCV | literal | 1 | 0.9557 | 0.9737 |
| RandomizedSearchCV | literal | 1 | 0.9557 | 0.9737 |
| GridSearchCV | canonical | 10 | 0.9644 | 0.9474 |
| RandomizedSearchCV | canonical | 14 | 0.9644 | 1.0000 |

**Settings**: `random_state_split=32`, `n_iter=8`, `random_state=5` (randomized search),
`cv=5` (documented assumption).

**Note**: Literal randomized search emitted sklearn warning because param support (4)
< n_iter (8); sklearn ran 4 iterations instead — this is expected and documented.

**Plot**: `results/exp4_hyperparameter_search.png`

---

## Summary

| Experiment | Key Outcome | Status |
|------------|-------------|--------|
| EXP 1 — Iris KNN | Test accuracy = 0.9737 (no leakage) | ✓ |
| EXP 2 — Preprocessing | All 6 transformers validated successfully | ✓ |
| EXP 3 — Models/Metrics | Classification, regression, PCA, KMeans, CV all pass | ✓ |
| EXP 4 — Hyper-param search | GridSearch & RandomSearch return valid best estimators | ✓ |

All 87 pytest tests passing (see `tests/`). Full reproducibility ensured via fixed
`random_state` values documented per experiment.
