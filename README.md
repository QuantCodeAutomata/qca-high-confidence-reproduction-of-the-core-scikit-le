# Scikit-Learn Cheat Sheet Reproduction

High-confidence reproduction of the core Scikit-Learn supervised-learning
workflow visible in the OCR-corrupted cheat sheet, covering classification,
preprocessing, model/metric validation, and hyperparameter search.

## Repository Structure

```
.
├── data/                     # Data directory (Iris and other sklearn built-ins)
├── src/                      # Core experiment implementations
│   ├── exp1_iris_knn.py       # EXP 1: Iris KNN pipeline
│   ├── exp2_preprocessing_validation.py  # EXP 2: Preprocessing transformers
│   ├── exp3_model_metric_validation.py   # EXP 3: Models + metrics
│   └── exp4_hyperparameter_search.py     # EXP 4: Grid/Random search
├── exp/                      # Runnable experiment entry-points (call src/)
│   ├── exp_1_iris_knn.py
│   ├── exp_2_preprocessing_validation.py
│   ├── exp_3_model_metric_validation.py
│   └── exp_4_hyperparameter_search.py
├── tests/                    # pytest test suite (87 tests)
│   ├── test_exp1.py
│   ├── test_exp2.py
│   ├── test_exp3.py
│   └── test_exp4.py
├── results/                  # Output artifacts
│   ├── RESULTS.md            # Summary of all experiment findings
│   ├── exp1_results.json
│   ├── exp2_results.json
│   ├── exp3_results.json
│   ├── exp4_results.json
│   ├── exp1_knn_results.png
│   ├── exp2_preprocessing_validation.png
│   ├── exp3_model_metric_dashboard.png
│   ├── exp4_hyperparameter_search.png
│   └── generate_plots.py     # Script that regenerates all plots
├── AGENTS.md                 # Repository-specific knowledge for AI agents
├── README.md
├── requirements.txt
└── .gitignore
```

## Experiments

### EXP 1 — Iris KNN Classification (Core Workflow)
End-to-end pipeline: load Iris → train/test split (random_state=32) → StandardScaler
(fit on X_train only) → KNeighborsClassifier(n_neighbors=5) → accuracy_score.

**Result**: Test accuracy = **0.9737** with no data leakage.

### EXP 2 — Preprocessing API Validation
Six transformers validated: StandardScaler, Normalizer, Binarizer, LabelEncoder,
SimpleImputer (modern replacement for deprecated Imputer), PolynomialFeatures(degree=5).

**Result**: All 6 transformers pass structural and behavioral assertions.

### EXP 3 — Supervised, Unsupervised, and Metric API Validation
- Classification: SVC(kernel='linear'), GaussianNB, KNeighborsClassifier on Iris
- Regression: LinearRegression on Diabetes dataset (R²=0.47)
- PCA: n_components=0.95 → 2 components retained (97.8% variance)
- KMeans: n_clusters=3, ARI=0.73, Homogeneity=0.75
- Cross-validation: 5-fold KNN, mean score=0.96

### EXP 4 — Hyperparameter Search
GridSearchCV and RandomizedSearchCV for KNN in two modes:
- **Literal**: OCR-recoverable ranges (`np.arange(1,3)` / `range(1,5)`)
- **Canonical**: Broader range (1–30) for realistic demonstration

Both search types return valid best estimators within a leakage-safe Pipeline.

## Running the Experiments

```bash
# Install dependencies
pip install -r requirements.txt

# Run all experiments individually
python exp/exp_1_iris_knn.py
python exp/exp_2_preprocessing_validation.py
python exp/exp_3_model_metric_validation.py
python exp/exp_4_hyperparameter_search.py

# Regenerate plots
python results/generate_plots.py

# Run tests
pytest tests/ -v
```

## Environment

- Python 3.10+
- scikit-learn >= 1.2
- numpy >= 1.23
- pandas (optional, for tabular reporting)
- matplotlib, seaborn (for plots)

See `requirements.txt` for the full dependency list.
