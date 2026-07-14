# AGENTS.md — Repository Knowledge

## Project Overview
High-confidence reproduction of the Scikit-Learn cheat sheet workflow covering:
- EXP 1: Iris KNN classification (no leakage, random_state=32, n_neighbors=5)
- EXP 2: Preprocessing transformers (StandardScaler, Normalizer, Binarizer, LabelEncoder, SimpleImputer, PolynomialFeatures)
- EXP 3: Supervised/unsupervised model + metric API validation
- EXP 4: GridSearchCV and RandomizedSearchCV for KNN inside a leakage-safe Pipeline

## Directory Layout
- `src/` — Core implementation modules, each with a `run()` function returning a dict
- `exp/` — Thin runners that call `src/` and print results to stdout
- `tests/` — 87 pytest tests (15 for exp1, 20 for exp2, 27 for exp3, 25 for exp4)
- `results/` — JSON artifacts, PNG plots, and RESULTS.md
- `data/` — Data directory (sklearn built-in datasets, no external downloads needed)

## Key Patterns
- Every `src/exp*.py` exports a `run() -> dict` function
- Fixed seeds: `random_state=32` for train/test splits, `random_state=5` for RandomizedSearchCV, `random_state=8` for KMeans (OCR medium-confidence)
- Pipeline pattern used in exp4 to prevent preprocessing leakage inside CV folds
- `SimpleImputer` (sklearn.impute) replaces deprecated `sklearn.preprocessing.Imputer`

## Test Infrastructure
```bash
pytest tests/ -v          # run all 87 tests
python results/generate_plots.py  # regenerate all 4 plots
```

## OCR Ambiguities Logged
- Binarizer threshold: OCR text corrupted → interpreted as 0.5
- Randomized search range: OCR fragment `range(1,5)` used literally; n_iter=8 > support(4) warning is expected
- KMeans random_state=8: medium-confidence OCR extraction
- CV fold count: not specified in source → cv=5 documented as assumption

## Scikit-Learn API Notes
- Use `sklearn.model_selection` (not deprecated `sklearn.cross_validation`)
- Use `sklearn.impute.SimpleImputer` (not `sklearn.preprocessing.Imputer`)
- KMeans: set `n_init='auto'` or explicit integer to suppress version-change warnings
