"""Generate visualisation plots for all four experiments and save to results/."""

import sys
import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS = pathlib.Path(__file__).parent
sys.path.insert(0, str(RESULTS.parent / "src"))

sns.set_theme(style="whitegrid", palette="muted")

# ---------------------------------------------------------------------------
# EXP 1 — KNN Iris confusion matrix + accuracy bar
# ---------------------------------------------------------------------------
def plot_exp1() -> None:
    with open(RESULTS / "exp1_results.json") as f:
        r = json.load(f)

    cm = r["confusion_matrix"]   # list-of-lists
    classes = r["classes"]
    acc = r["accuracy"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Confusion matrix heat-map
    ax = axes[0]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title("EXP 1 — KNN (k=5) Confusion Matrix\nIris Test Set (random_state=32)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    # Accuracy bar
    ax2 = axes[1]
    ax2.bar(["KNN (k=5)"], [acc], color="#4C72B0", width=0.4)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Accuracy")
    ax2.set_title("EXP 1 — Test Accuracy\n(Iris, random_state=32)")
    ax2.text(0, acc + 0.01, f"{acc:.4f}", ha="center", fontsize=12)

    fig.tight_layout()
    out = RESULTS / "exp1_knn_results.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# EXP 2 — Preprocessing validation success summary
# ---------------------------------------------------------------------------
def plot_exp2() -> None:
    with open(RESULTS / "exp2_results.json") as f:
        r = json.load(f)

    records = r["transformer_results"]   # list of dicts
    names = [rec["transformer"] for rec in records]
    successes = [int(rec["success"]) for rec in records]

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#55A868" if s else "#C44E52" for s in successes]
    bars = ax.barh(names, successes, color=colors)
    ax.set_xlim(0, 1.3)
    ax.set_xlabel("Success (1 = pass)")
    ax.set_title("EXP 2 — Preprocessing Transformer Validation")
    for bar, s in zip(bars, successes):
        label = "✓ Pass" if s else "✗ Fail"
        ax.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=10)
    fig.tight_layout()
    out = RESULTS / "exp2_preprocessing_validation.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# EXP 3 — Model/metric overview dashboard
# ---------------------------------------------------------------------------
def plot_exp3() -> None:
    with open(RESULTS / "exp3_results.json") as f:
        r = json.load(f)

    clf_models = r["classification"]["models"]
    reg = r["regression"]
    pca = r["pca"]
    km = r["kmeans"]
    cv = r["cross_validation"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # --- (1) Classification accuracy ---
    ax = axes[0, 0]
    model_names = list(clf_models.keys())
    accs = [clf_models[n]["accuracy"] for n in model_names]
    ax.bar(model_names, accs, color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("EXP 3 — Classification Accuracy (Iris)")
    for i, v in enumerate(accs):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    # --- (2) PCA explained variance ---
    ax2 = axes[0, 1]
    evr = pca["explained_variance_ratio"]
    cumsum = np.cumsum(evr)
    ax2.bar(range(1, len(evr) + 1), evr, label="Per-component", color="#4C72B0")
    ax2.plot(range(1, len(evr) + 1), cumsum, "o-", color="#DD8452", label="Cumulative")
    ax2.axhline(0.95, linestyle="--", color="gray", linewidth=0.8, label="0.95 threshold")
    ax2.set_xlabel("Principal Component")
    ax2.set_ylabel("Explained Variance Ratio")
    ax2.set_title("EXP 3 — PCA (n_components=0.95, Iris)")
    ax2.legend(fontsize=8)

    # --- (3) Regression metrics ---
    ax3 = axes[1, 0]
    metrics = ["MAE", "MSE", "R²"]
    values = [reg["mae"], reg["mse"], reg["r2"]]
    ax3.bar(metrics, values, color=["#4C72B0", "#DD8452", "#55A868"])
    ax3.set_title("EXP 3 — LinearRegression (Diabetes)")
    ax3.set_ylabel("Metric value")
    for i, v in enumerate(values):
        ax3.text(i, v * 1.02, f"{v:.3f}", ha="center", fontsize=9)

    # --- (4) Cross-validation fold scores ---
    ax4 = axes[1, 1]
    fold_scores = cv["fold_scores"]
    folds = [f"Fold {i+1}" for i in range(len(fold_scores))]
    ax4.bar(folds, fold_scores, color="#4C72B0", alpha=0.8)
    ax4.axhline(cv["mean_score"], linestyle="--", color="#DD8452",
                label=f'Mean = {cv["mean_score"]:.3f}')
    ax4.set_ylim(0.8, 1.05)
    ax4.set_ylabel("CV Score")
    ax4.set_title("EXP 3 — KNN Cross-Validation (5-fold, Iris)")
    ax4.legend(fontsize=9)

    fig.suptitle("EXP 3 — Supervised / Unsupervised / Metric API Validation", fontsize=13)
    fig.tight_layout()
    out = RESULTS / "exp3_model_metric_dashboard.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# EXP 4 — Hyperparameter search comparison
# ---------------------------------------------------------------------------
def plot_exp4() -> None:
    with open(RESULTS / "exp4_results.json") as f:
        r = json.load(f)

    searches = r["searches"]
    labels = [f"{s['search_type']}\n({s['mode']})" for s in searches]
    cv_scores = [s["best_cv_score"] for s in searches]
    test_accs = [s["test_accuracy"] for s in searches]
    best_k = [s["best_params"].get("knn__n_neighbors", 0) for s in searches]

    x = np.arange(len(labels))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # CV vs test scores
    ax = axes[0]
    ax.bar(x - width / 2, cv_scores, width, label="Best CV Score", color="#4C72B0")
    ax.bar(x + width / 2, test_accs, width, label="Test Accuracy", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("EXP 4 — CV vs Test Accuracy by Search Method")
    ax.legend(fontsize=9)
    for i, (cv_s, ts) in enumerate(zip(cv_scores, test_accs)):
        ax.text(i - width / 2, cv_s + 0.002, f"{cv_s:.3f}", ha="center", fontsize=7)
        ax.text(i + width / 2, ts + 0.002, f"{ts:.3f}", ha="center", fontsize=7)

    # Best k
    ax2 = axes[1]
    ax2.bar(x, best_k, color="#DD8452")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Best n_neighbors")
    ax2.set_title("EXP 4 — Best n_neighbors by Search Method")
    for i, k in enumerate(best_k):
        ax2.text(i, k + 0.1, str(k), ha="center", fontsize=10)

    fig.suptitle("EXP 4 — KNN Hyperparameter Search (GridSearch vs RandomSearch)", fontsize=12)
    fig.tight_layout()
    out = RESULTS / "exp4_hyperparameter_search.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_exp1()
    plot_exp2()
    plot_exp3()
    plot_exp4()
    print("All plots generated.")
