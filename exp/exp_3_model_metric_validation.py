"""Experiment 3 runner: validates model and metric APIs and saves results to results/."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from exp3_model_metric_validation import run


def main() -> dict:
    """Run experiment 3 and persist all outputs to results/."""
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    results = run()

    # Persist JSON
    out_json = results_dir / "exp3_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Plot 1: Classification accuracies + PCA explained variance
    clf_models = results["classification"]["models"]
    names = list(clf_models.keys())
    accs = [clf_models[n]["accuracy"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(names, accs, color=["#3498db", "#2ecc71", "#e74c3c"])
    axes[0].set_ylim(0, 1.15)
    axes[0].set_title("Exp 3: Classification Model Accuracies (Iris)")
    axes[0].set_ylabel("Accuracy")
    for i, (name, acc) in enumerate(zip(names, accs)):
        axes[0].text(i, acc + 0.02, f"{acc:.3f}", ha="center", fontsize=10)

    pca = results["pca"]
    evr = pca["explained_variance_ratio"]
    axes[1].bar(range(1, len(evr) + 1), evr, color="#9b59b6")
    axes[1].axhline(
        y=sum(evr), color="red", linestyle="--",
        label=f"Cumulative: {sum(evr):.3f}",
    )
    axes[1].set_title("Exp 3: PCA Explained Variance Ratio (Iris, n_components=0.95)")
    axes[1].set_xlabel("Component")
    axes[1].set_ylabel("Explained Variance Ratio")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(results_dir / "exp3_model_metric_validation.png", dpi=150)
    plt.close(fig)

    # Plot 2: KMeans clustering metrics
    k = results["kmeans"]
    metrics = {
        "ARI": k["adjusted_rand_score"],
        "Homogeneity": k["homogeneity_score"],
        "V-Measure": k["v_measure_score"],
    }
    fig2, ax = plt.subplots(figsize=(6, 4))
    ax.bar(metrics.keys(), metrics.values(), color=["#1abc9c", "#f39c12", "#e74c3c"])
    ax.set_ylim(0, 1.15)
    ax.set_title("Exp 3: KMeans Clustering Metrics (Iris, k=3)")
    ax.set_ylabel("Score")
    for i, (mname, val) in enumerate(metrics.items()):
        ax.text(i, val + 0.02, f"{val:.3f}", ha="center", fontsize=10)
    plt.tight_layout()
    fig2.savefig(results_dir / "exp3_kmeans_metrics.png", dpi=150)
    plt.close(fig2)

    print("Experiment 3 complete.")
    print(f"Results saved to {results_dir}")
    return results


if __name__ == "__main__":
    main()
