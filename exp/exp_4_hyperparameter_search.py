"""Experiment 4 runner: executes hyperparameter search and saves results to results/."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from exp4_hyperparameter_search import run


def main() -> dict:
    """Run experiment 4 and persist all outputs to results/."""
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    results = run()

    # Persist JSON
    out_json = results_dir / "exp4_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Comparison plot
    searches = results["searches"]
    labels = [f"{s['search_type']}\n({s['mode']})" for s in searches]
    cv_scores = [s["best_cv_score"] for s in searches]
    test_accs = [s.get("test_accuracy", 0.0) for s in searches]
    best_k = [s["best_params"]["knn__n_neighbors"] for s in searches]

    x = np.arange(len(labels))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(x - width / 2, cv_scores, width, label="Best CV Score", color="#3498db")
    axes[0].bar(x + width / 2, test_accs, width, label="Test Accuracy", color="#2ecc71")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_title("Exp 4: Hyperparameter Search — CV Score vs Test Accuracy")
    axes[0].set_ylabel("Score")
    axes[0].legend()

    axes[1].bar(x, best_k, color="#e74c3c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_title("Exp 4: Best n_neighbors per Search Strategy")
    axes[1].set_ylabel("n_neighbors")
    for i, k_val in enumerate(best_k):
        axes[1].text(i, k_val + 0.1, str(k_val), ha="center", fontsize=10)

    plt.tight_layout()
    fig.savefig(results_dir / "exp4_hyperparameter_search.png", dpi=150)
    plt.close(fig)

    print("Experiment 4 complete.")
    print(f"Results saved to {results_dir}")
    return results


if __name__ == "__main__":
    main()
