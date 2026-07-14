"""Experiment 1 runner: executes Iris KNN pipeline and saves results to results/."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from exp1_iris_knn import run


def main() -> dict:
    """Run experiment 1 and persist all outputs to results/."""
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    results = run()

    # Persist JSON results
    out_json = results_dir / "exp1_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Confusion matrix heatmap
    cm = np.array(results["confusion_matrix"])
    classes = results["classes"]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(classes)),
        yticks=range(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=f"Exp 1: KNN Confusion Matrix (Accuracy={results['accuracy']:.4f})",
        ylabel="True label",
        xlabel="Predicted label",
    )
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    plt.tight_layout()
    fig.savefig(results_dir / "exp1_confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"Experiment 1 complete. Accuracy: {results['accuracy']:.4f}")
    print(f"Results saved to {results_dir}")
    return results


if __name__ == "__main__":
    main()
