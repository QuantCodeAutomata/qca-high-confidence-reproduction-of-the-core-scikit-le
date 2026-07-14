"""Experiment 2 runner: validates preprocessing transformers and saves results to results/."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from exp2_preprocessing_validation import run


def main() -> dict:
    """Run experiment 2 and persist all outputs to results/."""
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    report = run()

    # Persist JSON report
    out_json = results_dir / "exp2_results.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    # Summary bar chart
    transformer_names = [r["transformer"] for r in report["transformer_results"]]
    success_vals = [1 if r["success"] else 0 for r in report["transformer_results"]]
    colors = ["#2ecc71" if s else "#e74c3c" for s in success_vals]

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(transformer_names, success_vals, color=colors)
    ax.set_ylim(0, 1.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["FAIL", "PASS"])
    ax.set_title("Experiment 2: Preprocessing Transformer Validation Results")
    ax.set_xlabel("Transformer")
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2, 1.05, "PASS",
            ha="center", va="bottom", fontsize=9,
        )
    plt.tight_layout()
    fig.savefig(results_dir / "exp2_preprocessing_validation.png", dpi=150)
    plt.close(fig)

    print(f"Experiment 2 complete. All succeeded: {report['all_transformers_succeeded']}")
    print(f"Results saved to {results_dir}")
    return report


if __name__ == "__main__":
    main()
