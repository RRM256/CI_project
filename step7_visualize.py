# Step 7 - create the charts and save them as PNG files.
# Three charts:
#   1. classification accuracy (RF vs SVM vs MLP)
#   2. regression MAE per model and target
#   3. clustering silhouette score
# All files go into the figures/ folder.

import json
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend, so no windows pop up


def run_visualization():
    """Load the results and build the comparison charts."""

    # Load combined results
    results_path = "results/all_results.json"
    if not os.path.exists(results_path):
        print("ERROR: results/all_results.json not found. Run step6_evaluate.py first.")
        return

    with open(results_path) as f:
        data = json.load(f)

    os.makedirs("figures", exist_ok=True)

    # Simple, clean chart style
    plt.rcParams.update({
        "font.family"    : "sans-serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    COLORS = ["#4C72B0", "#DD8452", "#55A868"]   # blue, orange, green

    # Chart 1 - classification accuracy
    clf_data = {**data["classification"], **data["neural_network"]}
    model_names = list(clf_data.keys())
    accuracies  = [clf_data[m]["accuracy"] for m in model_names]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(model_names, accuracies, color=COLORS[:len(model_names)], width=0.5)

    # Write the value on top of each bar
    for bar, val in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Classification Accuracy Comparison (Wine dataset)", fontsize=13, fontweight="bold")
    ax.axhline(1.0, color="gray", linewidth=0.8, linestyle="--", label="Perfect (1.0)")
    ax.legend()

    fig.tight_layout()
    fig.savefig("figures/chart1_classification_accuracy.png", dpi=150)
    plt.close(fig)
    print("Saved: figures/chart1_classification_accuracy.png")

    # Chart 2 - regression MAE per target
    reg_data    = data["regression"]
    reg_models  = list(reg_data.keys())

    # Target names: Weight, Waist, Pulse
    target_names = list(reg_data[reg_models[0]].keys())

    # One group of bars per target
    n_models  = len(reg_models)
    n_targets = len(target_names)
    import numpy as np
    x = np.arange(n_targets)
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, model in enumerate(reg_models):
        maes = [reg_data[model][t]["MAE"] for t in target_names]
        offset = (i - n_models / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, maes, bar_width, label=model, color=COLORS[i])
        for bar, val in zip(bars, maes):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.2,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(target_names)
    ax.set_ylabel("Mean Absolute Error (lower = better)")
    ax.set_title("Regression MAE per Target (Linnerud dataset)", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/chart2_regression_mae.png", dpi=150)
    plt.close(fig)
    print("Saved: figures/chart2_regression_mae.png")

    # Chart 3 - clustering silhouette score
    clust_data    = data["clustering"]
    clust_names   = list(clust_data.keys())
    silhouettes   = [clust_data[m]["silhouette_score"] for m in clust_names]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(clust_names, silhouettes, color=COLORS[:len(clust_names)], width=0.4)
    for bar, val in zip(bars, silhouettes):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Silhouette Score (higher = better, max 1.0)")
    ax.set_title("Clustering Quality (Wine dataset)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig("figures/chart3_clustering_silhouette.png", dpi=150)
    plt.close(fig)
    print("Saved: figures/chart3_clustering_silhouette.png\n")


if __name__ == "__main__":
    run_visualization()
