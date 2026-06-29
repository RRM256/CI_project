# Step 6 - collect and compare all results.
# Reads the JSON files saved by steps 2-5 and prints one summary table.
# It also writes a single combined JSON for the chart and report steps.

import json
import os


def collect_results():
    """Read all result files and print a comparison across models."""

    # Read a JSON file if it exists, otherwise return an empty dict
    def load_json(path):
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        print(f"  WARNING: {path} not found - run the previous steps first.")
        return {}

    classification = load_json("results/classification_results.json")
    regression     = load_json("results/regression_results.json")
    clustering     = load_json("results/clustering_results.json")
    neural_network = load_json("results/neural_network_results.json")

    # Classification summary
    print("=" * 60)
    print("CLASSIFICATION  (Wine dataset - higher = better)")
    print("=" * 60)
    print(f"  {'Model':<22} {'Accuracy':>10} {'F1 Score':>10}")
    print(f"  {'-'*22} {'-'*10} {'-'*10}")
    for model_name, metrics in {**classification, **neural_network}.items():
        print(f"  {model_name:<22} {metrics['accuracy']:>10.4f} {metrics['f1']:>10.4f}")
    print()

    # Regression summary
    print("=" * 60)
    print("REGRESSION  (Linnerud dataset - R2 closer to 1 = better)")
    print("=" * 60)
    for model_name, target_metrics in regression.items():
        print(f"  {model_name}:")
        for target, m in target_metrics.items():
            print(f"    {target:<8} MAE={m['MAE']:.2f}  MSE={m['MSE']:.2f}  R2={m['R2']:.3f}")
    print()

    # Clustering summary
    print("=" * 60)
    print("CLUSTERING  (Wine data - silhouette closer to 1 = better)")
    print("=" * 60)
    for model_name, m in clustering.items():
        print(f"  {model_name}: Inertia={m['inertia']:.2f}  "
              f"Silhouette={m['silhouette_score']:.4f}")
    print()

    # Save combined results
    combined = {
        "classification": classification,
        "neural_network": neural_network,
        "regression"    : regression,
        "clustering"    : clustering,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/all_results.json", "w") as f:
        json.dump(combined, f, indent=2)
    print("Combined results saved to results/all_results.json\n")

    return combined


if __name__ == "__main__":
    collect_results()
