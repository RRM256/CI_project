# Step 4 - clustering with K-Means.
# Clustering is unsupervised: we do not give the model the labels.
# It tries to find natural groups on its own.
# How K-Means works:
#   1. place K cluster centers
#   2. assign each sample to the nearest center
#   3. move each center to the mean of its samples
#   4. repeat 2-3 until nothing changes
# We pick K=3 because Wine has 3 classes, but the model does not know that.
# Metrics: inertia (lower = tighter clusters), silhouette (closer to 1 = better).

import json
import os
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np


def run_clustering():
    """Run K-Means on Wine data, then save and return the metrics."""

    # Load Wine data
    wine = load_wine(as_frame=True)
    X = wine.data     # features only - we do not use the labels for clustering
    y = wine.target   # kept only to compare clusters with the real classes

    # Scale the features. K-Means uses distance, so the scale matters.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Run K-Means with K=3. n_init=10 tries 10 starts and keeps the best one.
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    cluster_labels = kmeans.fit_predict(X_scaled)

    # Evaluate
    inertia   = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, cluster_labels)

    print("=" * 50)
    print("K-MEANS CLUSTERING (K=3)")
    print("=" * 50)
    print(f"  Inertia        : {inertia:.2f}")
    print(f"  Silhouette Score: {silhouette:.4f}")

    # Just for comparison: how do the clusters match the real wine classes?
    print("\n  Cluster vs actual wine class distribution:")
    for cluster_id in range(3):
        mask = cluster_labels == cluster_id
        real_classes = y[mask].value_counts().to_dict()
        print(f"    Cluster {cluster_id}: {real_classes}")
    print()

    # Save results
    results = {
        "K-Means": {
            "n_clusters"      : 3,
            "inertia"         : round(inertia, 3),
            "silhouette_score": round(silhouette, 4),
        }
    }
    os.makedirs("results", exist_ok=True)
    with open("results/clustering_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to results/clustering_results.json\n")

    return results


if __name__ == "__main__":
    run_clustering()
