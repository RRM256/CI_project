# Step 5 - neural network (MLP classifier).
# An MLP is a simple neural network with:
#   input layer  - one neuron per feature (13 here)
#   hidden layers
#   output layer - one neuron per class (3 here)
# We train it on Wine data so we can compare it with Random Forest and SVM.
# hidden_layer_sizes=(64, 32) means two hidden layers of 64 and 32 neurons.
# activation='relu' means each neuron outputs 0 for negative input, else the input.

import json
import os
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)


def run_neural_network():
    """Train an MLP neural network on Wine data and return the metrics."""

    # Load Wine data
    wine = load_wine(as_frame=True)
    X = wine.data
    y = wine.target

    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale the features. Neural networks are very sensitive to scale.
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Build and train the MLP. max_iter=500 allows up to 500 training passes.
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=500,
        random_state=42
    )
    mlp.fit(X_train_s, y_train)

    # Predict and evaluate
    mlp_pred = mlp.predict(X_test_s)

    print("=" * 50)
    print("MLP NEURAL NETWORK - Classification Report")
    print("=" * 50)
    print(classification_report(y_test, mlp_pred, target_names=wine.target_names))

    results = {
        "MLP Neural Network": {
            "accuracy" : round(accuracy_score(y_test, mlp_pred), 4),
            "precision": round(precision_score(y_test, mlp_pred, average="macro"), 4),
            "recall"   : round(recall_score(y_test, mlp_pred, average="macro"), 4),
            "f1"       : round(f1_score(y_test, mlp_pred, average="macro"), 4),
            "confusion_matrix": confusion_matrix(y_test, mlp_pred).tolist(),
        }
    }

    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/neural_network_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to results/neural_network_results.json\n")

    return results


if __name__ == "__main__":
    run_neural_network()
