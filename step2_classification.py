# Step 2 - classification on the Wine dataset.
# We train two models and compare them:
#   Random Forest - many decision trees that vote
#   SVM           - finds a boundary between the classes
# Goal: predict the wine type (0, 1 or 2) from 13 features.
# We use 80% of the data for training and 20% for testing.

import json
import os
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)


def run_classification():
    """Train Random Forest and SVM on Wine data and return their metrics."""

    # Load data
    wine = load_wine(as_frame=True)
    X = wine.data       # 13 chemical features
    y = wine.target     # labels: 0, 1 or 2

    # Split into train and test (random_state keeps the split the same every run)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale the features. SVM needs this because it cares about distance.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    results = {}

    # Random Forest (trees do not need scaling, so we use the raw data)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    print("=" * 50)
    print("RANDOM FOREST - Classification Report")
    print("=" * 50)
    print(classification_report(y_test, rf_pred, target_names=wine.target_names))

    results["Random Forest"] = {
        "accuracy" : round(accuracy_score(y_test, rf_pred), 4),
        "precision": round(precision_score(y_test, rf_pred, average="macro"), 4),
        "recall"   : round(recall_score(y_test, rf_pred, average="macro"), 4),
        "f1"       : round(f1_score(y_test, rf_pred, average="macro"), 4),
        "confusion_matrix": confusion_matrix(y_test, rf_pred).tolist(),
    }

    # SVM with an RBF kernel (works on non-linear boundaries). Needs scaled data.
    svm = SVC(kernel="rbf", random_state=42)
    svm.fit(X_train_scaled, y_train)
    svm_pred = svm.predict(X_test_scaled)

    print("=" * 50)
    print("SVM - Classification Report")
    print("=" * 50)
    print(classification_report(y_test, svm_pred, target_names=wine.target_names))

    results["SVM"] = {
        "accuracy" : round(accuracy_score(y_test, svm_pred), 4),
        "precision": round(precision_score(y_test, svm_pred, average="macro"), 4),
        "recall"   : round(recall_score(y_test, svm_pred, average="macro"), 4),
        "f1"       : round(f1_score(y_test, svm_pred, average="macro"), 4),
        "confusion_matrix": confusion_matrix(y_test, svm_pred).tolist(),
    }

    # Save the results so the report step can read them later
    os.makedirs("results", exist_ok=True)
    with open("results/classification_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to results/classification_results.json\n")

    return results


if __name__ == "__main__":
    run_classification()
