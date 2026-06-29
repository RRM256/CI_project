# Step 3 - regression on the Linnerud dataset.
# We train two models:
#   Ridge Regression  - linear model with regularization
#   Gradient Boosting - builds trees one by one, each fixing the last one
# Inputs : Chins, Situps, Jumps
# Outputs: Weight, Waist, Pulse
# Metrics: MAE (average error), MSE (penalizes big errors), R2 (explained variance).

import json
import os
from sklearn.datasets import load_linnerud
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


def run_regression():
    """Train Ridge and Gradient Boosting on Linnerud data and return metrics."""

    # Load data
    linnerud = load_linnerud(as_frame=True)
    X = linnerud.data      # 3 exercise inputs
    Y = linnerud.target    # 3 body measurements

    # Split into train and test
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.25, random_state=42
    )

    # Scale the inputs
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    results = {}

    target_names = linnerud.target_names   # ['Weight', 'Waist', 'Pulse']

    # Ridge can predict all 3 targets with one model. alpha controls the penalty.
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_s, Y_train)
    ridge_pred = ridge.predict(X_test_s)

    print("=" * 50)
    print("RIDGE REGRESSION - Results per target")
    print("=" * 50)
    ridge_metrics = {}
    for i, target in enumerate(target_names):
        mae  = mean_absolute_error(Y_test.iloc[:, i], ridge_pred[:, i])
        mse  = mean_squared_error(Y_test.iloc[:, i], ridge_pred[:, i])
        r2   = r2_score(Y_test.iloc[:, i], ridge_pred[:, i])
        print(f"  {target}: MAE={mae:.2f}, MSE={mse:.2f}, R2={r2:.3f}")
        ridge_metrics[target] = {"MAE": round(mae, 3), "MSE": round(mse, 3), "R2": round(r2, 3)}
    results["Ridge Regression"] = ridge_metrics
    print()

    # Gradient Boosting handles one output at a time, so we train one model per target.
    print("=" * 50)
    print("GRADIENT BOOSTING - Results per target")
    print("=" * 50)
    gb_metrics = {}
    for i, target in enumerate(target_names):
        y_train_col = Y_train.iloc[:, i]
        y_test_col  = Y_test.iloc[:, i]

        gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb.fit(X_train_s, y_train_col)
        gb_pred_col = gb.predict(X_test_s)

        mae = mean_absolute_error(y_test_col, gb_pred_col)
        mse = mean_squared_error(y_test_col, gb_pred_col)
        r2  = r2_score(y_test_col, gb_pred_col)
        print(f"  {target}: MAE={mae:.2f}, MSE={mse:.2f}, R2={r2:.3f}")
        gb_metrics[target] = {"MAE": round(mae, 3), "MSE": round(mse, 3), "R2": round(r2, 3)}
    results["Gradient Boosting"] = gb_metrics
    print()

    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/regression_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to results/regression_results.json\n")

    return results


if __name__ == "__main__":
    run_regression()
