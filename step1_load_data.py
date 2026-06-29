# Step 1 - load and explore the datasets.
# We use two datasets from scikit-learn:
#   Wine     - 178 samples, 13 features, 3 classes
#   Linnerud - 20 samples, 3 exercise inputs, 3 body measurements
# Here we just print some basic info about each one.

from sklearn.datasets import load_wine, load_linnerud
import pandas as pd


def load_and_explore():
    """Load both datasets and print a short summary of each."""

    # Wine dataset
    wine = load_wine(as_frame=True)   # as_frame=True gives us a pandas DataFrame

    print("=" * 50)
    print("WINE DATASET  (classification, clustering, neural network)")
    print("=" * 50)
    print(f"  Samples   : {wine.data.shape[0]}")
    print(f"  Features  : {wine.data.shape[1]}")
    print(f"  Classes   : {list(wine.target_names)}")
    print()
    print("  First 3 rows:")
    print(wine.data.head(3).to_string())
    print()

    # Linnerud dataset (has 3 outputs, so it is multi-output regression)
    # Inputs : Chins, Situps, Jumps
    # Outputs: Weight, Waist, Pulse
    linnerud = load_linnerud(as_frame=True)

    print("=" * 50)
    print("LINNERUD DATASET  (regression)")
    print("=" * 50)
    print(f"  Samples     : {linnerud.data.shape[0]}")
    print(f"  Input features  : {list(linnerud.feature_names)}")
    print(f"  Output targets  : {list(linnerud.target_names)}")
    print()
    print("  First 3 rows (inputs):")
    print(linnerud.data.head(3).to_string())
    print()
    print("  First 3 rows (outputs):")
    print(linnerud.target.head(3).to_string())
    print()

    # Return both datasets so other steps can reuse them
    return wine, linnerud


if __name__ == "__main__":
    load_and_explore()
