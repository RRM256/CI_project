# Computational Intelligence - ML Project

## What this project does

This project trains and compares several machine learning models on two datasets:

- **Wine dataset**: classify the type of wine (3 classes) from 13 chemical features
- **Linnerud dataset**: predict body measurements from exercise data

## Models used

| Task | Model |
|------|-------|
| Classification | Random Forest, Support Vector Machine (SVM) |
| Regression | Ridge Regression, Gradient Boosting |
| Clustering | K-Means |
| Neural Network | MLP Classifier |

## How to run

```bash
# Step 1: install the required packages (only once)
pip install -r requirements.txt

# Step 2: run the whole project
python run_all.py
```

After running, check:
- **figures/**: saved charts
- **report/report.html**: open it in any browser to see the full report

## File overview

| File | What it does |
|------|-------------|
| `step1_load_data.py` | Loads and prints basic info about both datasets |
| `step2_classification.py` | Trains Random Forest + SVM on Wine data |
| `step3_regression.py` | Trains Ridge + Gradient Boosting on Linnerud data |
| `step4_clustering.py` | Runs K-Means clustering on Wine data |
| `step5_neural_network.py` | Trains MLP neural network on Wine data |
| `step6_evaluate.py` | Collects all results into a summary table |
| `step7_visualize.py` | Creates and saves comparison charts |
| `run_all.py` | Runs all steps above in order |
