"""Recompute metrics from the saved test predictions without training."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import RESULTS_DIR, TARGET
from src.data import load_data
from src.metrics import calculate_metrics

def evaluate(path):
    predictions = pd.read_csv(path)
    data = load_data()
    baseline = float(data.loc[data.Year.between(2012, 2020), TARGET].median())
    report = {name: calculate_metrics(predictions.Actual, predictions[column]) for name, column in [("Gradient Boosting", "Gradient_Boosting_Predicted"), ("KNN", "KNN_Predicted")]}
    report["Median baseline"] = calculate_metrics(predictions.Actual, np.full(len(predictions), baseline))
    report["test_records"] = len(predictions)
    report["baseline_prediction"] = baseline
    print(json.dumps(report, indent=2, allow_nan=False))
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=RESULTS_DIR / "Actual_vs_Predicted.csv")
    evaluate(parser.parse_args().predictions)
