"""Reproduce the final two models from the frozen processed dataset.

This follows the final recovery cell in the Stage 3 comparison notebook.
Earlier broad benchmark scores are historical results, not regenerated here.
"""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import PowerTransformer, QuantileTransformer
from src.config import DATA_PATH, FEATURES, TARGET
from src.data import load_data
from src.metrics import calculate_metrics

def train(data_path, output):
    frame = load_data(data_path)
    train_frame = frame[frame.Year.between(2012, 2020)].sort_values(["Year", "Stock"])
    test_frame = frame[frame.Year.between(2021, 2022)].copy()
    if len(train_frame) != 15018 or len(test_frame) != 3492:
        raise ValueError("Expected 15,018 training and 3,492 test records for this release.")
    X = train_frame[FEATURES]
    y = train_frame[TARGET].to_numpy()
    target_transformer = PowerTransformer(method="yeo-johnson", standardize=True)
    transformed_y = target_transformer.fit_transform(y.reshape(-1, 1)).ravel()
    quantile = QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution="normal", random_state=42)
    knn_X = quantile.fit_transform(X)
    models = {
        "Gradient_Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=2, loss="huber", min_samples_leaf=10, random_state=42),
        "KNN": KNeighborsRegressor(n_neighbors=3, weights="distance", n_jobs=-1),
    }
    output = Path(output)
    (output / "models").mkdir(parents=True, exist_ok=True)
    (output / "results").mkdir(parents=True, exist_ok=True)
    results = []
    predictions = test_frame[["Year", "Stock"]].copy()
    predictions["Actual"] = test_frame[TARGET].to_numpy()
    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        transformer = quantile if name == "KNN" else None
        model.fit(knn_X if transformer else X, transformed_y)
        test_X = transformer.transform(test_frame[FEATURES]) if transformer else test_frame[FEATURES]
        estimate = target_transformer.inverse_transform(model.predict(test_X).reshape(-1, 1)).ravel()
        bundle = dict(model=model, feature_transformer=transformer, target_transformer=target_transformer, features=FEATURES, target=TARGET, algorithm="KNN Regressor" if transformer else "Gradient Boosting Regressor", parameters=model.get_params())
        joblib.dump(bundle, output / "models" / f"Final_{name}_Model.joblib")
        predictions[f"{name}_Predicted"] = estimate
        results.append({"Model": "KNN (k=3)" if transformer else "Gradient Boosting", **calculate_metrics(test_frame[TARGET], estimate)})
    predictions = predictions[["Year", "Stock", "Actual", "KNN_Predicted", "Gradient_Boosting_Predicted"]]
    predictions.to_csv(output / "results" / "Actual_vs_Predicted.csv", index=False)
    comparison = pd.DataFrame(results)
    comparison.to_csv(output / "results" / "Final_Model_Comparison.csv", index=False)
    print(comparison.to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    train(args.data, args.output)
