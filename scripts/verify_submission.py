"""Meaningful data, saved-model and API checks for the final release."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import io
import json
import tempfile
import warnings
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from src.config import ROOT, FEATURES, TARGET
from src.data import load_data
from src.metrics import calculate_metrics
from prepare_data import prepare

def main():
    data = load_data()
    assert len(data) == 18510 and data.Stock.nunique() == 1766
    test = data[data.Year.between(2021, 2022)]
    archived = pd.read_csv(ROOT / "results/Actual_vs_Predicted.csv")
    assert test[["Year", "Stock"]].reset_index(drop=True).equals(archived[["Year", "Stock"]])
    expected = pd.read_csv(ROOT / "results/Final_Model_Comparison.csv").set_index("Model")
    checks = []
    for stem, label, column in [("Gradient_Boosting", "Gradient Boosting", "Gradient_Boosting_Predicted"), ("KNN", "KNN (k=3)", "KNN_Predicted")]:
        bundle = joblib.load(ROOT / f"models/Final_{stem}_Model.joblib")
        X = test[FEATURES]
        if bundle["feature_transformer"] is not None:
            X = bundle["feature_transformer"].transform(X)
        predictions = bundle["target_transformer"].inverse_transform(bundle["model"].predict(X).reshape(-1, 1)).ravel()
        assert np.allclose(predictions, archived[column], rtol=1e-10, atol=1e-10)
        for metric, value in calculate_metrics(archived.Actual, predictions).items():
            assert np.isclose(value, expected.loc[label, metric], rtol=1e-8, atol=1e-8)
        checks.append(f"{label}: all 3,492 saved predictions and six metrics match")
    with tempfile.TemporaryDirectory() as directory:
        rebuilt = Path(directory) / "processed.csv"
        prepare(ROOT / "data/raw/nsestockhistoricalratios.csv", rebuilt)
        restored = pd.read_csv(rebuilt)
        assert data[["Year", "Stock"]].equals(restored[["Year", "Stock"]])
        cols = data.select_dtypes("number").columns
        assert np.allclose(data[cols], restored[cols], rtol=1e-10, atol=1e-10)
    checks.append("Raw-to-processed dataset reconstruction matches all numeric values")
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["model_loaded"]
        assert client.get("/companies?q=RELIANCE").json()["total"] == 1766
        selected = client.get("/companies/RELIANCE").json()["records"][0]
        payload = selected["features"]
        result = client.post("/predict", json=payload)
        assert result.status_code == 200
        assert np.isfinite(result.json()["predicted_price_fair_value"])
        csv = pd.DataFrame([payload, payload]).to_csv(index=False)
        batch = client.post("/predict-csv", files={"file": ("sample.csv", csv, "text/csv")})
        assert batch.status_code == 200 and batch.json()["rows"] == 2
        assert np.allclose(batch.json()["predictions"], [result.json()["predicted_price_fair_value"]]*2)
        assert client.post("/predict", json={}).status_code == 400
        assert client.post("/predict", json={**payload, FEATURES[0]: "invalid"}).status_code == 400
        assert client.post("/predict-csv", files={"file": ("bad.csv", "a\n1\n", "text/csv")}).status_code == 400
        assert client.get("/companies/NOT_A_SYMBOL").status_code == 404
        demo = {"symbol": "RELIANCE", "year": selected["year"], "prediction": result.json()["predicted_price_fair_value"]}
    checks.append("API: home, health, company lookup, single/CSV predictions and invalid inputs pass")
    report = {"checks": checks, "demo": demo, "status": "passed"}
    (ROOT / "results/release_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
