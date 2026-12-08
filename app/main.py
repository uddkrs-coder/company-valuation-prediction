"""FastAPI interface for the saved company valuation research model."""
import os
import math
from pathlib import Path
from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from src.config import ROOT, FEATURES, TARGET, DATA_PATH

app = FastAPI(title="Valora Company Valuation Prototype")
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(ROOT / "models/Final_Gradient_Boosting_Model.joblib")))

@lru_cache(maxsize=1)
def load_bundle():
    return joblib.load(MODEL_PATH)

def predict_rows(rows):
    if not rows:
        raise ValueError("At least one company record is required.")
    frame = pd.DataFrame(rows).loc[:, FEATURES].apply(pd.to_numeric, errors="raise")
    if any(not math.isfinite(float(value)) for value in frame.to_numpy().ravel()):
        raise ValueError("All financial inputs must be finite numbers.")
    bundle = load_bundle()
    transformed = bundle["model"].predict(frame)
    estimates = bundle["target_transformer"].inverse_transform(transformed.reshape(-1, 1)).ravel()
    if any(not math.isfinite(float(value)) for value in estimates):
        raise ValueError("Model prediction was not finite.")
    return estimates.astype(float).tolist()

@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse((Path(__file__).parent / "index.html").read_text(encoding="utf-8"))

@app.get("/health")
def health():
    try:
        bundle = load_bundle()
        return {"status": "ok", "model_loaded": True, "model": bundle["algorithm"], "target": TARGET, "features": len(FEATURES)}
    except Exception as exc:
        return JSONResponse(status_code=503, content={"status": "error", "model_loaded": False, "detail": str(exc)})

@app.post("/predict")
def predict(payload: dict):
    missing = [feature for feature in FEATURES if feature not in payload]
    if missing:
        raise HTTPException(status_code=400, detail="Missing features: " + ", ".join(missing))
    try:
        result = predict_rows([payload])[0]
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid feature values: {exc}") from exc
    return {"predicted_price_fair_value": result, "target": TARGET}

@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    try:
        frame = pd.read_csv(file.file)
        missing = [feature for feature in FEATURES if feature not in frame]
        if missing:
            raise ValueError("Missing columns: " + ", ".join(missing))
        predictions = predict_rows(frame[FEATURES].to_dict("records"))
    except (ValueError, TypeError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}") from exc
    return {"rows": len(predictions), "target": TARGET, "predictions": predictions}

@lru_cache(maxsize=1)
def company_catalog():
    frame = pd.read_csv(DATA_PATH, usecols=["Stock", "Year", *FEATURES])
    catalog = {}
    for symbol, records in frame.groupby("Stock", sort=True):
        catalog[symbol] = [{"year": int(row["Year"]), "features": {name: float(row[name]) for name in FEATURES}} for row in records.sort_values("Year", ascending=False).to_dict("records")]
    return catalog

@app.get("/companies")
def companies(q: str = ""):
    catalog = company_catalog()
    query = q.strip().casefold()
    names = sorted((name for name in catalog if query in name.casefold()), key=lambda name: (not name.casefold().startswith(query), name))
    return {"total": len(catalog), "matches": len(names), "companies": [{"symbol": name, "years": [record["year"] for record in catalog[name]]} for name in names[:30]]}

@app.get("/companies/{symbol}")
def company(symbol: str):
    records = company_catalog().get(symbol)
    if records is None:
        raise HTTPException(status_code=404, detail="Company not found in the dataset.")
    return {"symbol": symbol, "records": records}
