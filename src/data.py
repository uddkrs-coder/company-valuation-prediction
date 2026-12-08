import numpy as np
import pandas as pd
from .config import DATA_PATH, FEATURES, TARGET

def load_data(path=DATA_PATH):
    frame = pd.read_csv(path, low_memory=False)
    frame.columns = frame.columns.str.strip()
    required = ["Year", "Stock", *FEATURES, TARGET]
    absent = sorted(set(required) - set(frame.columns))
    if absent:
        raise ValueError(f"Missing columns: {absent}")
    for name in ["Year", *FEATURES, TARGET]:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    if not np.isfinite(frame[["Year", *FEATURES, TARGET]].to_numpy()).all():
        raise ValueError("The modeling data must contain finite numbers.")
    if frame.duplicated(["Year", "Stock"]).any():
        raise ValueError("Duplicate stock-year identifiers found.")
    frame["Year"] = frame["Year"].astype(int)
    return frame
