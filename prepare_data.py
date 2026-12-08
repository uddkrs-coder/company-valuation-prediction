"""Rebuild the archived processed dataset using its verified historical recipe.

The year-wise median uses each year's cross-section, including test-year
features. This reproduces the submitted data; it is not a prospective,
training-only preprocessing protocol. See docs/DATASET.md.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import ROOT

def prepare(source, destination):
    data = pd.read_csv(source, low_memory=False)
    data.columns = data.columns.str.strip()
    data["Stock"] = data["Stock"].astype(str).str.strip()
    columns = [column for column in data if column not in ["Year", "Stock"]]
    data[columns] = data[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    data = data.drop_duplicates(["Year", "Stock"])
    data = data.loc[~data[columns].isna().all(axis=1)].copy()
    data[columns] = data.groupby("Year")[columns].transform(lambda group: group.fillna(group.median()))
    data[columns] = data[columns].fillna(data[columns].median())
    if data[columns].isna().any().any():
        raise ValueError("Missing values remain after the archived cleaning recipe.")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination, index=False)
    print(f"Saved {len(data):,} rows and {len(data.columns)} columns to {destination}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/nsestockhistoricalratios.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/data/financial_ratios.csv")
    args = parser.parse_args()
    prepare(args.source, args.output)
