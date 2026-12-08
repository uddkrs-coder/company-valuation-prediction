# AI-Based Company Valuation Prediction System

Udit Deepak, JLU ID 9039, Jagran Lakecity University

I built this project to estimate the dataset's `Price Fair Value` ratio from 18 financial inputs and compare regression approaches. The final interface is called Valora. It supports stock/year lookup, manual entry, CSV inputs and a local prediction API.

## Final result

On 3,492 records from 2021-2022, the saved Gradient Boosting model has MAE **7.4007**, RMSE **295.6005**, R2 **0.0036**, median absolute error **0.5957** and Spearman correlation **0.8360**. The training-median baseline MAE is **8.8703**. These are regression scores, not an accuracy percentage.

The target is numerically identical to `PB Ratio` in all 18,510 cleaned records. This is an educational historical-ratio prototype. The estimate is not a share price in rupees, an independently established intrinsic value or a buy/sell recommendation. The submission interface displays the numeric ratio without applying an overvalued/undervalued threshold.

## Prepare the bundled datasets and models

Clone this repository or download and extract its ZIP. From the project root, run:

```powershell
python scripts/setup_assets.py
```

This verifies and extracts `data-and-models.zip` into `data/raw/`, `data/processed/` and `models/`. The archive keeps the full datasets and both saved models together; the source code remains directly browsable in GitHub.

## Run locally

Use **Python 3.12**. The saved models were created with scikit-learn **1.6.1**; the requirements preserve that version.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. API documentation is at http://127.0.0.1:8000/docs. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` directly instead of activating. Keep the terminal running while using the app.

For macOS/Linux, activate with `source .venv/bin/activate`. Run commands from the repository root.

## Reproduce the results

```powershell
python evaluate.py
python prepare_data.py
python train.py --output reproduced
```

`evaluate.py` scores the archived predictions. `prepare_data.py` reconstructs the historical processed table in `reproduced/data/`. `train.py` trains both final models on 2012-2020 and writes new models/predictions under `reproduced/`, preserving the submission artifacts. It fits the target and KNN transformations on that training period only. See `docs/METHODOLOGY.md` for the earlier validation split and the limitation of the upstream cleaning process.

## Check the API

```powershell
python -m pip install -r requirements-dev.txt
python scripts/verify_submission.py
```

The verification covers saved-model predictions, published metric consistency, raw-to-processed reconstruction, stock lookup, single and CSV predictions, and invalid inputs.

## Docker

```powershell
docker build -t valora-company-valuation .
docker run --rm -p 8000:8000 valora-company-valuation
```

Docker is an optional run method. The native Python flow is sufficient for the project demonstration.

## Files

| Path | Purpose |
|---|---|
| `app/` | Web page and FastAPI endpoints |
| `src/` | Shared feature schema, dataset loading and evaluation |
| `train.py` | Portable final-model training |
| `prepare_data.py` | Historical cleaning recipe |
| `evaluate.py` | Metrics from archived predictions |
| `data/raw/` | Original NSE ratios CSV |
| `data/processed/` | Final 18,510-row table |
| `models/` | Gradient Boosting and KNN bundles |
| `results/` | Predictions, final comparison and verification evidence |
| `notebooks/` | Readable exploration and final experiment notebooks |
| `examples/` | Ready-to-use JSON and CSV input examples |
| `docs/` | Data source, methodology and model limitations |

## Data and acknowledgements

Dataset: Nishant Singhal, **NSE 1800 Stocks Historical Yearly Financial Ratios**, Kaggle: https://www.kaggle.com/datasets/stacknishant/nse-1800-stocks-historical-yearly-financial-ratios

The raw file contains 19,767 stock-year records, not 19,767 distinct companies. Raw and processed data are separated. The source publisher's terms govern the dataset; no new dataset licence is asserted here.

Python, NumPy, pandas, SciPy, scikit-learn and FastAPI were used. AI tools assisted with coding, troubleshooting, documentation and layout. The saved project files and recalculated results are the evidence for the reported findings.
