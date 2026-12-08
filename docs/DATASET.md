# Dataset and preprocessing

Source: Nishant Singhal, *NSE 1800 Stocks Historical Yearly Financial Ratios*, Kaggle.
https://www.kaggle.com/datasets/stacknishant/nse-1800-stocks-historical-yearly-financial-ratios

The raw CSV has 19,767 rows, 100 columns, 1,797 stock identifiers and annual records from 2012 to 2022. The processed file has 18,510 rows, 100 columns and 1,766 identifiers. Each observation is one stock in one year. The 18 input columns are listed in `src/config.py`; `Year` and `Stock` identify observations and are not prediction inputs.

## Archived cleaning recipe

1. Read the raw table, strip identifiers and column names, convert financial columns to numbers and replace infinities with missing values.
2. Check duplicated stock/year identifiers. None are present in the supplied raw file.
3. Remove the 1,257 records whose 98 financial columns are all missing.
4. Impute the remaining 5,149 missing financial cells with each column's median within that year, using the overall median only as a fallback.
5. Preserve the observed values and all 100 columns. No additional target clipping is applied in the release recipe.

The reconstruction is checked numerically against the supplied cleaned table. Minor CSV float serialization differences are allowed at 1e-10 relative/absolute tolerance. The Stage 2 and Stage 3 cleaned files have identical SHA-256 hashes; values were not changed for this report.

## Evaluation constraint

The preprocessing was completed before the final chronological modeling split. Its cross-sectional median calculation uses the features of the same year, including test-year records. This is a retrospective reconstruction. It does not establish a strictly prospective, training-only preprocessing pipeline. Future evaluation should fit imputation on each training fold and preserve publication timestamps for financial inputs.

## Target definition

The retained target `Price Fair Value` equals `PB Ratio` in every cleaned record. `PB Ratio` is excluded from the 18 inputs, but the meaning of the target still needs validation before intrinsic-value or price-versus-fair-value claims. There are 931 negative and 59 zero targets. Dataset units should be preserved exactly; do not automatically multiply ratio columns by 100. Market Cap and Revenue Per Share remain on the source scale.

See `results/verified_evidence.json` for dataset hashes, missingness, splits and recomputed metrics. Source data remain subject to the publisher's terms.
