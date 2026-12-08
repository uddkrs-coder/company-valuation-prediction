# Model card

Model: GradientBoostingRegressor, saved with scikit-learn 1.6.1.

Purpose: demonstrate a reproducible historical financial-ratio regression workflow and local web application for an academic project.

Inputs: the 18 ordered financial variables in `src/config.py`. Output: the inverse-transformed estimate of the dataset's `Price Fair Value` target. This is a ratio on the source scale, not a rupee stock price.

Final test (2021-2022, 3,492 records): MAE 7.4007; MSE 87,379.6557; RMSE 295.6005; R2 0.0036; median absolute error 0.5957; Spearman 0.8360. Baseline MAE 8.8703.

Main limitations: a few extreme residuals dominate squared error; the target duplicates PB Ratio; imputation is retrospective; data end in 2022; most test companies also occur during training; sector fairness, uncertainty calibration and live-market validity are not established. Feature importances describe this fitted model and do not establish causal effects.

Intended use: classroom demonstration and further research. Do not use this prototype as a standalone investment recommendation, intrinsic-value calculator or trading system. No buy/sell classification or validated valuation threshold is provided.
