# Methodology and reproducibility

The Stage 1 proposal defined four objectives: predict Price Fair Value, study financial-ratio relationships, identify important features and provide a data-driven estimate for investment research. The final evidence supports an educational ratio-estimation prototype; it does not establish a reliable investment tool.

The original split was training 2012-2018 (11,498), validation 2019-2020 (3,520) and final test 2021-2022 (3,492). Finalists were refitted on the combined 2012-2020 data (15,018).

The final saved bundles follow the recovery cell of the Stage 3 comparison notebook. Gradient Boosting uses 200 estimators, learning rate 0.05, depth 2, Huber loss, minimum leaf size 10 and random seed 42. It uses the original-scale 18 features. KNN uses 3 neighbours with distance weighting and a training-fitted normal-output QuantileTransformer with at most 1,000 quantiles. Both models use a training-fitted Yeo-Johnson target transformer, and predictions are inverse-transformed before scoring.

`results/Complete_Algorithm_Leaderboard.csv` contains the historical validation leaderboard. It is preserved as earlier experimental evidence, not recalculated by `train.py`. Its KNN configurations differ from the final k=3 model. AdaBoost leads that historical MAE table; Gradient Boosting must not be described as the best validation algorithm. The final release verifies the two saved finalists and their test results. It does not independently reconstruct every earlier tuning or selection decision.

The final model is selected for the prototype based on its lower observed test MAE and RMSE among the two saved finalists. Because that decision compares test outcomes, this test set should not be treated as a fresh unbiased evaluation of the selection decision. A separate holdout or nested rolling evaluation is needed for a stronger claim.

PCA and t-test exercises in Stage 2 were exploratory. The tips-dataset hypothesis test is unrelated to the final financial model. PCA components are not used by either saved final model.

The raw-to-processed reconstruction preserves the historic year-wise imputation and its limitation, documented in DATASET.md. Repeated companies appear in training and test; the split measures later-period performance mostly on familiar companies, not unseen-company generalisation.
