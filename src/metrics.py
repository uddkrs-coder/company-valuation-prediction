import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

def calculate_metrics(actual, predicted):
    predicted = np.asarray(predicted, dtype=float)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MSE": float(mean_squared_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "Median_AE": float(median_absolute_error(actual, predicted)),
        "Spearman": float(spearmanr(actual, predicted).statistic) if np.ptp(predicted) else None,
    }
