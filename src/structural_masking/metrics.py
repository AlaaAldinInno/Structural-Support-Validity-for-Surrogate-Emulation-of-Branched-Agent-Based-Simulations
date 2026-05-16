"""Metrics for surrogate accuracy and structural validity."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score

from .constraints import invalid_no_economy_count, out_of_range_count


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    mae = float(mean_absolute_error(y, p))
    r2 = float(r2_score(y, p)) if len(y) > 1 else float("nan")
    rho = spearmanr(y, p).statistic if len(y) > 1 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "spearman": float(rho)}


def high_regime_f1(y_true, y_pred, threshold: float) -> float:
    yt = np.asarray(y_true, dtype=float) >= threshold
    yp = np.asarray(y_pred, dtype=float) >= threshold
    return float(f1_score(yt, yp, zero_division=0))


def evaluate_predictions(y_true, y_pred, use_economic_constraint, outcome_name: str, threshold: float) -> dict[str, float]:
    out = regression_metrics(y_true, y_pred)
    out["high_regime_f1"] = high_regime_f1(y_true, y_pred, threshold)
    out["invalid_noeconomy_prediction_count"] = float(
        invalid_no_economy_count(y_pred, use_economic_constraint, outcome_name)
    )
    out["out_of_range_prediction_count"] = float(out_of_range_count(y_pred))
    return out

