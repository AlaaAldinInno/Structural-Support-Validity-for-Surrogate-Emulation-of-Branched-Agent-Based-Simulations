"""Grouped cross-validation for structural masking experiments."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .constraints import apply_structural_mask
from .data_loading import PRIMARY_OUTCOMES, encode_features, grouped_folds, load_dataset
from .metrics import evaluate_predictions
from .models import MODEL_NAMES, make_model, model_complexity


DEFAULT_THRESHOLDS = {
    "blocked_move_burden": 0.1425105,
    "final_affordability_blocked_share": 0.07223575,
}


def run_grouped_cv(dataset_path, models: list[str] | None = None, n_splits: int = 5, seed: int = 20260510):
    df = load_dataset(dataset_path)
    folds = grouped_folds(df, n_splits=n_splits, seed=seed)
    models = models or MODEL_NAMES
    rows = []
    for fold in sorted(folds["fold"].unique()):
        test_idx = folds.loc[folds["fold"] == fold, "row_index"].astype(int).tolist()
        train_idx = folds.loc[folds["fold"] != fold, "row_index"].astype(int).tolist()
        train_df = df.loc[train_idx].reset_index(drop=True)
        test_df = df.loc[test_idx].reset_index(drop=True)
        x_train, x_test, _ = encode_features(train_df, test_df, representation="primary")
        for outcome in PRIMARY_OUTCOMES:
            y_train = train_df[outcome].astype(float).to_numpy()
            y_test = test_df[outcome].astype(float).to_numpy()
            threshold = DEFAULT_THRESHOLDS[outcome]
            for model_name in models:
                start_train = time.perf_counter()
                model = make_model(model_name, seed=seed)
                model.fit(x_train, y_train)
                train_seconds = time.perf_counter() - start_train
                start_pred = time.perf_counter()
                raw_pred = np.asarray(model.predict(x_test), dtype=float)
                infer_seconds = time.perf_counter() - start_pred
                for mode in ["unconstrained", "structurally_masked"]:
                    if mode == "structurally_masked":
                        pred = apply_structural_mask(raw_pred, test_df["use_economic_constraint"], outcome)
                    else:
                        pred = raw_pred
                    metrics = evaluate_predictions(y_test, pred, test_df["use_economic_constraint"], outcome, threshold)
                    rows.append(
                        {
                            "fold": int(fold),
                            "outcome": outcome,
                            "model_name": model_name,
                            "mode": mode,
                            "rmse": metrics["rmse"],
                            "mae": metrics["mae"],
                            "r2": metrics["r2"],
                            "spearman": metrics["spearman"],
                            "high_regime_f1": metrics["high_regime_f1"],
                            "invalid_noeconomy_prediction_count": metrics["invalid_noeconomy_prediction_count"],
                            "out_of_range_prediction_count": metrics["out_of_range_prediction_count"],
                            "train_row_count": len(train_df),
                            "test_row_count": len(test_df),
                            "train_group_count": folds.loc[folds["fold"] != fold, "group_id"].nunique(),
                            "test_group_count": folds.loc[folds["fold"] == fold, "group_id"].nunique(),
                            "model_complexity": model_complexity(model),
                            "training_time_seconds": train_seconds,
                            "inference_time_seconds": infer_seconds,
                            "threshold": threshold,
                        }
                    )
    by_fold = pd.DataFrame(rows)
    summary = summarize_grouped_cv(by_fold)
    return by_fold, summary


def summarize_grouped_cv(by_fold: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "rmse",
        "mae",
        "r2",
        "spearman",
        "high_regime_f1",
        "invalid_noeconomy_prediction_count",
        "out_of_range_prediction_count",
        "training_time_seconds",
        "inference_time_seconds",
    ]
    grouped = by_fold.groupby(["outcome", "model_name", "mode"], dropna=False)
    rows = []
    for keys, sub in grouped:
        row = {"outcome": keys[0], "model_name": keys[1], "mode": keys[2]}
        row["model_complexity"] = float(sub["model_complexity"].iloc[0])
        row["fold_count"] = int(sub["fold"].nunique())
        for col in metric_cols:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_std"] = float(sub[col].std(ddof=0))
            if "count" in col:
                row[f"{col}_sum"] = float(sub[col].sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["outcome", "mode", "rmse_mean"])
