"""Controlled surrogate response summaries for simulator-internal analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constraints import apply_structural_mask
from .data_loading import PRIMARY_OUTCOMES, encode_features, load_dataset
from .models import make_model


def make_response_grid(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    margins = np.linspace(df["affordability_margin"].min(), df["affordability_margin"].max(), n)
    vacancies = np.linspace(df["vacancy_fraction"].min(), df["vacancy_fraction"].max(), n)
    sizes = sorted(df["size_L"].unique())
    rows = []
    for size_L in sizes:
        for condition, variant, econ in [
            ("baseline_noecon", "baseline", 0),
            ("baseline_econ", "baseline", 1),
            ("with_influencer_noecon", "with_influencer", 0),
            ("with_influencer_econ", "with_influencer", 1),
        ]:
            for margin in margins:
                for vacancy in vacancies:
                    rows.append(
                        {
                            "size_L": size_L,
                            "seed": 0,
                            "affordability_margin": margin,
                            "vacancy_fraction": vacancy,
                            "variant": variant,
                            "use_economic_constraint": econ,
                            "condition": condition,
                        }
                    )
    return pd.DataFrame(rows)


def fit_predict_response_surface(dataset_path, model_name: str = "posthoc_masked_mlp_8", n: int = 25):
    df = load_dataset(dataset_path)
    grid = make_response_grid(df, n=n)
    out = grid.copy()
    for outcome in PRIMARY_OUTCOMES:
        x_train, x_grid, _ = encode_features(df, grid, representation="full")
        model = make_model(model_name)
        model.fit(x_train, df[outcome].astype(float).to_numpy())
        raw = model.predict(x_grid)
        out[f"pred_{outcome}"] = apply_structural_mask(raw, grid["use_economic_constraint"], outcome)
    return out


def summarize_response_surface(surface: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in PRIMARY_OUTCOMES:
        pred_col = f"pred_{outcome}"
        for condition, sub in surface.groupby("condition"):
            rows.append(
                {
                    "outcome": outcome,
                    "condition": condition,
                    "mean_prediction": float(sub[pred_col].mean()),
                    "max_prediction": float(sub[pred_col].max()),
                    "structural_zero_rows": int(((sub["use_economic_constraint"] == 0) & (sub[pred_col].abs() <= 1e-12)).sum()),
                    "row_count": int(len(sub)),
                }
            )
    return pd.DataFrame(rows)

