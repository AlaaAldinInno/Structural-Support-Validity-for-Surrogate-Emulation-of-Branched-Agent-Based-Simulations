"""Dataset loading, encoding, and split helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "data" / "processed" / "structural_masking_dataset.csv"

PRIMARY_OUTCOMES = ["blocked_move_burden", "final_affordability_blocked_share"]
SECONDARY_OUTCOMES = ["wealth_moran_like"]

NUMERIC_FEATURES = ["size_L", "seed", "affordability_margin", "vacancy_fraction", "use_economic_constraint"]
CATEGORICAL_FEATURES = ["condition", "variant"]
FULL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
PRIMARY_FEATURES = ["size_L", "affordability_margin", "vacancy_fraction", "variant", "use_economic_constraint"]
REDUCED_FEATURES = ["size_L", "seed", "affordability_margin", "vacancy_fraction"]
GROUP_KEY = ["size_L", "seed", "affordability_margin", "vacancy_fraction"]
FULL_KEY = [
    "size_L",
    "seed",
    "condition",
    "variant",
    "use_economic_constraint",
    "affordability_margin",
    "vacancy_fraction",
]


def load_dataset(path: str | Path = DEFAULT_DATASET) -> pd.DataFrame:
    """Load the expanded condition-aware structural-masking dataset."""

    df = pd.read_csv(path)
    required = set(FULL_KEY + PRIMARY_OUTCOMES)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def invocation_groups(df: pd.DataFrame) -> pd.Series:
    """Return a stable string group id for each unique simulator invocation."""

    return df[GROUP_KEY].astype(str).agg("|".join, axis=1)


def encode_features(train_df: pd.DataFrame, eval_df: pd.DataFrame, representation: str = "primary"):
    """One-hot encode branch-aware or reduced feature representations.

    The full representation preserves branch-defining variables. The reduced
    representation intentionally omits condition, variant, and economic branch
    indicators for ablation checks.
    """

    if representation == "primary":
        features = PRIMARY_FEATURES
    elif representation == "full":
        features = FULL_FEATURES
    elif representation == "reduced":
        features = REDUCED_FEATURES
    else:
        raise ValueError("representation must be 'primary', 'full', or 'reduced'")

    train_x = pd.get_dummies(train_df[features], columns=[c for c in CATEGORICAL_FEATURES if c in features])
    eval_x = pd.get_dummies(eval_df[features], columns=[c for c in CATEGORICAL_FEATURES if c in features])
    train_x, eval_x = train_x.align(eval_x, join="left", axis=1, fill_value=0.0)
    return train_x.astype(float).to_numpy(), eval_x.astype(float).to_numpy(), list(train_x.columns)


def grouped_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 20260510) -> pd.DataFrame:
    """Construct deterministic grouped folds by simulator invocation."""

    groups = sorted(invocation_groups(df).unique())
    rng = np.random.default_rng(seed)
    groups = list(rng.permutation(groups))
    assignments = {group: idx % n_splits for idx, group in enumerate(groups)}
    return pd.DataFrame(
        {
            "row_index": df.index.astype(int),
            "run_id": df.get("run_id", df.index).astype(str),
            "group_id": invocation_groups(df),
            "fold": [assignments[g] for g in invocation_groups(df)],
        }
    )


def split_indices(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return train/validation/test split index tables from the dataset split column."""

    if "split" not in df.columns:
        raise ValueError("Dataset does not contain a 'split' column.")
    out = {}
    for split_name in ["train", "val", "validation", "test"]:
        rows = df.index[df["split"].astype(str).str.lower() == split_name].tolist()
        key = "validation" if split_name in {"val", "validation"} else split_name
        if rows:
            out[key] = pd.DataFrame({"row_index": rows, "run_id": df.loc[rows, "run_id"].astype(str).values})
    return out
