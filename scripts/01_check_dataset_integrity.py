from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from structural_masking.data_loading import FULL_KEY, GROUP_KEY, grouped_folds, load_dataset, split_indices


def main() -> None:
    dataset = REPO_ROOT / "data" / "processed" / "structural_masking_dataset.csv"
    out_dir = REPO_ROOT / "results" / "tables"
    split_dir = REPO_ROOT / "data" / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(dataset)
    no_econ = df["use_economic_constraint"].astype(int) == 0
    reduced_collisions = int(df.duplicated(GROUP_KEY, keep=False).sum())
    full_unique = not df.duplicated(FULL_KEY).any()

    checks = [
        ("total_rows", len(df), "expected_1600"),
        ("unique_invocations", df[GROUP_KEY].drop_duplicates().shape[0], "expected_400"),
        ("condition_count_baseline_noecon", int((df["condition"] == "baseline_noecon").sum()), "expected_400"),
        ("condition_count_baseline_econ", int((df["condition"] == "baseline_econ").sum()), "expected_400"),
        ("condition_count_with_influencer_noecon", int((df["condition"] == "with_influencer_noecon").sum()), "expected_400"),
        ("condition_count_with_influencer_econ", int((df["condition"] == "with_influencer_econ").sum()), "expected_400"),
        ("no_econ_rows", int(no_econ.sum()), "expected_800"),
        ("econ_rows", int((~no_econ).sum()), "expected_800"),
        ("no_econ_zero_blocked_move_burden", int((df.loc[no_econ, "blocked_move_burden"].abs() <= 1e-12).sum()), "expected_800"),
        (
            "no_econ_zero_final_affordability_blocked_share",
            int((df.loc[no_econ, "final_affordability_blocked_share"].abs() <= 1e-12).sum()),
            "expected_800",
        ),
        ("reduced_key_collision_rows", reduced_collisions, "expected_1600_rows_in_400_colliding_invocation_groups"),
        ("full_key_unique", full_unique, "expected_true"),
        ("missing_input_target_values", int(df[FULL_KEY + ["blocked_move_burden", "final_affordability_blocked_share"]].isna().sum().sum()), "expected_0"),
    ]
    pd.DataFrame(checks, columns=["check", "value", "expected"]).to_csv(out_dir / "table_data_integrity_check.csv", index=False)

    for name, split_df in split_indices(df).items():
        split_df.to_csv(split_dir / f"{name}_indices.csv", index=False)
    grouped_folds(df).to_csv(split_dir / "grouped_cv_folds.csv", index=False)
    print(f"Wrote integrity table and split files under {out_dir} and {split_dir}")


if __name__ == "__main__":
    main()
