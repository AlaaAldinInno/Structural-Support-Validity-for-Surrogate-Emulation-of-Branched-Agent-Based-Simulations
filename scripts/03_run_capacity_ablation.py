from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from structural_masking.grouped_cv import run_grouped_cv


def main() -> None:
    dataset = REPO_ROOT / "data" / "processed" / "structural_masking_dataset.csv"
    out_dir = REPO_ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = ["ridge_regression", "posthoc_masked_mlp_8", "posthoc_masked_mlp_16"]
    _, summary = run_grouped_cv(dataset, models=models)
    capacity = summary[summary["mode"] == "structurally_masked"].copy()
    capacity.to_csv(out_dir / "table_capacity_ablation.csv", index=False)
    print(f"Wrote capacity-ablation table to {out_dir / 'table_capacity_ablation.csv'}")


if __name__ == "__main__":
    main()

