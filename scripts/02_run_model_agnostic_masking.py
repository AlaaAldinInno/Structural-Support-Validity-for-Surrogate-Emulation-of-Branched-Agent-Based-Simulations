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
    by_fold, summary = run_grouped_cv(dataset)
    by_fold.to_csv(out_dir / "table_model_agnostic_masking_by_fold.csv", index=False)
    summary.to_csv(out_dir / "table_model_agnostic_masking_summary.csv", index=False)
    print(f"Wrote model-agnostic grouped-CV outputs to {out_dir}")


if __name__ == "__main__":
    main()

