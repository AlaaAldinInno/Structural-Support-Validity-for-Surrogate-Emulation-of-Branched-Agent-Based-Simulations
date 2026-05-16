from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from structural_masking.runtime_estimation import runtime_estimate_table


def main() -> None:
    out_dir = REPO_ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = runtime_estimate_table()
    table.to_csv(out_dir / "table_runtime_estimate_clean.csv", index=False)
    print("Dense direct sweep was not executed; wrote estimate-only runtime comparison.")


if __name__ == "__main__":
    main()

