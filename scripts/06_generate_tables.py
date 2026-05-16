from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(script: str) -> None:
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / script)], check=True, cwd=REPO_ROOT)


def main() -> None:
    for script in [
        "01_check_dataset_integrity.py",
        "02_run_model_agnostic_masking.py",
        "03_run_capacity_ablation.py",
        "05_generate_runtime_estimate.py",
    ]:
        run(script)


if __name__ == "__main__":
    main()

