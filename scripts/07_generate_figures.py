from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "04_generate_response_surface.py")], check=True, cwd=REPO_ROOT)

    table = REPO_ROOT / "results" / "tables" / "table_model_agnostic_masking_summary.csv"
    if table.exists():
        df = pd.read_csv(table)
        df = df[(df["mode"] == "structurally_masked") & (df["outcome"].isin(["blocked_move_burden", "final_affordability_blocked_share"]))]
        pivot = df.pivot(index="model_name", columns="outcome", values="rmse_mean")
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        pivot.plot(kind="bar", ax=ax)
        ax.set_ylabel("Grouped-CV RMSE")
        ax.set_xlabel("Model family")
        ax.set_title("Masked model-agnostic grouped-CV comparison")
        ax.legend(["Blocked-mobility burden", "Affordability-blocked share"], fontsize=8)
        fig.savefig(REPO_ROOT / "results" / "figures" / "figure_model_agnostic_grouped_cv.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
