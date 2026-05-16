from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from structural_masking.response_surface import fit_predict_response_surface, summarize_response_surface


def main() -> None:
    dataset = REPO_ROOT / "data" / "processed" / "structural_masking_dataset.csv"
    table_dir = REPO_ROOT / "results" / "tables"
    fig_dir = REPO_ROOT / "results" / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    surface = fit_predict_response_surface(dataset, model_name="posthoc_masked_mlp_8", n=25)
    summary = summarize_response_surface(surface)
    summary.to_csv(table_dir / "table_surrogate_response_knowledge_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    outcomes = ["blocked_move_burden", "final_affordability_blocked_share"]
    titles = ["Blocked-mobility burden", "Final affordability-blocked share"]
    for ax, outcome, title in zip(axes, outcomes, titles):
        col = f"pred_{outcome}"
        econ = surface[surface["condition"] == "baseline_econ"]
        sc = ax.scatter(econ["affordability_margin"], econ["vacancy_fraction"], c=econ[col], s=18, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("Affordability margin")
        ax.set_ylabel("Vacancy fraction")
        fig.colorbar(sc, ax=ax, label="Masked prediction")
    fig.savefig(fig_dir / "figure_surrogate_response_knowledge.png", dpi=180)
    plt.close(fig)
    print(f"Wrote response-surface table and figure under {table_dir} and {fig_dir}")


if __name__ == "__main__":
    main()
