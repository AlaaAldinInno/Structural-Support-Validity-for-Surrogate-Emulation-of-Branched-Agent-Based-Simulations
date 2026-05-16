# Reproducibility Checklist

Commands were run from the release repository root using the working Conda environment `aienv2` (`numpy 1.24.4`, `pandas 2.3.2`, `scikit-learn 1.7.2`).

| Command | Status | Outputs |
|---|---|---|
| `python scripts/00_generate_expanded_dataset_from_simulator.py` | PASS, manifest-only | `results/tables/expanded_simulator_command_manifest.csv` |
| `python scripts/01_check_dataset_integrity.py` | PASS | `results/tables/table_data_integrity_check.csv`; split files under `data/splits/` |
| `python scripts/02_run_model_agnostic_masking.py` | PASS | `results/tables/table_model_agnostic_masking_by_fold.csv`; `results/tables/table_model_agnostic_masking_summary.csv` |
| `python scripts/03_run_capacity_ablation.py` | PASS | `results/tables/table_capacity_ablation.csv` |
| `python scripts/04_generate_response_surface.py` | PASS | `results/tables/table_surrogate_response_knowledge_summary.csv`; `results/figures/figure_surrogate_response_knowledge.png` |
| `python scripts/05_generate_runtime_estimate.py` | PASS | `results/tables/table_runtime_estimate_clean.csv` |
| `python scripts/06_generate_tables.py` | PASS | Regenerated table outputs |
| `python scripts/07_generate_figures.py` | PASS | Regenerated figure outputs |

## Runtime Notes

- Dataset integrity check: lightweight.
- Simulator manifest generation: lightweight. Actual simulator execution is optional and can take substantially longer.
- Model-agnostic grouped CV: approximately 30 seconds in the tested environment.
- Capacity ablation: approximately 15 seconds in the tested environment.
- Response-surface figure generation: approximately 7 seconds in the tested environment.

## Expected Warnings

- Constant-input Spearman warnings can occur for constant predictions in baseline or structurally zero regimes.
- A joblib physical-core-count warning may appear on some Windows/Conda setups. It does not affect the output tables.

## Known Limitations

- The scripts reproduce lightweight surrogate artifacts from the included processed dataset.
- Simulator reruns and dense direct sweeps are not executed by this release.
- Runtime comparisons are estimate-only.
