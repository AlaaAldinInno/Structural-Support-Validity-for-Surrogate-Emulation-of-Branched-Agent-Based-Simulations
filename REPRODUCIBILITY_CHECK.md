# Reproducibility Check

Date: 2026-05-16

## Test Environment

- Operating system: Windows 10, build 10.0.26200
- Python: 3.10.18, 64-bit CPython from a Conda environment
- Package installation method: `python -m pip install -r requirements.txt`
- Shell wrappers: tested with Git Bash on Windows

## Commands Run

| Command | Status | Notes |
|---|---:|---|
| `python -m pip install -r requirements.txt` | PASS | All pinned dependencies installed or already satisfied. |
| `python -m compileall -q scripts src` | PASS | All Python files under `scripts/` and `src/` are syntactically valid. |
| `cmake -S simulator_source -B simulator_source/build` | PASS | Configured the bundled C++ simulator source. |
| `cmake --build simulator_source/build --config Release` | PASS | Built `sgnn_runner` successfully; generated build directory was removed after verification. |
| `python scripts/01_check_dataset_integrity.py` | PASS | Verified 1600 condition-specific rows and branch-integrity checks. |
| `python scripts/02_run_model_agnostic_masking.py` | PASS | Regenerated grouped-CV model-agnostic masking tables. |
| `python scripts/03_run_capacity_ablation.py` | PASS | Regenerated capacity-ablation table. |
| `python scripts/05_generate_runtime_estimate.py` | PASS | Regenerated estimate-only runtime table. |
| `bash reproduce_tables.sh` | PASS | Passed under Git Bash with the active Python environment. |
| `bash reproduce_figures.sh` | PASS | Passed under Git Bash with the active Python environment. |

The default `bash` command on this Windows host opened WSL, but no WSL
distribution was installed. The wrapper scripts were therefore tested with Git
Bash. On Windows, use Git Bash or run the Python scripts directly from
PowerShell.

## Generated Output Files

- `results/tables/table_data_integrity_check.csv`
- `results/tables/table_model_agnostic_masking_by_fold.csv`
- `results/tables/table_model_agnostic_masking_summary.csv`
- `results/tables/table_capacity_ablation.csv`
- `results/tables/table_runtime_estimate_clean.csv`
- `results/tables/expanded_simulator_command_manifest.csv`
- `results/tables/table_surrogate_response_knowledge_summary.csv`
- `results/figures/figure_surrogate_response_knowledge.png`
- `results/figures/figure_model_agnostic_grouped_cv.png`
- `figures/figure_workflow.png`
- `figures/figure_runtime_estimate.png`

## Data and Artifact Checks

- `data/processed/structural_masking_dataset.csv` contains 1600 rows.
- The dataset contains 400 rows for each of the four conditions:
  `baseline_noecon`, `baseline_econ`, `with_influencer_noecon`, and
  `with_influencer_econ`.
- `tables/` contains non-empty CSV and LaTeX table artifacts.
- `results/tables/` contains non-empty generated CSV artifacts.
- `figures/` and `results/figures/` contain non-empty generated figure files.
- No manuscript LaTeX source, manuscript PDF, cache directory, build directory,
  or absolute personal path was found in the final hygiene scan.

## Expected Warnings

- `scipy.stats.spearmanr` may warn that an input is constant for constant
  baseline predictions or structural-zero regimes. This does not prevent table
  generation.
- `joblib` may warn that physical core count could not be determined on some
  Windows/Conda systems. This does not affect the output metrics.

## Remaining Limitations

- The included scripts reproduce the lightweight surrogate evidence from the
  released expanded dataset.
- The dense direct simulator sweep is not executed; runtime comparisons are
  estimate-based.
- Direct simulator reruns are optional and require building the included C++
  simulator source. The simulator source was compiled successfully during this
  release check, but compiled binaries are intentionally not included.
- The structural support mask assumes that the branch indicator
  `use_economic_constraint` is observed.
