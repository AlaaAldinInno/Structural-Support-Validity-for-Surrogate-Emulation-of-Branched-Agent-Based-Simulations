# Manuscript Artifact Map

This file maps the release-package data, scripts, tables, and figures used for
the structural-support surrogate paper. The package is intentionally limited to
lightweight processed data and reproducible surrogate artifacts; manuscript
LaTeX source is not included.

## Core Dataset

| Claim or artifact | Release file | Reproduction command |
|---|---|---|
| Expanded paper-facing dataset with 400 unique invocations and 1600 condition-specific rows | `data/processed/structural_masking_dataset.csv` | Included processed dataset; integrity checked by `python scripts/01_check_dataset_integrity.py` |
| Dataset schema and branch-zero rule | `schema/expanded_schema.md`, `data/data_dictionary.md` | Documentation |
| Grouped 5-fold assignments by simulator invocation | `splits/grouped_cv_folds_expanded.csv` and `data/splits/grouped_cv_folds.csv` | Included split artifacts; regenerated/checked by `python scripts/01_check_dataset_integrity.py` |
| Optional simulator command manifest for regenerating the expanded design | `results/tables/expanded_simulator_command_manifest.csv` | `python scripts/00_generate_expanded_dataset_from_simulator.py` |

## Core Reproducible Tables

| Manuscript evidence | Release table | Reproduction command |
|---|---|---|
| Branch-integrity and structural-zero checks | `results/tables/table_data_integrity_check.csv` | `python scripts/01_check_dataset_integrity.py` |
| Model-agnostic grouped-CV fold-level metrics | `results/tables/table_model_agnostic_masking_by_fold.csv` | `python scripts/02_run_model_agnostic_masking.py` |
| Model-agnostic grouped-CV summary metrics | `results/tables/table_model_agnostic_masking_summary.csv` | `python scripts/02_run_model_agnostic_masking.py` |
| MLP capacity ablation | `results/tables/table_capacity_ablation.csv` | `python scripts/03_run_capacity_ablation.py` |
| Simulator-internal response-surface summary | `results/tables/table_surrogate_response_knowledge_summary.csv` | `python scripts/04_generate_response_surface.py` |
| Estimate-only dense-grid runtime comparison | `results/tables/table_runtime_estimate_clean.csv` | `python scripts/05_generate_runtime_estimate.py` |

## Included Manuscript Table Drafts

The `tables/` directory and mirrored `results/tables/` files contain
paper-ready CSV/LaTeX table drafts from the final analysis workspace. They are
included as small, inspectable artifacts. The core lightweight scripts above
regenerate the main release-check tables; the broader manuscript tables remain
included for traceability:

- `tables/table_A_expanded_dataset_coverage_branch_integrity.*`
- `tables/table_B_representation_seed_condition_ablations.*`
- `tables/table_C_economy_active_only_metrics.*`
- `tables/table_D_two_stage_baseline_comparison.*`
- `tables/table_E_targeted_phase_map_verification.*`
- `tables/table_F_model_selection_summary.*`
- `tables/table_representation_ablation_expanded.*`
- `tables/table_seed_ablation_expanded.*`
- `tables/table_condition_ablation_expanded.*`
- `tables/table_economy_active_metrics_expanded.*`
- `tables/table_two_stage_baseline_expanded.*`
- `tables/table_model_family_comparison_expanded.*`
- `tables/table_runtime_estimate_expanded.*`

## Figures

| Manuscript figure | Release file | Reproduction status |
|---|---|---|
| Workflow diagram | `figures/figure1_workflow.png` | Included generated artifact |
| Representation and masking ablation | `figures/figure2_representation_masking_ablation.png` | Included generated artifact |
| Model-family grouped-CV comparison | `figures/figure3_model_family_comparison.png`; `results/figures/figure_model_agnostic_grouped_cv.png` | `python scripts/07_generate_figures.py` regenerates the release grouped-CV figure |
| Predicted versus observed | `figures/figure4_predicted_vs_observed.png` | Included generated artifact |
| Near-boundary residual diagnostics | `figures/figure5_near_boundary_residuals.png` | Included generated artifact |
| Diagnostic response maps | `figures/figure6_diagnostic_phase_maps.png` | Included generated artifact |
| Runtime estimate comparison | `figures/figure7_runtime_estimate.png` | Included generated artifact |
| Feature importance / response explanation | `figures/figure8_feature_importance_response.png` | Included generated artifact |
| Surrogate response-surface figure | `results/figures/figure_surrogate_response_knowledge.png` | `python scripts/04_generate_response_surface.py` |

## Runtime Claim

Runtime comparisons are estimate-based. The dense direct sweep is not executed
by this release package. The relevant script is:

```bash
python scripts/05_generate_runtime_estimate.py
```

The output table is:

```text
results/tables/table_runtime_estimate_clean.csv
```

## Simulator Source

The C++ simulator source is bundled under `simulator_source/` and was verified
to configure and build with CMake during release checking. Generated binaries
and build directories are intentionally excluded from Git.
