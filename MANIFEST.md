# Release Manifest

This clean release package supports the structural-support validity paper artifacts.

## Core Data

- `data/processed/structural_masking_dataset.csv`: expanded 1600-row condition-specific dataset.
- `data/data_dictionary.md`: column definitions and structural-zero rule.
- `schema/expanded_schema.md`: expanded dataset schema.
- `splits/grouped_cv_folds_expanded.csv`: grouped 5-fold assignments by simulator invocation.

## Code

- `src/structural_masking/constraints.py`: hard simulator-derived support mask.
- `src/structural_masking/data_loading.py`: dataset loading and branch-aware feature encoding.
- `src/structural_masking/grouped_cv.py`: grouped validation by simulator invocation.
- `src/structural_masking/models.py`: evaluated surrogate families.
- `src/structural_masking/metrics.py`: predictive and structural-support metrics.
- `src/structural_masking/response_surface.py`: simulator-internal response summaries.
- `src/structural_masking/runtime_estimation.py`: estimate-only dense-grid runtime comparison.
- `simulator_source/cpp/sgnn_runner.cpp`: C++ simulator source used to generate affordability-constrained segregation runs.
- `simulator_source/CMakeLists.txt`: CMake build file for the simulator.

## Scripts

- `scripts/00_generate_expanded_dataset_from_simulator.py`
- `scripts/01_check_dataset_integrity.py`
- `scripts/02_run_model_agnostic_masking.py`
- `scripts/03_run_capacity_ablation.py`
- `scripts/04_generate_response_surface.py`
- `scripts/05_generate_runtime_estimate.py`
- `scripts/06_generate_tables.py`
- `scripts/07_generate_figures.py`
- `run_all.sh`
- `reproduce_tables.sh`
- `reproduce_figures.sh`

## Precomputed Paper Artifacts

- `tables/`: generated CSV and LaTeX table drafts.
- `figures/`: generated paper figures.
- `results/tables/` and `results/figures/`: lightweight output copies.
- `MANUSCRIPT_ARTIFACT_MAP.md`: maps manuscript claims, tables, and figures to scripts/data.
- `REPRODUCIBILITY_CHECK.md`: records the fresh reproduction commands and results.
- `docs/simulator_build_check.md`: records the simulator build check and manifest-generation check.
- `.gitattributes`: keeps source, metadata, and generated text artifacts in a stable line-ending format.

## Exclusions

The release excludes manuscript LaTeX, manuscript PDFs, old papers, raw simulator outputs, frame archives, build directories, private paths, and legacy exploratory outputs. The simulator source is included; large regenerated simulator outputs should stay outside Git or under ignored output folders.
