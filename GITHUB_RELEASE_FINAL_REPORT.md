# GitHub Release Final Report

## Location

Clean release folder:

```text
github_release_structural_masking/
```

## Included Data

- `data/processed/structural_masking_dataset.csv`: expanded 1600-row condition-specific dataset.
- `data/data_dictionary.md`: column definitions and structural-zero rule.
- `schema/expanded_schema.md`: schema for the expanded dataset.
- `splits/grouped_cv_folds_expanded.csv` and `data/splits/`: grouped validation and split artifacts.

## Included Code and Scripts

- `src/structural_masking/`: reusable Python package for loading, masking, metrics, models, grouped validation, response summaries, and runtime estimates.
- `scripts/00_generate_expanded_dataset_from_simulator.py`: simulator command-manifest generator and optional rerun wrapper.
- `scripts/01_check_dataset_integrity.py`
- `scripts/02_run_model_agnostic_masking.py`
- `scripts/03_run_capacity_ablation.py`
- `scripts/04_generate_response_surface.py`
- `scripts/05_generate_runtime_estimate.py`
- `scripts/06_generate_tables.py`
- `scripts/07_generate_figures.py`
- `run_all.sh`, `reproduce_tables.sh`, and `reproduce_figures.sh`

## Simulator Source

The C++ simulator source is included under `simulator_source/`, with
`simulator_source/CMakeLists.txt` and `simulator_source/README.md`. The source
was configured and built successfully with CMake during release checking.
Generated binaries and build directories are intentionally excluded.

## Reproducibility Check

Core commands passed in the local release check:

- `python -m pip install -r requirements.txt`
- `python -m compileall -q scripts src`
- `cmake -S simulator_source -B simulator_source/build`
- `cmake --build simulator_source/build --config Release`
- `python scripts/01_check_dataset_integrity.py`
- `python scripts/02_run_model_agnostic_masking.py`
- `python scripts/03_run_capacity_ablation.py`
- `python scripts/05_generate_runtime_estimate.py`
- `bash reproduce_tables.sh`
- `bash reproduce_figures.sh`

Details are recorded in `REPRODUCIBILITY_CHECK.md`.

## Hygiene Check

- Manuscript LaTeX source: excluded.
- Manuscript PDFs: excluded.
- Old paper names and old manuscript branding: removed from release-facing files.
- Private absolute paths: none found in the final hygiene scan.
- Cache/build directories: removed after testing.
- Large raw simulator outputs and frame archives: excluded.
- Legacy active-acquisition experiment folders: excluded.

## Remaining Before Upload

- Add the final GitHub URL and archival DOI after upload/release if desired.
- Confirm final author metadata in `CITATION.cff`.

## Verdict

READY_TO_GIT_INIT
