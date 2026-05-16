# Experiment Manifest

## Dataset

- `data/processed/structural_masking_dataset.csv`
- 1600 condition-specific rows
- 400 unique simulator invocations
- Four balanced conditions with 400 rows each

## Core Reproduction Scripts

1. `scripts/01_check_dataset_integrity.py`
2. `scripts/02_run_model_agnostic_masking.py`
3. `scripts/03_run_capacity_ablation.py`
4. `scripts/04_generate_response_surface.py`
5. `scripts/05_generate_runtime_estimate.py`

## Structural Mask

Implemented in `src/structural_masking/constraints.py`.

For `blocked_move_burden` and `final_affordability_blocked_share`:

- if `use_economic_constraint = 0`, prediction is forced to 0;
- otherwise prediction is clipped to `[0, 1]`.

## Validation Design

Grouped 5-fold cross-validation is performed by simulator invocation, using:

- `size_L`
- `seed`
- `affordability_margin`
- `vacancy_fraction`

This keeps all four condition rows from the same invocation in the same fold.

## Runtime Estimate

The dense direct sweep was not executed. Runtime tables are estimate-only comparisons using observed mean runtime and a conservative runtime-model estimate.
