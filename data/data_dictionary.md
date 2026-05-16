# Data Dictionary

Dataset: `data/processed/structural_masking_dataset.csv`

This is the expanded condition-aware dataset used by the structural-support validity workflow. It contains 1600 condition-specific rows derived from 400 unique simulator invocations.

## Input Columns

| Column | Type | Description |
|---|---|---|
| `run_id` | string | Row/run identifier from the processed simulator outputs. |
| `split` | categorical, optional | Historical split label if present. The final paper-facing evidence uses grouped CV by simulator invocation. |
| `size_L` | integer | Lattice side length. |
| `seed` | integer | Simulator random seed. |
| `affordability_margin` | float | Economic feasibility slack parameter. |
| `vacancy_fraction` | float | Fraction of vacant cells. |
| `variant` | categorical | Simulator variant: `baseline` or `with_influencer`. |
| `use_economic_constraint` | binary integer | Branch indicator: `0` disables affordability constraints; `1` enables them. |
| `condition` | categorical | Paper-facing condition label. Allowed values: `baseline_noecon`, `baseline_econ`, `with_influencer_noecon`, `with_influencer_econ`. |

## Primary Outcomes

| Column | Description |
|---|---|
| `blocked_move_burden` | Mean blocked-mobility burden. Structurally zero when `use_economic_constraint = 0`. |
| `final_affordability_blocked_share` | Final affordability-blocked share. Structurally zero when `use_economic_constraint = 0`. |

## Secondary / Exploratory Outcome

| Column | Description |
|---|---|
| `wealth_moran_like` | Exploratory wealth-ordering statistic used only for secondary analysis. |

## Structural-Zero Rule

For the two primary blockage outcomes, rows with `use_economic_constraint = 0` are structurally zero. The expanded dataset contains 800 no-economy rows, and all 800 have zero values for both primary blockage outcomes. The release code enforces this rule at prediction time through a hard post-hoc structural mask.
