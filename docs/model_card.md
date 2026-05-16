# Surrogate Model Card

## Intended Use

This release supports simulator-internal surrogate analysis for a branched agent-based simulation. It is intended for reproducing structural-masking experiments, grouped cross-validation, response-surface summaries, and runtime-estimate tables.

## Inputs

- `size_L`
- `seed`
- `affordability_margin`
- `vacancy_fraction`
- `variant`
- `use_economic_constraint`
- `condition`

## Outputs

Primary:

- `blocked_move_burden`
- `final_affordability_blocked_share`

Secondary:

- `wealth_moran_like`

## Model Families

- Mean baseline
- Ridge regression
- Random Forest
- ExtraTrees
- Gradient Boosting
- MLP-8
- MLP-16

## Structural Constraint

For primary blockage outcomes, predictions are structurally masked:

- no-economy branch (`use_economic_constraint = 0`): prediction is forced to 0;
- economy-active branch: prediction is clipped to `[0, 1]`.

## Limitations

- Simulator-internal analysis only.
- No real-world causal or policy claims.
- Dense direct simulator sweep was not executed.
- Response surfaces are diagnostic summaries, not validated boundaries.
- The structural mask applies only when the branch indicator is observed.

