# Expanded Structural-Support Dataset Schema

This directory contains the primary paper-facing expanded dataset for structural-support validity analysis.

## Required terminology

- structural-support validity
- branch-aware representation
- hard simulator-derived support mask
- grouped validation by simulator invocation
- economy-active predictive accuracy
- near-boundary diagnostic weakness

## Files

- `expanded_invocations.csv`: one row per unique simulator invocation.
- `expanded_condition_design.csv`: planned four-condition design rows used for simulator execution.
- `expanded_manifest.csv`: resumable simulator execution manifest.
- `expanded_condition_rows.csv`: processed condition-specific dataset with simulator outcomes.
- `expanded_failed_invocations.csv`: failed or missing condition rows, if any.

## Keys

Unique simulator invocation key:

- `size_L`
- `seed`
- `affordability_margin`
- `vacancy_fraction`

Condition-specific row key:

- `size_L`
- `seed`
- `condition`
- `variant`
- `use_economic_constraint`
- `affordability_margin`
- `vacancy_fraction`

Each unique invocation must expand into exactly four condition rows:

- `baseline_noecon`
- `baseline_econ`
- `with_influencer_noecon`
- `with_influencer_econ`

The historical 144-row dataset is not overwritten by this expanded dataset.
