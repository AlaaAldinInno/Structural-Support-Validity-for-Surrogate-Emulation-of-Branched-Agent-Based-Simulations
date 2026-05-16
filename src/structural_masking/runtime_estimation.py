"""Runtime-estimate utilities.

The dense direct sweep was not executed. These functions reproduce the
estimate-based comparison reported in the release tables.
"""

from __future__ import annotations

import pandas as pd


def runtime_estimate_table() -> pd.DataFrame:
    dense_invocations = 2542
    condition_rows = 10168
    observed_mean = 5.589700000000001
    lower_bound = dense_invocations * observed_mean
    conservative = 361228.36465906794
    surrogate = 0.05663540001842193
    return pd.DataFrame(
        [
            {
                "expanded_unique_invocations": 400,
                "expanded_condition_rows": 1600,
                "observed_expanded_elapsed_seconds": 2235.88,
                "dense_grid_unique_invocations": dense_invocations,
                "dense_grid_condition_rows": condition_rows,
                "observed_mean_runtime_seconds": observed_mean,
                "observed_mean_lower_bound_seconds": lower_bound,
                "conservative_runtime_model_seconds": conservative,
                "surrogate_inference_seconds": surrogate,
                "speedup_lower_bound": lower_bound / surrogate,
                "speedup_upper_estimate": conservative / surrogate,
                "direct_dense_sweep_executed": False,
                "interpretation": "estimate_only",
            }
        ]
    )
