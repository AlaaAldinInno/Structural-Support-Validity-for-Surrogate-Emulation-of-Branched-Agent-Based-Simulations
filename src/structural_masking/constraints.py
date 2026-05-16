"""Structural masks derived from simulator branch logic."""

from __future__ import annotations

import numpy as np

PRIMARY_BLOCKAGE_OUTCOMES = {
    "blocked_move_burden",
    "final_affordability_blocked_share",
}


def apply_structural_mask(predictions, use_economic_constraint, outcome_name: str):
    """Apply the hard post-hoc structural mask used in the paper.

    For blockage outcomes, no-economy rows are structurally zero. Economy-active
    rows are clipped to the bounded support [0, 1].
    """

    preds = np.asarray(predictions, dtype=float).copy()
    econ = np.asarray(use_economic_constraint, dtype=int)
    if outcome_name in PRIMARY_BLOCKAGE_OUTCOMES:
        preds[econ == 0] = 0.0
        preds[econ == 1] = np.clip(preds[econ == 1], 0.0, 1.0)
    return preds


def invalid_no_economy_count(predictions, use_economic_constraint, outcome_name: str, tol: float = 1e-9) -> int:
    """Count structurally invalid nonzero no-economy predictions."""

    if outcome_name not in PRIMARY_BLOCKAGE_OUTCOMES:
        return 0
    preds = np.asarray(predictions, dtype=float)
    econ = np.asarray(use_economic_constraint, dtype=int)
    return int(np.sum((econ == 0) & (np.abs(preds) > tol)))


def out_of_range_count(predictions, tol: float = 1e-9) -> int:
    """Count predictions outside [0, 1]."""

    preds = np.asarray(predictions, dtype=float)
    finite = np.isfinite(preds)
    return int(np.sum(finite & ((preds < -tol) | (preds > 1.0 + tol))))

