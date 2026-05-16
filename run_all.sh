#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"

"${PYTHON_BIN}" scripts/00_generate_expanded_dataset_from_simulator.py
"${PYTHON_BIN}" scripts/01_check_dataset_integrity.py
"${PYTHON_BIN}" scripts/02_run_model_agnostic_masking.py
"${PYTHON_BIN}" scripts/03_run_capacity_ablation.py
"${PYTHON_BIN}" scripts/04_generate_response_surface.py
"${PYTHON_BIN}" scripts/05_generate_runtime_estimate.py
