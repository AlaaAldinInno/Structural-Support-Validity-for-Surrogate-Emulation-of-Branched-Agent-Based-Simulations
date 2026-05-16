#!/usr/bin/env bash
set -euo pipefail

python scripts/00_generate_expanded_dataset_from_simulator.py
python scripts/01_check_dataset_integrity.py
python scripts/02_run_model_agnostic_masking.py
python scripts/03_run_capacity_ablation.py
python scripts/04_generate_response_surface.py
python scripts/05_generate_runtime_estimate.py
