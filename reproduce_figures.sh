#!/usr/bin/env bash
set -euo pipefail

python scripts/04_generate_response_surface.py
python scripts/07_generate_figures.py
