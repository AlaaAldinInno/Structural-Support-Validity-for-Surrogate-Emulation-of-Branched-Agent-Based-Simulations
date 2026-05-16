#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"

"${PYTHON_BIN}" scripts/04_generate_response_surface.py
"${PYTHON_BIN}" scripts/07_generate_figures.py
