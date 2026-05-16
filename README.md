# Model-Agnostic Structural Masking for Branched Simulator Surrogates

This repository contains the lightweight code and processed data for evaluating structural-support validity in surrogate emulation of a branched agent-based simulator. The paper studies whether branch-aware representation plus a hard simulator-derived support mask can eliminate impossible no-economy blockage predictions while preserving useful economy-active predictive accuracy across evaluated surrogate families.

## What Is Included

- Expanded condition-aware dataset with 400 unique simulator invocations and 1600 condition-specific rows.
- Data dictionary, schema, and grouped-CV fold assignments.
- Structural support-mask implementation for the two primary blockage outcomes.
- C++ simulator source and CMake build file for rerunning the expanded simulator design.
- Grouped validation by simulator invocation.
- Ridge, Random Forest, ExtraTrees, Gradient Boosting, MLP-8, and MLP-16 surrogate comparisons.
- Capacity-ablation, two-stage structural baseline, response-surface, and runtime-estimate artifacts.
- Scripts for regenerating lightweight tables and figures from included processed data.

## What Is Not Included

- Manuscript LaTeX source or manuscript PDFs.
- Old manuscripts, previous paper folders, or thesis folders.
- Large raw simulator outputs, frame archives, build artifacts, and private machine paths.
- Legacy active-acquisition experiments not needed for the final structural-support results.

## Install Dependencies

Using Conda:

```bash
conda env create -f environment.yml
conda activate structural-masking
```

Using pip:

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

The environment pins `numpy==1.24.4` to avoid binary-compatibility problems with packages compiled against NumPy 1.x.

## Use or Regenerate the Expanded Dataset

The released processed dataset is:

```text
data/processed/structural_masking_dataset.csv
```

It is the primary paper-facing dataset. To rerun the simulator campaign, first build the included C++ simulator:

```bash
cmake -S simulator_source -B simulator_source/build
cmake --build simulator_source/build --config Release
```

Then create the expanded command manifest:

```bash
python scripts/00_generate_expanded_dataset_from_simulator.py --runner simulator_source/build/Release/sgnn_runner.exe --workers 4
```

To execute the simulator runs, add `--execute`:

```bash
python scripts/00_generate_expanded_dataset_from_simulator.py --runner simulator_source/build/Release/sgnn_runner.exe --workers 4 --execute
```

The wrapper uses the same 400-invocation design that expands to 1600 condition-specific rows and passes `--no-frames` to avoid frame archives. Direct simulator execution is optional and can be expensive. The included paper artifacts can be reproduced from the released processed dataset without rerunning the simulator.

## Reproduction Commands

Run from the repository root:

```bash
python scripts/01_check_dataset_integrity.py
python scripts/02_run_model_agnostic_masking.py
python scripts/03_run_capacity_ablation.py
python scripts/04_generate_response_surface.py
python scripts/05_generate_runtime_estimate.py
```

Convenience wrappers:

```bash
bash run_all.sh
bash reproduce_tables.sh
bash reproduce_figures.sh
```

## What Each Step Does

- Branch-integrity checks: `scripts/01_check_dataset_integrity.py`
- Expanded simulator command manifest or rerun: `scripts/00_generate_expanded_dataset_from_simulator.py`
- Grouped CV: `scripts/02_run_model_agnostic_masking.py`
- Capacity ablation: `scripts/03_run_capacity_ablation.py`
- Table reproduction: `scripts/06_generate_tables.py` and `reproduce_tables.sh`
- Figure reproduction: `scripts/07_generate_figures.py` and `reproduce_figures.sh`
- Runtime estimates: `scripts/05_generate_runtime_estimate.py`

## Expected Outputs

Tables are written to `results/tables/`. Figures are written to `results/figures/`.

Key outputs include:

- `results/tables/table_data_integrity_check.csv`
- `results/tables/table_model_agnostic_masking_by_fold.csv`
- `results/tables/table_model_agnostic_masking_summary.csv`
- `results/tables/table_capacity_ablation.csv`
- `results/tables/table_surrogate_response_knowledge_summary.csv`
- `results/tables/table_runtime_estimate_clean.csv`
- `results/figures/figure_surrogate_response_knowledge.png`
- `results/figures/figure_model_agnostic_grouped_cv.png`

## Expected Runtime

Integrity and runtime-estimate scripts should run in seconds. Grouped CV and MLP-based scripts are lightweight but may take several minutes on a laptop, depending on the Python/PyTorch installation. No script executes the dense direct simulator sweep by default.

## Scientific Scope

- The dense direct sweep was not executed; runtime comparisons are estimate-based.
- The hard mask applies only when the branch indicator is observed.
- Structural zeros after masking are guaranteed by construction; the empirical question is whether unmasked surrogates violate support and whether masked surrogates retain useful economy-active accuracy.
- Response-surface analysis is simulator-internal and does not support real-world causal or policy claims.

## Citation

See `CITATION.cff`. Repository URL and DOI should be added after GitHub upload or archival release.
