# Simulator Source

This directory contains the C++ simulator source needed to rerun the affordability-constrained segregation simulations used by the structural-support surrogate experiments.

## Contents

- `cpp/sgnn_runner.cpp`: simulator implementation.
- `CMakeLists.txt`: minimal CMake build file.

## Build

From the repository root:

```bash
cmake -S simulator_source -B simulator_source/build
cmake --build simulator_source/build --config Release
```

On Windows, the executable is usually:

```text
simulator_source/build/Release/sgnn_runner.exe
```

On Linux/macOS, it is usually:

```text
simulator_source/build/sgnn_runner
```

## Expanded Experiment Design

The paper-facing expanded dataset uses:

- sizes: `20, 40`;
- seeds: `1001` through `1025`;
- affordability margins: `0.0, 0.05, 0.10, 0.20`;
- vacancy fractions: `0.15, 0.22`;
- four condition rows per unique invocation:
  - `baseline_noecon`;
  - `baseline_econ`;
  - `with_influencer_noecon`;
  - `with_influencer_econ`.

This gives 400 unique simulator invocations and 1600 condition-specific rows.

## Rerun Commands

Use the wrapper script from the repository root:

```bash
python scripts/00_generate_expanded_dataset_from_simulator.py --runner simulator_source/build/Release/sgnn_runner.exe --workers 4
```

By default this writes a command manifest without running the simulator. To execute the simulator commands, add:

```bash
python scripts/00_generate_expanded_dataset_from_simulator.py --runner simulator_source/build/Release/sgnn_runner.exe --workers 4 --execute
```

The wrapper uses the simulator's strict affordability experiment mode and passes `--no-frames` to avoid generating frame archives.

## Notes

- The processed 1600-row dataset is already included under `data/processed/structural_masking_dataset.csv`.
- Rerunning the simulator is optional and can take substantial time.
- The dense direct sweep used in the runtime estimate is not executed by this release package.
- Large raw simulator outputs are intentionally excluded from Git, but can be regenerated from the included simulator source.
