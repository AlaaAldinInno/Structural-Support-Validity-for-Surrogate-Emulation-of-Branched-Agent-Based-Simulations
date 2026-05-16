# Simulator Build Check

Date: 2026-05-16

## Source Included

- `simulator_source/CMakeLists.txt`
- `simulator_source/cpp/sgnn_runner.cpp`

## Build Commands Tested

```bash
cmake -S simulator_source -B simulator_source/build
cmake --build simulator_source/build --config Release
```

## Result

PASS.

The simulator configured and built successfully with Visual Studio Build Tools/MSVC on the test machine.

The generated `simulator_source/build/` directory was removed after the build check so the release remains source-only. It is ignored by `.gitignore` and should not be committed.

## Expanded Experiment Command Manifest

The wrapper command was tested in manifest-only mode:

```bash
python scripts/00_generate_expanded_dataset_from_simulator.py
```

Output:

- `results/tables/expanded_simulator_command_manifest.csv`

Expected design:

- 400 unique simulator invocations.
- 1600 condition-specific rows.

Actual simulator execution requires adding `--execute`.
