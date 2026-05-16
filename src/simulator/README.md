# Simulator Source Notes

The C++ simulator source is included in `simulator_source/`.

Use:

```bash
cmake -S simulator_source -B simulator_source/build
cmake --build simulator_source/build --config Release
```

Then use `scripts/00_generate_expanded_dataset_from_simulator.py` to create the expanded simulator command manifest or to execute the same 400-invocation / 1600-condition-row experiment design.

The default lightweight reproduction scripts use the included processed dataset and do not run simulator jobs unless `--execute` is explicitly passed to the simulator wrapper.
