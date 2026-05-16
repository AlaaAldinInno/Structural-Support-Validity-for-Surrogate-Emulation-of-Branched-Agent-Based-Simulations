# Naming Cleanup Report

## Cleanup Actions

- Created a new neutral release folder: `github_release_structural_masking/`.
- Used neutral package naming: `structural_masking`.
- Added the actual C++ simulator source under `simulator_source/` and removed the previous source-not-bundled placeholder wording.
- Excluded manuscript source files, compiled manuscript files, template files, and old manuscript folders.
- Packaged `data/processed/structural_masking_dataset.csv` as the expanded 1600-row condition-specific dataset.
- Removed old provenance/path columns from the packaged dataset before final packaging.
- Removed Python cache artifacts after test execution.

## Forbidden-String Scan

After cleanup, the release folder was scanned for old manuscript names, personal paths, and manuscript build artifacts outside data/result tables. The schema notes that the historical 144-row dataset was not overwritten; this is retained as dataset provenance, not as the primary evidence. The simulator source retains inherited internal command identifiers such as `run_structural_core_revised_strict`; these are implementation names required by the runner, not the repository identity.

## Manuscript Artifact Check

No manuscript `.tex`, `.pdf`, `.aux`, `.bbl`, `.blg`, `.out`, `.toc`, or `.synctex.gz` files are present in the release folder. Generated LaTeX table drafts are retained under `tables/` and `results/tables/` because they are reproducibility artifacts, not manuscript source.

## Status

PASS.
