# NEMAD chemical-domain reliability

[![DOI](https://zenodo.org/badge/1337788406.svg)](https://doi.org/10.5281/zenodo.21987259)

This repository contains the reproducible analysis used to evaluate how
magnetic-temperature regression models behave under ordinary random-like
splits, unseen chemical systems, representation-verified chemical shifts, and
unseen-element stress tests. Curie-temperature (TC) and Neel-temperature (TN)
tasks are analysed separately.

The primary representation uses formula-only Magpie-style composition
descriptors. The primary nonlinear model is scikit-learn's
`HistGradientBoostingRegressor`; median, ridge, and random-forest baselines and
a corrected NEMAD descriptor representation provide robustness comparisons.

## Repository contents

- `src/nemad_reliability/`: data validation, splitting, modelling, uncertainty,
  domain-distance, and reporting code.
- `tests/`: deterministic unit tests and optional raw-data integration tests.
- `config/full.yaml`: frozen full-study configuration.
- `results/`: compact audited tables, figures, and validation summaries.
- `DATA_PROVENANCE.md`: upstream commit, file paths, and SHA-256 digests.
- `REPRODUCIBILITY.md`: execution evidence, corrections, and analysis scope.

Large feature matrices, split manifests, row-level predictions, tuning records,
and other transient full-run artifacts are not included in the repository or
Zenodo release. They can be regenerated from the verified upstream data using
the frozen configuration and documented workflow.

## Installation

Python 3.12 is required. Create an isolated environment and install the project:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[test]'
```

For the closest package-level reproduction, install the pinned environment:

```bash
.venv/bin/python -m pip install -r environment/requirements-lock.txt
.venv/bin/python -m pip install -e . --no-deps
```

## Acquire the frozen public data

```bash
git clone https://github.com/sumanitani/NEMAD-MagneticML.git ../nemad_upstream
git -C ../nemad_upstream checkout f543f18e2b7d1ee80a5e9deddbd52aad7477617e
```

The workflow verifies the exact upstream file sizes and SHA-256 digests before
using the data. Raw upstream CSV files are not redistributed here.

## Run tests

```bash
.venv/bin/python -m pytest
```

When the raw files have not yet been acquired, the two data-integration tests
are skipped; all formula, split, metric, and model-independent unit tests still
run.

## Run the full study

Citation metadata are provided in `CITATION.cff`. Archived software releases
are available at https://doi.org/10.5281/zenodo.21987259.

The software is released under the MIT License. The NEMAD source datasets are
not redistributed and remain subject to the terms of their original provider.
An existing `outputs/full_run/` directory is protected. Replace it only when a
new full execution is intentional:

```bash
.venv/bin/python run_full.py --source-repo ../nemad_upstream --overwrite
```

Then run the post-execution consistency audit and finalization:

```bash
.venv/bin/python audit_outputs.py
.venv/bin/python finalize_results.py
```

## Methodological boundaries

- The dataset supports composition-level, not structure-level, conclusions.
- The chemistry-cluster construction uses no target values, but the target
  distribution is used to choose a size- and distribution-balanced candidate
  holdout. It should not be described as a wholly target-blind split.
- Domain-distance, unseen-element, and ensemble-uncertainty analyses use the
  locked representative split; the main R0/R1G/R1D point comparisons use ten
  repeats.
- XGBoost was not executed. The boosted-tree results refer to
  `HistGradientBoostingRegressor`.

## Citation and licence

Citation metadata are provided in `CITATION.cff`. Archived software releases
are available at https://doi.org/10.5281/zenodo.21987259.

The software is released under the MIT License. The NEMAD source datasets are
not redistributed and remain subject to the terms of their original provider.
