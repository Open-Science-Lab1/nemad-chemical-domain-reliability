# Reproducibility record

## Frozen scientific baseline

This public release is derived from the repaired full-study execution package.
The numerical baseline was independently audited in a subsequent results
audit. The public-release cleanup changes packaging, paths, test reporting, and
documentation; it does not change stored scientific tables, figures, row-level
predictions, or uncertainty results.

## Verified execution evidence

- 20 automated tests passed in the recorded execution environment.
- 232 post-run internal-consistency checks passed.
- 164 independent results-audit checks passed.
- 268 metric groups and 88 uncertainty rows were reproduced.
- 595,507 row predictions were audited.
- Exact representative reruns had a maximum absolute difference of 0.0 K.

The cleaned public release additionally passes 24 tests, including the two
raw-data checksum/schema integration tests. Twenty-one selected scientific
tables and figures are byte-identical to the audited baseline. A direct
equivalence check of the refactored P2 feature selection on 200 TC and 200 TN
rows found identical columns and a maximum absolute feature difference of 0.0.

## Recorded corrections and deviation

- Duplicate formulas are aggregated using the unweighted arithmetic mean.
- Trace-Cu membership for record `TC-00184` uses the canonical formula key.
- Size-matched ordinary controls use exact partition sizes.
- One damaged gzip artifact was regenerated and checked against its intact
  prefix; no primary scientific result changed.
- The executed boosted-tree model is scikit-learn's
  `HistGradientBoostingRegressor`. XGBoost was unavailable in the frozen
  execution environment, so this release makes no exact-XGBoost claim.

## Scope of representative analyses

Domain-distance contrasts, unseen-element stress tests, and ensemble
uncertainty analyses are evaluated on the locked representative split
(`repeat = 0`). The R0/R1G/R1D point-prediction comparisons use ten split
repeats. These scopes should be described explicitly in manuscripts and reuse.
