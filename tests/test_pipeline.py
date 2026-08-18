from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer

from nemad_reliability.pipeline import (
    best_group_holdout,
    canonicalize_formula,
    chemistry_cluster_holdout,
    conformal_quantile,
    deterministic_stratified_sample,
    regression_metrics,
    p2_features,
    target_bins,
)


def test_canonical_formula_equivalence() -> None:
    key_a, system_a, _ = canonicalize_formula("Fe2O3")
    key_b, system_b, _ = canonicalize_formula("Fe4O6")
    assert key_a == key_b
    assert system_a == system_b == "Fe-O"


@pytest.mark.parametrize("formula", ["", "not-a-formula", "Fe-2O3"])
def test_invalid_formula_rejected(formula: str) -> None:
    with pytest.raises(Exception):
        canonicalize_formula(formula)


def test_target_bins_are_deterministic() -> None:
    y = pd.Series([1, 1, 2, 3, 5, 8, 13, 21, 34, 55])
    first = target_bins(y, 5).tolist()
    second = target_bins(y.copy(), 5).tolist()
    assert first == second
    assert first == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_stratified_sample_reproducibility() -> None:
    df = pd.DataFrame({"y": np.arange(100, dtype=float), "record_id": np.arange(100)})
    a = deterministic_stratified_sample(df, 40, "y", 5, 42)
    b = deterministic_stratified_sample(df, 40, "y", 5, 42)
    assert a["record_id"].tolist() == b["record_id"].tolist()
    assert len(a) == 40


def test_group_holdout_has_zero_group_overlap() -> None:
    y = pd.Series(np.tile(np.arange(10), 12), dtype=float)
    groups = pd.Series(np.repeat([f"g{i}" for i in range(30)], 4))
    dev, test, _ = best_group_holdout(y, groups, 0.2, 5, 7, 32)
    assert set(groups.iloc[dev]).isdisjoint(set(groups.iloc[test]))
    assert len(dev) + len(test) == len(y)


def test_metrics_toy_arrays() -> None:
    perfect = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert perfect["mae_K"] == 0
    assert perfect["rmse_K"] == 0
    assert perfect["r2"] == 1
    shifted = regression_metrics(np.array([1.0, 2.0]), np.array([2.0, 3.0]))
    assert shifted["mae_K"] == 1
    assert shifted["signed_bias_K"] == 1


def test_metrics_reject_nonfinite() -> None:
    with pytest.raises(ValueError):
        regression_metrics(np.array([1.0, np.nan]), np.array([1.0, 2.0]))


def test_conformal_quantile_manual() -> None:
    residuals = np.arange(1, 11, dtype=float)
    assert conformal_quantile(residuals, alpha=0.1) == 10.0


def test_imputer_statistics_are_training_only() -> None:
    train = np.array([[1.0], [2.0], [np.nan]])
    test = np.array([[10_000.0], [np.nan]])
    imputer = SimpleImputer(strategy="median").fit(train)
    before = imputer.statistics_.copy()
    _ = imputer.transform(test)
    assert np.array_equal(before, imputer.statistics_)
    assert before[0] == 1.5


def test_p2_parser_correction_handles_scientific_notation() -> None:
    sample = pd.DataFrame({
        "Normalized_Composition": ["Fe2.5e-05Zn2.0Zr1.0"],
        "Mean_TC_K": [19.5],
        "Fe": [0.45455],
        "Zn": [0.36364],
        "Zr": [0.18182],
        "Avg_Atomic_Number": [27.0],
        "average_period": [4.0],
        "average_group": [8.0],
        "avg_magnetic_moment": [2.0],
        "Entropy": [1.0],
        "Magnetic_proportion": [0.45455],
        "Rare_Earth_proportion": [0.0],
        "L2_norm": [0.61],
        "unexpected_numeric_field": [999.0],
    })
    features, _ = p2_features(sample, "Mean_TC_K")
    assert features.attrs["corrected_upstream_parser_rows"] == 1
    assert features.loc[0, "Fe"] == pytest.approx(2.5e-05 / 3.000025)
    assert features.loc[0, "Zn"] == pytest.approx(2.0 / 3.000025)
    assert "unexpected_numeric_field" not in features


def test_chemistry_cluster_holdout_is_system_disjoint_and_deterministic() -> None:
    rng = np.random.default_rng(17)
    groups = pd.Series(np.repeat([f"system-{index:02d}" for index in range(30)], 4))
    y = pd.Series(np.tile(np.arange(12, dtype=float), 10) + 1.0)
    primary = pd.DataFrame(rng.normal(size=(len(y), 8)))
    fractions = pd.DataFrame(rng.dirichlet(np.ones(6), size=len(y)))
    first = chemistry_cluster_holdout(y, groups, primary, fractions, 0.20, 5, 42)
    second = chemistry_cluster_holdout(y, groups, primary, fractions, 0.20, 5, 42)
    dev, test, diagnostics = first
    assert np.array_equal(dev, second[0])
    assert np.array_equal(test, second[1])
    assert set(groups.iloc[dev]).isdisjoint(set(groups.iloc[test]))
    assert diagnostics["cluster_features_use_target"] is False
    assert diagnostics["target_used_only_for_candidate_partition_balance"] is True
