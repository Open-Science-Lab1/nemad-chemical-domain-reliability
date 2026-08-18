import numpy as np
import pandas as pd
import pytest

from nemad_reliability.full_study import (
    bh_adjust,
    cliffs_delta_fast,
    fixed_target_edges,
    interval_metrics,
    point_metrics,
    ranking_metrics,
    r2_split,
    size_matched_r0,
    target_standardized_mae,
)


def test_extended_metrics_perfect_prediction():
    y = np.arange(1.0, 21.0)
    edges = fixed_target_edges(y)
    result = point_metrics(y, y.copy(), y, edges)
    assert result["mae_K"] == 0
    assert result["rmse_K"] == 0
    assert result["r2"] == 1
    assert result["spearman_rho"] == 1
    assert result["kendall_tau_b"] == 1
    assert result["top_decile_overlap_fraction"] == 1
    assert result["top_decile_ndcg"] == 1


def test_target_standardization_is_equal_bin_weighted():
    y = np.arange(10.0)
    pred = y.copy()
    pred[:5] += 2
    edges = np.array([-np.inf, 4.5, np.inf])
    assert target_standardized_mae(y, pred, edges) == 1.0


def test_interval_metrics_detect_nominal_coverage():
    y = np.arange(10.0)
    lower = y - 1
    upper = y + 1
    result = interval_metrics(y, lower, upper, 0.9)
    assert result["empirical_coverage"] == 1.0
    assert np.isclose(result["coverage_error_points"], 10.0)
    assert result["mean_width_K"] == 2.0


def test_ranking_metrics_reverse_order():
    y = np.arange(1.0, 21.0)
    result = ranking_metrics(y, y[::-1])
    assert np.isclose(result["spearman_rho"], -1.0)
    assert np.isclose(result["kendall_tau_b"], -1.0)
    assert result["top_decile_overlap_fraction"] == 0.0


def test_bh_adjust_is_bounded_and_monotone_by_pvalue():
    p = pd.Series([0.001, 0.02, 0.2, 0.8])
    adjusted = bh_adjust(p)
    assert adjusted.between(0, 1).all()
    assert np.all(np.diff(adjusted.to_numpy()) >= 0)


def test_size_matched_control_is_deterministic_and_bounded():
    frame = pd.DataFrame({"target": np.arange(40.0)})
    shifted = {
        "fit": np.arange(20),
        "calibration": np.arange(8),
        "test": np.arange(12),
    }
    a = size_matched_r0(frame, "target", shifted, 5, 42, "shift")
    b = size_matched_r0(frame, "target", shifted, 5, 42, "shift")
    assert all(np.array_equal(a[k], b[k]) for k in ("fit", "calibration", "test"))
    assert len(a["fit"]) == 20
    assert len(a["calibration"]) == 8
    assert len(a["test"]) == 12


def test_cliffs_delta_matches_pairwise_definition_with_ties():
    x = np.array([1.0, 2.0, 2.0, 4.0])
    y = np.array([1.0, 2.0, 3.0])
    pairwise = np.sign(x[:, None] - y[None, :]).mean()
    assert cliffs_delta_fast(x, y) == pytest.approx(pairwise)


def test_r2_trace_element_membership_uses_canonical_formula_key():
    records = 60
    frame = pd.DataFrame({
        "target": np.linspace(10.0, 600.0, records),
        "canonical_formula_key": [
            "Cu:0.00001|Fe:0.99999" if index in {2, 19, 41} else "Fe:1.0"
            for index in range(records)
        ],
    })
    config = {"pilot": {"calibration_fraction_of_development": 0.20, "target_quantile_bins": 5}}
    split = r2_split(frame, "target", "Cu", config, 123)
    assert set(split["test"]) == {2, 19, 41}
    development = np.r_[split["fit"], split["calibration"]]
    assert not frame.iloc[development]["canonical_formula_key"].str.contains("Cu:").any()
