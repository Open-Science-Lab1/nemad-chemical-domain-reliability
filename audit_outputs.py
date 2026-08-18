from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "full_run"
TABLES = OUT / "tables"
TASKS = ("TC", "TN")
BOOTSTRAPS = 2000
SEED = 20260809


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_additive(
    frame: pd.DataFrame,
    value: np.ndarray,
    cluster: bool,
    repetitions: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(value, dtype=float)
    estimates = np.empty(repetitions, dtype=float)
    if not cluster:
        n = len(values)
        for i in range(repetitions):
            estimates[i] = np.mean(values[rng.integers(0, n, n)])
    else:
        grouped = pd.DataFrame({"cluster": frame["chemical_system"], "value": values}).groupby("cluster")["value"].agg(["sum", "count"])
        sums = grouped["sum"].to_numpy(dtype=float)
        counts = grouped["count"].to_numpy(dtype=float)
        n_groups = len(grouped)
        for i in range(repetitions):
            chosen = rng.integers(0, n_groups, n_groups)
            estimates[i] = sums[chosen].sum() / counts[chosen].sum()
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    metrics = pd.read_csv(TABLES / "all_metrics.csv")
    uq = pd.read_csv(TABLES / "uncertainty_metrics.csv")
    domain = pd.read_csv(TABLES / "domain_separation.csv")
    predictions = pd.concat([
        pd.read_csv(OUT / "tasks" / task / "predictions" / "point_predictions.csv.gz")
        for task in TASKS
    ], ignore_index=True)

    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool, detail: object) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise AssertionError(f"{name}: {detail}")

    metric_keys = ["task", "regime", "repeat", "combination", "target_transform"]
    prediction_counts = predictions.groupby(metric_keys).size().rename("prediction_records")
    metric_counts = metrics.set_index(metric_keys)["test_records"]
    joined = metric_counts.to_frame().join(prediction_counts, how="outer")
    check("metric_key_uniqueness", not metrics.duplicated(metric_keys).any(), len(metrics))
    check(
        "prediction_counts_match_metric_rows",
        bool(joined.notna().all().all() and (joined["test_records"] == joined["prediction_records"]).all()),
        {"metric_rows": len(metrics), "prediction_rows": len(predictions)},
    )
    check("all_predictions_finite", bool(np.isfinite(predictions["y_pred_K"]).all()), len(predictions))
    check("all_targets_finite_positive", bool(np.isfinite(predictions["y_true_K"]).all() and (predictions["y_true_K"] > 0).all()), len(predictions))
    for tag, nominal in ((90, 0.90), (95, 0.95)):
        coverage = predictions.assign(
            covered=(predictions["y_true_K"] >= predictions[f"global_lower_{tag}"])
            & (predictions["y_true_K"] <= predictions[f"global_upper_{tag}"])
        ).groupby(metric_keys)["covered"].mean()
        expected = metrics.set_index(metric_keys)[f"coverage_{tag}"]
        difference = (coverage - expected).abs().max()
        check(f"recomputed_global_coverage_{tag}", bool(difference < 1e-12), float(difference))

    inferred = (
        (metrics["high_temperature_records"] >= 100)
        & (metrics["high_temperature_chemical_systems"] >= 20)
    )
    expected_status = np.where(inferred, "inferential", "descriptive")
    check("high_temperature_status_rule", bool((metrics["high_temperature_status"] == expected_status).all()), int(inferred.sum()))

    all_split_audits = []
    for task in TASKS:
        audit = json.loads((OUT / "tasks" / task / "split_audits.json").read_text())
        check(f"{task}_ten_split_repeats", len(audit) == 10, len(audit))
        for repeat, regimes in audit.items():
            all_split_audits.extend(regimes.values())
            for regime in ("R1G", "R1D"):
                report = regimes[regime]
                check(
                    f"{task}_{repeat}_{regime}_system_independence",
                    report["development_test_chemical_system_overlap"] == 0,
                    report["development_test_chemical_system_overlap"],
                )
                check(
                    f"{task}_{repeat}_{regime}_formula_independence",
                    report["canonical_formula_overlap"] == 0,
                    report["canonical_formula_overlap"],
                )
        for repeat in range(10):
            manifest = pd.read_csv(OUT / "tasks" / task / "manifests" / f"splits_repeat_{repeat:02d}.csv.gz")
            for regime in sorted(r for r in manifest["regime"].unique() if r.startswith("R2_")):
                anchor = regime.split("_", 1)[1]
                development = manifest[(manifest["regime"] == regime) & manifest["partition"].isin(["fit", "calibration"])]
                token = re.compile(rf"(?:^|\|){re.escape(anchor)}:")
                present = development["canonical_formula_key"].astype(str).str.contains(token).any()
                check(f"{task}_{repeat}_{regime}_anchor_absent", not bool(present), len(development))

    check("all_saved_split_audits_pass", all(item["passes"] for item in all_split_audits), len(all_split_audits))

    primary = metrics[
        (metrics["combination"] == "HGB_P1")
        & (metrics["target_transform"] == "raw")
    ]
    for task in TASKS:
        for shift in ("R1G", "R1D"):
            shift_rows = primary[(primary["task"] == task) & (primary["regime"] == shift)].set_index("repeat")
            matched_rows = primary[(primary["task"] == task) & (primary["regime"] == f"R0M_{shift}")].set_index("repeat")
            for partition in ("fit_records", "calibration_records"):
                check(
                    f"{task}_{shift}_{partition}_size_match",
                    bool((shift_rows[partition] == matched_rows[partition]).all()),
                    int((shift_rows[partition] - matched_rows[partition]).abs().max()),
                )

    check(
        "r1d_representation_verified_both_targets",
        bool(domain.query("regime == 'R1D'").groupby("task")["representation_verified_shift"].all().all()),
        domain.query("regime == 'R1D'")["domain_classifier_auc"].tolist(),
    )
    check(
        "r1g_not_mislabeled_as_verified_shift",
        bool((~domain.query("regime == 'R1G'")["representation_verified_shift"]).all()),
        domain.query("regime == 'R1G'")["domain_classifier_auc"].tolist(),
    )
    check("uq_uses_30_members", bool((uq["members"] == 30).all()), sorted(uq["members"].unique().tolist()))
    check("uq_coverage_bounded", bool(uq["empirical_coverage"].between(0, 1).all()), len(uq))
    check("uq_width_positive", bool((uq["mean_width_K"] > 0).all()), len(uq))

    for task in TASKS:
        rerun = json.loads((OUT / "tasks" / task / "representative_rerun.json").read_text())
        check(f"{task}_representative_exact_reruns", all(row["exactly_identical"] and row["max_absolute_difference"] == 0 for row in rerun), rerun)

    bootstrap_rows = []
    selected = predictions[
        (predictions["combination"] == "HGB_P1")
        & (predictions["target_transform"] == "raw")
        & (
            predictions["regime"].isin(["R0", "R1G", "R1D"])
            | predictions["regime"].str.startswith("R2_")
        )
    ]
    for offset, (keys, group) in enumerate(selected.groupby(["task", "regime", "repeat"], sort=True)):
        cluster = keys[1] != "R0"
        mae_low, mae_high = bootstrap_additive(
            group, group["absolute_error_K"].to_numpy(), cluster, BOOTSTRAPS,
            SEED + offset * 2,
        )
        covered = (
            (group["y_true_K"] >= group["global_lower_90"])
            & (group["y_true_K"] <= group["global_upper_90"])
        ).astype(float).to_numpy()
        cov_low, cov_high = bootstrap_additive(
            group, covered, cluster, BOOTSTRAPS, SEED + offset * 2 + 1,
        )
        bootstrap_rows.extend([
            {
                "task": keys[0], "regime": keys[1], "repeat": keys[2],
                "metric": "mae_K", "estimate": float(group["absolute_error_K"].mean()),
                "ci_low": mae_low, "ci_high": mae_high,
                "resampling_unit": "chemical_system" if cluster else "row",
                "bootstrap_repetitions": BOOTSTRAPS,
            },
            {
                "task": keys[0], "regime": keys[1], "repeat": keys[2],
                "metric": "coverage_90", "estimate": float(covered.mean()),
                "ci_low": cov_low, "ci_high": cov_high,
                "resampling_unit": "chemical_system" if cluster else "row",
                "bootstrap_repetitions": BOOTSTRAPS,
            },
        ])
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(TABLES / "hierarchical_bootstrap_intervals.csv", index=False)
    check("hierarchical_bootstrap_complete", len(bootstrap) > 0 and (bootstrap["bootstrap_repetitions"] == 2000).all(), len(bootstrap))

    figure_paths = []
    for number in range(1, 7):
        matches = list((OUT / "figures").glob(f"figure_{number}_*.png")) + list((OUT / "figures").glob(f"figure_{number}_*.pdf"))
        figure_paths.extend(matches)
        check(f"figure_{number}_png_and_pdf", len(matches) == 2 and all(path.stat().st_size > 1000 for path in matches), [str(p.name) for p in matches])

    checksums = {}
    for path in sorted(TABLES.glob("*.csv")):
        checksums[str(path.relative_to(OUT))] = sha256(path)
    result = {
        "label": "POST-RUN TECHNICAL AUDIT",
        "decision_scope": "technical and internal-consistency audit",
        "checks_passed": sum(row["passed"] for row in checks),
        "checks_failed": sum(not row["passed"] for row in checks),
        "all_checks_passed": all(row["passed"] for row in checks),
        "metric_rows": len(metrics),
        "prediction_rows": len(predictions),
        "uq_rows": len(uq),
        "hierarchical_bootstrap_rows": len(bootstrap),
        "known_execution_deviation": {
            "planned_model": "XGBoost",
            "executed_substitute": "HistGradientBoostingRegressor",
            "exact_xgboost_claim_permitted": False,
        },
        "resource_measurement_correction": {
            "wall_time_seconds_valid": True,
            "rss_start_end_values_valid": False,
            "reason": "process RSS telemetry returned the same implausible sandbox-wrapper value; memory magnitude is not claimed",
        },
        "checks": checks,
        "table_sha256": checksums,
    }
    (OUT / "audit" / "postrun_technical_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["checks_passed", "checks_failed", "all_checks_passed", "hierarchical_bootstrap_rows"]}, indent=2))


if __name__ == "__main__":
    main()
