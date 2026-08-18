from __future__ import annotations

import json
import math
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import psutil
import yaml
from scipy.stats import kendalltau, mannwhitneyu, norm, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    ndcg_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import pipeline


FULL_LABEL = "FULL SCIENTIFIC EXECUTION"
MODEL_TO_REPRESENTATION = {
    "Median_P1": ("median", "P1"),
    "Ridge_P1": ("ridge", "P1"),
    "RF_P1": ("rf", "P1"),
    "HGB_P1": ("hgb", "P1"),
    "RF_P2": ("rf", "P2"),
    "HGB_P2": ("hgb", "P2"),
}


def _jsonable(value: Any) -> Any:
    return pipeline._jsonable(value)


def write_json(path: Path, payload: Any) -> None:
    pipeline.write_json(path, payload)


def load_full_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {
        "project", "dataset", "curation", "pilot", "features", "models",
        "full_execution", "uncertainty", "domain", "statistics", "outputs",
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(f"full configuration missing sections: {sorted(missing)}")
    return config


def fixed_target_edges(y: np.ndarray, bins: int = 10) -> np.ndarray:
    """Create cohort-level bins for a descriptive standardized MAE.

    These edges are fixed before model evaluation and are never used to fit a
    model. They use the full frozen cohort and must not be described as a
    training-only quantity.
    """
    edges = np.unique(np.quantile(np.asarray(y, dtype=float), np.linspace(0, 1, bins + 1)))
    if edges.size < 3:
        raise ValueError("target distribution has too few distinct quantile edges")
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def target_standardized_mae(y: np.ndarray, pred: np.ndarray, edges: np.ndarray) -> float:
    labels = np.digitize(y, edges[1:-1], right=True)
    values = [np.mean(np.abs(y[labels == b] - pred[labels == b])) for b in np.unique(labels)]
    return float(np.mean(values))


def ranking_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    n = len(y)
    if n < 2 or np.unique(y).size < 2 or np.unique(pred).size < 2:
        rho = tau = None
    else:
        rho_v = spearmanr(y, pred).statistic
        tau_v = kendalltau(y, pred).statistic
        rho = float(rho_v) if np.isfinite(rho_v) else None
        tau = float(tau_v) if np.isfinite(tau_v) else None
    k = max(1, int(math.ceil(0.10 * n)))
    true_top = set(np.argsort(y)[-k:])
    predicted_top = set(np.argsort(pred)[-k:])
    overlap = len(true_top & predicted_top)
    binary_relevance = np.zeros(n, dtype=float)
    binary_relevance[list(true_top)] = 1.0
    ndcg = float(ndcg_score(binary_relevance.reshape(1, -1), pred.reshape(1, -1)))
    return {
        "spearman_rho": rho,
        "kendall_tau_b": tau,
        "top_decile_ndcg": ndcg,
        "top_decile_overlap_fraction": float(overlap / k),
        "top_decile_precision": float(overlap / k),
        "top_decile_recall": float(overlap / k),
    }


def point_metrics(
    y: np.ndarray,
    pred: np.ndarray,
    train_y: np.ndarray,
    target_edges: np.ndarray,
) -> dict[str, float | None]:
    y, pred, train_y = map(lambda a: np.asarray(a, dtype=float), (y, pred, train_y))
    if y.shape != pred.shape or y.size == 0:
        raise ValueError("point metric arrays must have matching non-zero shapes")
    if not (np.isfinite(y).all() and np.isfinite(pred).all() and np.isfinite(train_y).all()):
        raise ValueError("point metrics require finite inputs")
    iqr = float(np.subtract(*np.quantile(train_y, [0.75, 0.25])))
    result: dict[str, float | None] = {
        "mae_K": float(mean_absolute_error(y, pred)),
        "rmse_K": float(math.sqrt(mean_squared_error(y, pred))),
        "median_absolute_error_K": float(np.median(np.abs(y - pred))),
        "r2": float(r2_score(y, pred)),
        "signed_bias_K": float(np.mean(pred - y)),
        "normalized_mae_train_iqr": float(mean_absolute_error(y, pred) / iqr) if iqr > 0 else None,
        "target_bin_standardized_mae_K": target_standardized_mae(y, pred, target_edges),
    }
    result.update(ranking_metrics(y, pred))
    return result


def winkler_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    width = upper - lower
    penalty_low = (2.0 / alpha) * (lower - y) * (y < lower)
    penalty_high = (2.0 / alpha) * (y - upper) * (y > upper)
    return float(np.mean(width + penalty_low + penalty_high))


def interval_metrics(
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    nominal: float,
) -> dict[str, float]:
    if np.any(upper < lower):
        raise ValueError("interval upper bound is below lower bound")
    covered = (y >= lower) & (y <= upper)
    width = upper - lower
    coverage = float(np.mean(covered))
    return {
        "nominal_coverage": nominal,
        "empirical_coverage": coverage,
        "coverage_error_points": 100.0 * (coverage - nominal),
        "mean_width_K": float(np.mean(width)),
        "median_width_K": float(np.median(width)),
        "winkler_score_K": winkler_score(y, lower, upper, 1.0 - nominal),
    }


def cliffs_delta_fast(x: np.ndarray, y: np.ndarray) -> float:
    u = mannwhitneyu(np.asarray(x), np.asarray(y), alternative="two-sided").statistic
    return float(2.0 * u / (len(x) * len(y)) - 1.0)


def bootstrap_difference_ci(
    shifted: np.ndarray,
    reference: np.ndarray,
    statistic: str,
    repetitions: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    out = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        sx = rng.choice(shifted, len(shifted), replace=True)
        rx = rng.choice(reference, len(reference), replace=True)
        if statistic == "median":
            out[i] = np.median(sx) - np.median(rx)
        elif statistic == "mean":
            out[i] = np.mean(sx) - np.mean(rx)
        else:
            raise ValueError(statistic)
    return [float(v) for v in np.quantile(out, [0.025, 0.975])]


def paired_repeat_ci(values: np.ndarray, repetitions: int, seed: int) -> list[float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        boots[i] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(v) for v in np.quantile(boots, [0.025, 0.975])]


def bh_adjust(pvalues: pd.Series) -> pd.Series:
    values = pvalues.to_numpy(dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 1.0
    for reverse_rank, index in enumerate(order[::-1], start=1):
        rank = len(values) - reverse_rank + 1
        running = min(running, values[index] * len(values) / rank)
        adjusted[index] = running
    return pd.Series(np.clip(adjusted, 0, 1), index=pvalues.index)


def make_model(kind: str, config: dict[str, Any], seed: int, params: dict[str, Any] | None = None):
    params = dict(params or {})
    if kind == "ridge":
        alpha = float(params.pop("alpha", 1.0))
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha, **params)),
        ])
    if kind == "rf":
        base = dict(config["models"]["random_forest"])
        base.update(params)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(random_state=seed, **base)),
        ])
    if kind == "hgb":
        base = dict(config["models"]["hist_gradient_boosting"])
        base.update(params)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(random_state=seed, **base)),
        ])
    raise ValueError(f"unknown model kind: {kind}")


def tuning_candidates(kind: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    if kind == "ridge":
        return [{"alpha": value} for value in config["models"]["ridge"]["alpha_grid"]]
    if kind == "rf":
        return [
            {"max_depth": None, "min_samples_leaf": 1, "max_features": 0.7},
            {"max_depth": None, "min_samples_leaf": 2, "max_features": 0.7},
            {"max_depth": 20, "min_samples_leaf": 2, "max_features": 1.0},
            {"max_depth": 14, "min_samples_leaf": 4, "max_features": 0.7},
        ]
    if kind == "hgb":
        return [
            {"learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 1.0},
            {"learning_rate": 0.08, "max_leaf_nodes": 31, "l2_regularization": 1.0},
            {"learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 2.0},
            {"learning_rate": 0.08, "max_leaf_nodes": 15, "l2_regularization": 0.5},
        ]
    raise ValueError(kind)


def tune_model(
    kind: str,
    x: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    group_aware: bool,
    config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    n_splits = int(config["models"]["tuning"]["inner_folds"])
    if group_aware:
        splitter = GroupKFold(n_splits=n_splits)
        folds = list(splitter.split(x, y, groups))
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(splitter.split(x, y))
    rows = []
    for candidate_id, params in enumerate(tuning_candidates(kind, config)):
        fold_mae = []
        for fold, (train_idx, valid_idx) in enumerate(folds):
            fit_params = dict(params)
            # Structural RF settings are tuned with a smaller forest, then the
            # frozen full forest size is restored for final fits.
            if kind == "rf":
                fit_params["n_estimators"] = 60
            model = make_model(kind, config, seed + candidate_id * 100 + fold, fit_params)
            model.fit(x.iloc[train_idx], y[train_idx])
            pred = model.predict(x.iloc[valid_idx])
            fold_mae.append(mean_absolute_error(y[valid_idx], pred))
        rows.append({
            "candidate_id": candidate_id,
            "params_json": json.dumps(params, sort_keys=True),
            "mean_validation_mae_K": float(np.mean(fold_mae)),
            "std_validation_mae_K": float(np.std(fold_mae, ddof=1)),
        })
    table = pd.DataFrame(rows).sort_values(["mean_validation_mae_K", "candidate_id"])
    best = json.loads(table.iloc[0]["params_json"])
    return best, table


def fit_predict_model(
    kind: str,
    x: pd.DataFrame,
    y: np.ndarray,
    fit_idx: np.ndarray,
    calibration_idx: np.ndarray,
    test_idx: np.ndarray,
    config: dict[str, Any],
    seed: int,
    params: dict[str, Any] | None,
    log1p_target: bool = False,
) -> tuple[Any, np.ndarray, np.ndarray, float]:
    start = time.perf_counter()
    if kind == "median":
        value = float(np.median(y[fit_idx]))
        cal_pred = np.full(len(calibration_idx), value)
        test_pred = np.full(len(test_idx), value)
        return None, cal_pred, test_pred, time.perf_counter() - start
    model = make_model(kind, config, seed, params)
    train_y = np.log1p(y[fit_idx]) if log1p_target else y[fit_idx]
    model.fit(x.iloc[fit_idx], train_y)
    cal_pred = model.predict(x.iloc[calibration_idx])
    test_pred = model.predict(x.iloc[test_idx])
    if log1p_target:
        cal_pred = np.expm1(cal_pred)
        test_pred = np.expm1(test_pred)
    return model, cal_pred, test_pred, time.perf_counter() - start


@dataclass
class SplitBundle:
    regimes: dict[str, dict[str, Any]]
    manifest: pd.DataFrame
    audits: dict[str, dict[str, Any]]


def select_anchors(task_data: pipeline.TaskData, maximum: int) -> tuple[pd.DataFrame, list[str]]:
    table = pipeline.anchor_feasibility(task_data)
    eligible = table[table["eligible"]]
    selected: list[str] = []
    for category in ("transition_metal", "rare_earth", "main_group_or_other"):
        selected.extend(eligible[eligible["category"] == category].head(2)["element"].tolist())
    if len(selected) < maximum:
        selected.extend([e for e in eligible["element"] if e not in selected])
    return table, selected[:maximum]


def r2_split(
    frame: pd.DataFrame,
    target: str,
    element: str,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    # Element identity comes from the validated pymatgen canonical key, never
    # from frozen upstream numeric fraction columns that can round trace
    # fractions to zero.
    token = re.compile(rf"(?:^|\|){re.escape(element)}:")
    mask = frame["canonical_formula_key"].astype(str).str.contains(token).to_numpy()
    test_idx = np.flatnonzero(mask)
    dev_idx = np.flatnonzero(~mask)
    fit_idx, cal_idx = pipeline.split_fit_calibration(
        dev_idx, frame[target],
        float(config["pilot"]["calibration_fraction_of_development"]),
        int(config["pilot"]["target_quantile_bins"]), seed,
    )
    if frame.iloc[np.r_[fit_idx, cal_idx]]["canonical_formula_key"].astype(str).str.contains(token).any():
        raise RuntimeError(f"R2-{element}: anchor present in development")
    return {
        "fit": fit_idx,
        "calibration": cal_idx,
        "test": test_idx,
        "diagnostics": {
            "anchor_element": element,
            "anchor_prevalence_in_development": 0.0,
            "test_fraction": len(test_idx) / len(frame),
        },
    }


def size_matched_r0(
    frame: pd.DataFrame,
    target: str,
    shifted: dict[str, Any],
    q: int,
    seed: int,
    label: str,
) -> dict[str, Any]:
    all_idx = np.arange(len(frame))
    bins = pipeline.target_bins(frame[target], q)
    dev_idx, test_idx = train_test_split(
        all_idx, test_size=len(shifted["test"]), random_state=seed,
        stratify=bins,
    )
    local_bins = pipeline.target_bins(frame.iloc[dev_idx][target].reset_index(drop=True), q)
    fit_local, cal_local = train_test_split(
        np.arange(len(dev_idx)), test_size=len(shifted["calibration"]),
        random_state=seed + 1, stratify=local_bins,
    )
    result = {
        "fit": np.sort(dev_idx[fit_local]),
        "calibration": np.sort(dev_idx[cal_local]),
        "test": np.sort(test_idx),
        "diagnostics": {
            "matched_to": label,
            "construction": "independent ordinary target-stratified split with exact partition sizes",
        },
    }
    for part in ("fit", "calibration", "test"):
        result["diagnostics"][f"{part}_requested"] = len(shifted[part])
        result["diagnostics"][f"{part}_actual"] = len(result[part])
        if len(result[part]) != len(shifted[part]):
            raise RuntimeError(f"exact size matching failed for {label} {part}")
    return result


def build_splits(
    frame: pd.DataFrame,
    target: str,
    x1: pd.DataFrame,
    fractions: pd.DataFrame,
    config: dict[str, Any],
    seed: int,
    anchors: list[str],
) -> SplitBundle:
    regimes = pipeline.make_splits(frame, target, x1, fractions, config, seed)
    q = int(config["pilot"]["target_quantile_bins"])
    regimes["R0M_R1G"] = size_matched_r0(frame, target, regimes["R1G"], q, seed + 300, "R1G")
    regimes["R0M_R1D"] = size_matched_r0(frame, target, regimes["R1D"], q, seed + 301, "R1D")
    for offset, element in enumerate(anchors):
        regimes[f"R2_{element}"] = r2_split(frame, target, element, config, seed + 400 + offset)
    manifest = pipeline.split_manifest(frame, regimes, str(frame.iloc[0]["record_id"]).split("-")[0])
    audits = {name: pipeline.validate_split(frame, split, name) for name, split in regimes.items()}
    for name, audit in audits.items():
        if name.startswith("R2_"):
            audit["anchor_absent_from_development"] = True
            audit["passes"] = audit["passes"] and True
        if not audit["passes"]:
            raise RuntimeError(f"leakage assertion failed for {name}: {audit}")
    return SplitBundle(regimes, manifest, audits)


def full_domain_distances(
    x_primary: pd.DataFrame,
    fractions: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    config: dict[str, Any],
    seed: int,
    compute_auc: bool,
) -> dict[str, Any]:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(imputer.fit_transform(x_primary.iloc[train_idx]))
    test_scaled = scaler.transform(imputer.transform(x_primary.iloc[test_idx]))
    cap = min(int(config["domain"]["pca_max_components"]), train_scaled.shape[0] - 1, train_scaled.shape[1])
    solver = "randomized" if min(train_scaled.shape) > 200 else "full"
    pca = PCA(n_components=cap, svd_solver=solver, random_state=seed)
    train_emb = pca.fit_transform(train_scaled)
    test_emb = pca.transform(test_scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    keep = int(np.searchsorted(cumulative, float(config["domain"]["pca_variance"])) + 1)
    keep = max(1, min(keep, cap))
    train_emb, test_emb = train_emb[:, :keep], test_emb[:, :keep]
    neighbours = min(int(config["domain"]["neighbours"]), len(train_idx))
    d1 = NearestNeighbors(n_neighbors=neighbours).fit(train_emb).kneighbors(test_emb)[0]

    train_fraction = np.sqrt(np.clip(fractions.iloc[train_idx].to_numpy(dtype=float), 0, None))
    test_fraction = np.sqrt(np.clip(fractions.iloc[test_idx].to_numpy(dtype=float), 0, None))
    d2 = NearestNeighbors(n_neighbors=neighbours).fit(train_fraction).kneighbors(test_fraction)[0]
    d2 /= math.sqrt(2.0)
    auc = None
    if compute_auc:
        domain_x = np.vstack([train_emb, test_emb])
        domain_y = np.r_[np.zeros(len(train_emb), dtype=int), np.ones(len(test_emb), dtype=int)]
        cv = StratifiedKFold(
            n_splits=int(config["domain"]["domain_classifier_folds"]),
            shuffle=True, random_state=seed,
        )
        probability = cross_val_predict(
            LogisticRegression(max_iter=2000, random_state=seed), domain_x, domain_y,
            cv=cv, method="predict_proba", n_jobs=1,
        )[:, 1]
        auc = float(roc_auc_score(domain_y, probability))
    return {
        "d1_min": d1[:, 0],
        "d1_mean_k": d1.mean(axis=1),
        "d2_min": d2[:, 0],
        "d2_mean_k": d2.mean(axis=1),
        "pca_components_retained": keep,
        "pca_variance_retained": float(cumulative[keep - 1]),
        "domain_classifier_auc": auc,
    }


def global_conformal_bounds(
    y_cal: np.ndarray,
    cal_pred: np.ndarray,
    test_pred: np.ndarray,
    nominal: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    q = pipeline.conformal_quantile(np.abs(y_cal - cal_pred), 1.0 - nominal)
    return test_pred - q, test_pred + q, q


def high_temperature_summary(
    y: np.ndarray,
    pred: np.ndarray,
    systems: np.ndarray,
    threshold: float,
    min_records: int,
    min_systems: int,
) -> dict[str, Any]:
    mask = y >= threshold
    n = int(mask.sum())
    system_count = int(pd.Series(systems[mask]).nunique()) if n else 0
    status = "inferential" if n >= min_records and system_count >= min_systems else "descriptive"
    if n:
        mae = float(mean_absolute_error(y[mask], pred[mask]))
        bias = float(np.mean(pred[mask] - y[mask]))
    else:
        mae = bias = None
    predicted_mask = pred >= threshold
    true_positive = int(np.sum(mask & predicted_mask))
    precision = true_positive / int(predicted_mask.sum()) if predicted_mask.sum() else None
    recall = true_positive / n if n else None
    return {
        "threshold_K": threshold,
        "records": n,
        "chemical_systems": system_count,
        "status": status,
        "mae_K": mae,
        "signed_bias_K": bias,
        "threshold_precision": precision,
        "threshold_recall": recall,
    }


def evaluate_combination(
    task: str,
    frame: pd.DataFrame,
    target: str,
    x: pd.DataFrame,
    split: dict[str, Any],
    combination: str,
    regime: str,
    repeat: int,
    config: dict[str, Any],
    target_edges: np.ndarray,
    tuned_params: dict[str, Any] | None,
    distances: dict[str, np.ndarray] | None,
    seed: int,
    log1p_target: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    kind, representation = MODEL_TO_REPRESENTATION[combination]
    fit_idx = np.asarray(split["fit"])
    cal_idx = np.asarray(split["calibration"])
    test_idx = np.asarray(split["test"])
    y = frame[target].to_numpy(dtype=float)
    _, cal_pred, test_pred, elapsed = fit_predict_model(
        kind, x, y, fit_idx, cal_idx, test_idx, config, seed, tuned_params,
        log1p_target=log1p_target,
    )
    metrics = point_metrics(y[test_idx], test_pred, y[fit_idx], target_edges)
    threshold = float(config["full_execution"]["high_temperature_K"][task])
    high_temp = high_temperature_summary(
        y[test_idx], test_pred,
        frame.iloc[test_idx]["chemical_system"].to_numpy(), threshold,
        int(config["full_execution"]["high_temperature_min_records"]),
        int(config["full_execution"]["high_temperature_min_systems"]),
    )
    interval_summary: dict[str, Any] = {}
    interval_columns: dict[str, np.ndarray] = {}
    for nominal in config["uncertainty"]["nominal_coverages"]:
        lower, upper, q = global_conformal_bounds(y[cal_idx], cal_pred, test_pred, float(nominal))
        tag = int(round(float(nominal) * 100))
        interval_columns[f"global_lower_{tag}"] = lower
        interval_columns[f"global_upper_{tag}"] = upper
        interval_summary[f"global_{tag}"] = {
            **interval_metrics(y[test_idx], lower, upper, float(nominal)),
            "half_width_K": q,
            "calibration_test_disjoint": len(set(cal_idx) & set(test_idx)) == 0,
        }
    prediction = pd.DataFrame({
        "task": task,
        "regime": regime,
        "repeat": repeat,
        "combination": combination,
        "model": kind,
        "representation": representation,
        "target_transform": "log1p" if log1p_target else "raw",
        "record_id": frame.iloc[test_idx]["record_id"].to_numpy(),
        "chemical_system": frame.iloc[test_idx]["chemical_system"].to_numpy(),
        "y_true_K": y[test_idx],
        "y_pred_K": test_pred,
        "absolute_error_K": np.abs(y[test_idx] - test_pred),
    })
    for name, values in interval_columns.items():
        prediction[name] = values
    if distances is not None:
        for name in ("d1_min", "d1_mean_k", "d2_min", "d2_mean_k"):
            prediction[name] = distances[name]
    summary = {
        "label": FULL_LABEL,
        "task": task,
        "regime": regime,
        "repeat": repeat,
        "combination": combination,
        "model": kind,
        "representation": representation,
        "target_transform": "log1p" if log1p_target else "raw",
        "fit_records": len(fit_idx),
        "calibration_records": len(cal_idx),
        "test_records": len(test_idx),
        **metrics,
        "negative_predictions": int(np.sum(test_pred < 0)),
        "all_predictions_finite": bool(np.isfinite(test_pred).all()),
        "training_seconds": elapsed,
        "high_temperature": high_temp,
        "intervals": interval_summary,
        "tuned_params": tuned_params or {},
    }
    return summary, prediction


def ensemble_analysis(
    task: str,
    frame: pd.DataFrame,
    target: str,
    x: pd.DataFrame,
    split: dict[str, Any],
    combination: str,
    regime: str,
    config: dict[str, Any],
    tuned_params: dict[str, Any] | None,
    distances: dict[str, np.ndarray] | None,
    seed: int,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    kind, representation = MODEL_TO_REPRESENTATION[combination]
    fit_idx = np.asarray(split["fit"])
    cal_idx = np.asarray(split["calibration"])
    test_idx = np.asarray(split["test"])
    y = frame[target].to_numpy(dtype=float)
    members = int(config["uncertainty"]["ensemble_members"])
    rng = np.random.default_rng(seed)
    cal_members = np.empty((members, len(cal_idx)), dtype=float)
    test_members = np.empty((members, len(test_idx)), dtype=float)
    start = time.perf_counter()
    for member in range(members):
        boot_fit = rng.choice(fit_idx, len(fit_idx), replace=True)
        member_params = dict(tuned_params or {})
        if kind == "rf":
            member_params["n_estimators"] = min(50, int(config["models"]["random_forest"]["n_estimators"]))
        _, cal_pred, test_pred, _ = fit_predict_model(
            kind, x, y, boot_fit, cal_idx, test_idx, config,
            seed + member + 1, member_params,
        )
        cal_members[member] = cal_pred
        test_members[member] = test_pred
    cal_mean = cal_members.mean(axis=0)
    test_mean = test_members.mean(axis=0)
    cal_spread = cal_members.std(axis=0, ddof=1)
    test_spread = test_members.std(axis=0, ddof=1)
    positive = cal_spread[cal_spread > 0]
    epsilon = float(np.quantile(positive, float(config["uncertainty"]["epsilon_positive_spread_quantile"]))) if len(positive) else 1e-8
    rows: list[dict[str, Any]] = []
    prediction = pd.DataFrame({
        "task": task,
        "regime": regime,
        "combination": combination,
        "model": kind,
        "representation": representation,
        "record_id": frame.iloc[test_idx]["record_id"].to_numpy(),
        "chemical_system": frame.iloc[test_idx]["chemical_system"].to_numpy(),
        "y_true_K": y[test_idx],
        "ensemble_mean_K": test_mean,
        "ensemble_spread_K": test_spread,
    })
    if distances is not None:
        for name in ("d1_min", "d2_min"):
            prediction[name] = distances[name]
    for nominal in config["uncertainty"]["nominal_coverages"]:
        nominal = float(nominal)
        alpha = 1.0 - nominal
        tag = int(round(100 * nominal))
        q_global = pipeline.conformal_quantile(np.abs(y[cal_idx] - cal_mean), alpha)
        global_lower, global_upper = test_mean - q_global, test_mean + q_global
        scores = np.abs(y[cal_idx] - cal_mean) / (cal_spread + epsilon)
        q_scaled = pipeline.conformal_quantile(scores, alpha)
        scaled_lower = test_mean - q_scaled * (test_spread + epsilon)
        scaled_upper = test_mean + q_scaled * (test_spread + epsilon)
        z = float(norm.ppf(1.0 - alpha / 2.0))
        raw_lower, raw_upper = test_mean - z * test_spread, test_mean + z * test_spread
        for method, lower, upper in (
            ("raw_gaussian_ensemble", raw_lower, raw_upper),
            ("global_split_conformal", global_lower, global_upper),
            ("ensemble_scaled_conformal", scaled_lower, scaled_upper),
        ):
            values = interval_metrics(y[test_idx], lower, upper, nominal)
            rows.append({
                "task": task, "regime": regime, "combination": combination,
                "model": kind, "representation": representation,
                "members": members, "nominal_coverage": nominal, "method": method,
                "epsilon_K": epsilon if method == "ensemble_scaled_conformal" else None,
                "elapsed_seconds_all_members": time.perf_counter() - start,
                **values,
            })
            prediction[f"{method}_lower_{tag}"] = lower
            prediction[f"{method}_upper_{tag}"] = upper

        if regime in {"R1G", "R1D"}:
            test_systems = frame.iloc[test_idx]["chemical_system"].astype(str).to_numpy()
            unique = np.unique(test_systems)
            srng = np.random.default_rng(seed + tag)
            srng.shuffle(unique)
            calibration_systems = set(unique[:max(1, int(math.ceil(0.20 * len(unique))))])
            shift_cal = np.array([s in calibration_systems for s in test_systems])
            shift_eval = ~shift_cal
            if shift_cal.sum() >= 20 and shift_eval.sum() >= 20:
                shift_q = pipeline.conformal_quantile(np.abs(y[test_idx][shift_cal] - test_mean[shift_cal]), alpha)
                shift_lower = test_mean[shift_eval] - shift_q
                shift_upper = test_mean[shift_eval] + shift_q
                rows.append({
                    "task": task, "regime": regime, "combination": combination,
                    "model": kind, "representation": representation,
                    "members": members, "nominal_coverage": nominal,
                    "method": "shift_aware_group_disjoint_conformal",
                    "shift_calibration_records": int(shift_cal.sum()),
                    "shift_evaluation_records": int(shift_eval.sum()),
                    "shift_system_overlap": 0,
                    "epsilon_K": None,
                    "elapsed_seconds_all_members": time.perf_counter() - start,
                    **interval_metrics(y[test_idx][shift_eval], shift_lower, shift_upper, nominal),
                })
    prediction["absolute_error_K"] = np.abs(prediction["y_true_K"] - prediction["ensemble_mean_K"])
    return rows, prediction


def domain_contrast_table(
    task: str,
    repeat: int,
    distance_by_regime: dict[str, dict[str, Any]],
    config: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    rows = []
    reference = distance_by_regime["R0"]
    repetitions = min(1000, int(config["statistics"]["bootstrap_repetitions"]))
    for regime in ("R1G", "R1D"):
        shifted = distance_by_regime[regime]
        rep_results = []
        for metric in ("d1_min", "d2_min"):
            shift_values = shifted[metric]
            reference_values = reference[metric]
            ci = bootstrap_difference_ci(
                shift_values, reference_values, "median", repetitions,
                seed + (1 if metric == "d1_min" else 2),
            )
            delta = cliffs_delta_fast(shift_values, reference_values)
            row = {
                "task": task,
                "repeat": repeat,
                "regime": regime,
                "distance": metric,
                "shift_median": float(np.median(shift_values)),
                "r0_median": float(np.median(reference_values)),
                "median_difference": float(np.median(shift_values) - np.median(reference_values)),
                "median_difference_ci_low": ci[0],
                "median_difference_ci_high": ci[1],
                "cliffs_delta": delta,
                "domain_classifier_auc": shifted.get("domain_classifier_auc"),
            }
            rows.append(row)
            rep_results.append(row)
        auc = shifted.get("domain_classifier_auc")
        passed = (
            auc is not None
            and auc >= float(config["domain"]["auc_minimum"])
            and all(r["median_difference_ci_low"] > 0 for r in rep_results)
            and all(r["cliffs_delta"] >= float(config["domain"]["cliff_small"]) for r in rep_results)
            and any(r["cliffs_delta"] >= float(config["domain"]["cliff_medium"]) for r in rep_results)
        )
        for row in rows[-2:]:
            row["representation_verified_shift"] = bool(passed)
    return pd.DataFrame(rows)


def distance_reliability_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    correlation_rows = []
    quintile_rows = []
    subset = predictions[
        (predictions["combination"] == "HGB_P1")
        & (predictions["target_transform"] == "raw")
        & predictions["d1_min"].notna()
    ].copy()
    for keys, group in subset.groupby(["task", "regime", "repeat"], sort=True):
        for distance in ("d1_min", "d2_min"):
            result = spearmanr(group[distance], group["absolute_error_K"])
            correlation_rows.append({
                "task": keys[0], "regime": keys[1], "repeat": keys[2],
                "distance": distance,
                "spearman_distance_absolute_error": float(result.statistic),
                "pvalue": float(result.pvalue),
                "causal_interpretation_permitted": False,
            })
        try:
            group["distance_quintile"] = pd.qcut(
                group["d1_min"].rank(method="first"), 5, labels=False
            ).astype(int) + 1
        except ValueError:
            continue
        for quintile, qgroup in group.groupby("distance_quintile"):
            row = {
                "task": keys[0], "regime": keys[1], "repeat": keys[2],
                "distance_quintile": int(quintile), "records": len(qgroup),
                "d1_median": float(qgroup["d1_min"].median()),
                "mae_K": float(qgroup["absolute_error_K"].mean()),
            }
            for tag in (90, 95):
                lower, upper = f"global_lower_{tag}", f"global_upper_{tag}"
                if lower in qgroup and upper in qgroup:
                    row[f"global_coverage_{tag}"] = float(np.mean(
                        (qgroup["y_true_K"] >= qgroup[lower])
                        & (qgroup["y_true_K"] <= qgroup[upper])
                    ))
                    row[f"global_mean_width_{tag}_K"] = float(np.mean(qgroup[upper] - qgroup[lower]))
            quintile_rows.append(row)
    correlations = pd.DataFrame(correlation_rows)
    if not correlations.empty:
        correlations["pvalue_fdr_bh"] = bh_adjust(correlations["pvalue"])
    return correlations, pd.DataFrame(quintile_rows)


def primary_contrasts(metrics: pd.DataFrame, config: dict[str, Any], seed: int) -> pd.DataFrame:
    primary = metrics[
        (metrics["combination"] == "HGB_P1")
        & (metrics["target_transform"] == "raw")
        & metrics["regime"].isin(["R0", "R1G", "R1D"])
    ].copy()
    interval_cols = []
    if "coverage_90" in primary:
        interval_cols.append("coverage_90")
    rows = []
    measures = ["mae_K", "spearman_rho", "top_decile_ndcg", *interval_cols]
    reps = int(config["statistics"]["bootstrap_repetitions"])
    for task in sorted(primary["task"].unique()):
        task_frame = primary[primary["task"] == task]
        reference = task_frame[task_frame["regime"] == "R0"].set_index("repeat")
        for regime in ("R1G", "R1D"):
            shifted = task_frame[task_frame["regime"] == regime].set_index("repeat")
            common = reference.index.intersection(shifted.index)
            for measure in measures:
                difference = shifted.loc[common, measure].to_numpy(dtype=float) - reference.loc[common, measure].to_numpy(dtype=float)
                ci = paired_repeat_ci(difference, reps, seed + len(rows))
                row = {
                    "task": task, "regime": regime, "reference": "R0",
                    "measure": measure, "repeats": len(common),
                    "mean_shift_minus_r0": float(np.mean(difference)),
                    "ci_low": ci[0], "ci_high": ci[1],
                }
                if measure == "mae_K":
                    ratios = shifted.loc[common, measure].to_numpy(dtype=float) / reference.loc[common, measure].to_numpy(dtype=float)
                    ratio_ci = paired_repeat_ci(ratios, reps, seed + 1000 + len(rows))
                    row.update({
                        "mean_ratio": float(np.mean(ratios)),
                        "ratio_ci_low": ratio_ci[0], "ratio_ci_high": ratio_ci[1],
                        "practically_material_degradation": bool(
                            ratio_ci[0] >= float(config["full_execution"]["practical_effects"]["mae_ratio"])
                        ),
                        "equivalent_within_bound": bool(
                            ratio_ci[0] > 1 / float(config["full_execution"]["practical_effects"]["mae_ratio"])
                            and ratio_ci[1] < float(config["full_execution"]["practical_effects"]["mae_ratio"])
                        ),
                    })
                elif measure in {"spearman_rho", "top_decile_ndcg"}:
                    bound_key = "spearman_drop" if measure == "spearman_rho" else "ndcg_drop"
                    bound = float(config["full_execution"]["practical_effects"][bound_key])
                    row["practically_material_degradation"] = bool(ci[1] <= -bound)
                    row["equivalent_within_bound"] = bool(ci[0] > -bound and ci[1] < bound)
                elif measure == "coverage_90":
                    bound = float(config["full_execution"]["practical_effects"]["coverage_shortfall_points"]) / 100
                    row["practically_material_degradation"] = bool(ci[1] <= -bound)
                    row["equivalent_within_bound"] = bool(ci[0] > -bound and ci[1] < bound)
                rows.append(row)
    return pd.DataFrame(rows)


def set_publication_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 600, "font.size": 8.0,
        "axes.labelsize": 8.0, "axes.titlesize": 8.6, "legend.fontsize": 7.0,
        "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "axes.linewidth": 0.8, "lines.linewidth": 1.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "font.family": "DejaVu Sans",
    })


def save_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def create_figures(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    uq: pd.DataFrame,
    domain: pd.DataFrame,
    output: Path,
    dpi: int,
) -> list[str]:
    set_publication_style()
    colors = {"R0": "#3b6ea8", "R1G": "#7a7a7a", "R1D": "#c44e52"}
    files: list[str] = []

    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.03, 0.58, 0.18, 0.24, "Frozen NEMAD\nTC and TN cohorts"),
        (0.29, 0.58, 0.18, 0.24, "Validated formulas\nP1 and P2 features"),
        (0.55, 0.58, 0.18, 0.24, "R0 / R1G / R1D\nplus R2 stress tests"),
        (0.79, 0.58, 0.18, 0.24, "Fit / calibration / test\nleakage assertions"),
        (0.18, 0.13, 0.25, 0.24, "Point and ranking\nMAE, rho, nDCG, tail retrieval"),
        (0.57, 0.13, 0.25, 0.24, "Interval and domain reliability\ncoverage, width, D1 and D2"),
    ]
    for x, y, w, h, label in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
            linewidth=1.0, edgecolor="#333333", facecolor="#f2f4f7",
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7.4)
    arrow = dict(arrowstyle="-|>", color="#444444", linewidth=1.1, shrinkA=3, shrinkB=3)
    for x1, x2 in ((0.21, 0.29), (0.47, 0.55), (0.73, 0.79)):
        ax.annotate("", xy=(x2, 0.70), xytext=(x1, 0.70), arrowprops=arrow)
    ax.annotate("", xy=(0.305, 0.37), xytext=(0.70, 0.58), arrowprops=arrow)
    ax.annotate("", xy=(0.695, 0.37), xytext=(0.86, 0.58), arrowprops=arrow)
    ax.text(0.5, 0.94, "Leakage-controlled full-study design", ha="center", va="center", fontsize=9, weight="bold")
    path = output / "figure_1_study_design"
    save_figure(fig, path, dpi)
    files.extend([str(path.with_suffix(".png")), str(path.with_suffix(".pdf"))])

    primary = metrics[(metrics["combination"] == "HGB_P1") & (metrics["target_transform"] == "raw")]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
    for ax, task in zip(axes, ("TC", "TN")):
        data = primary[(primary["task"] == task) & primary["regime"].isin(colors)]
        regimes = list(colors)
        means = [data[data["regime"] == r]["mae_K"].mean() for r in regimes]
        stds = [data[data["regime"] == r]["mae_K"].std(ddof=1) for r in regimes]
        ax.bar(regimes, means, yerr=stds, capsize=3, color=[colors[r] for r in regimes])
        for j, regime in enumerate(regimes):
            values = data[data["regime"] == regime]["mae_K"].to_numpy()
            ax.scatter(np.full(len(values), j), values, color="black", s=8, zorder=3)
        ax.set_title(f"{task}: point reliability")
        ax.set_ylabel("MAE (K)")
    fig.tight_layout(w_pad=3.2)
    fig.subplots_adjust(wspace=0.38)
    path = output / "figure_3_point_reliability"
    save_figure(fig, path, dpi)
    files.extend([str(path.with_suffix(".png")), str(path.with_suffix(".pdf"))])

    subset = predictions[
        (predictions["combination"] == "HGB_P1")
        & (predictions["target_transform"] == "raw")
        & (predictions["repeat"] == 0)
        & predictions["d1_min"].notna()
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
    for ax, task in zip(axes, ("TC", "TN")):
        for regime in colors:
            data = subset[(subset["task"] == task) & (subset["regime"] == regime)]
            if data.empty:
                continue
            bins = pd.qcut(data["d1_min"].rank(method="first"), 10, labels=False)
            grouped = data.assign(bin=bins).groupby("bin").agg(
                distance=("d1_min", "median"), error=("absolute_error_K", "mean")
            )
            ax.plot(grouped["distance"], grouped["error"], marker="o", ms=3, label=regime, color=colors[regime])
        ax.set_title(f"{task}: error versus D1 distance")
        ax.set_xlabel("Nearest-training D1 distance")
        ax.set_ylabel("Mean absolute error (K)")
    axes[0].legend(frameon=False)
    fig.tight_layout(w_pad=3.2)
    path = output / "figure_4_error_vs_distance"
    save_figure(fig, path, dpi)
    files.extend([str(path.with_suffix(".png")), str(path.with_suffix(".pdf"))])

    rank_measures = [("spearman_rho", "Spearman rho"), ("top_decile_ndcg", "Top-decile nDCG")]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
    for ax, (measure, label) in zip(axes, rank_measures):
        positions = np.arange(2)
        width = 0.24
        for j, regime in enumerate(colors):
            vals = [primary[(primary["task"] == task) & (primary["regime"] == regime)][measure].mean() for task in ("TC", "TN")]
            ax.bar(positions + (j - 1) * width, vals, width, label=regime, color=colors[regime])
        ax.set_xticks(positions, ["TC", "TN"])
        ax.set_ylabel(label)
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False)
    fig.tight_layout(w_pad=3.2)
    path = output / "figure_5_ranking_reliability"
    save_figure(fig, path, dpi)
    files.extend([str(path.with_suffix(".png")), str(path.with_suffix(".pdf"))])

    uq90 = uq[(uq["nominal_coverage"] == 0.90) & uq["regime"].isin(colors)].copy()
    if not uq90.empty:
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
        methods = ["raw_gaussian_ensemble", "global_split_conformal", "ensemble_scaled_conformal"]
        labels = ["Raw ensemble", "Global conformal", "Scaled conformal"]
        for ax, task in zip(axes, ("TC", "TN")):
            data = uq90[uq90["task"] == task]
            positions = np.arange(len(methods))
            width = 0.24
            for j, regime in enumerate(colors):
                values = [data[(data["regime"] == regime) & (data["method"] == m)]["empirical_coverage"].mean() for m in methods]
                ax.bar(positions + (j - 1) * width, values, width, label=regime, color=colors[regime])
            ax.axhline(0.90, color="black", linestyle="--", linewidth=1)
            ax.set_xticks(positions, labels, rotation=20, ha="right")
            ax.set_ylim(0, 1)
            ax.set_ylabel("Empirical coverage")
            ax.set_title(task)
        axes[0].legend(frameon=False)
        fig.tight_layout(w_pad=3.2)
        path = output / "figure_6_interval_coverage"
        save_figure(fig, path, dpi)
        files.extend([str(path.with_suffix(".png")), str(path.with_suffix(".pdf"))])

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
    for ax, task in zip(axes, ("TC", "TN")):
        data = domain[(domain["task"] == task) & (domain["repeat"] == 0)]
        for regime in ("R1G", "R1D"):
            block = data[data["regime"] == regime]
            x = np.arange(len(block)) + (0 if regime == "R1G" else 0.35)
            ax.bar(x, block["cliffs_delta"], width=0.35, label=regime, color=colors[regime])
        ax.set_xticks([0.175, 1.175], ["D1", "D2"])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axhline(float(0.147), color="#555555", linestyle=":", linewidth=0.9)
        ax.axhline(float(0.33), color="#555555", linestyle="--", linewidth=0.9)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Cliff's delta versus R0")
        ax.set_title(f"{task}: domain separation")
    axes[0].legend(frameon=False)
    fig.tight_layout(w_pad=3.2)
    path = output / "figure_2_domain_separation"
    save_figure(fig, path, dpi)
    files.extend([str(path.with_suffix(".png")), str(path.with_suffix(".pdf"))])

    return files


def flatten_metric_summary(summary: dict[str, Any]) -> dict[str, Any]:
    row = {k: v for k, v in summary.items() if not isinstance(v, (dict, list))}
    high = summary["high_temperature"]
    for key, value in high.items():
        row[f"high_temperature_{key}"] = value
    for name, values in summary["intervals"].items():
        tag = name.split("_")[-1]
        row[f"coverage_{tag}"] = values["empirical_coverage"]
        row[f"coverage_error_{tag}_points"] = values["coverage_error_points"]
        row[f"mean_interval_width_{tag}_K"] = values["mean_width_K"]
        row[f"winkler_{tag}_K"] = values["winkler_score_K"]
    row["tuned_params_json"] = json.dumps(summary["tuned_params"], sort_keys=True)
    return row


def run_task_full(
    task_data: pipeline.TaskData,
    config: dict[str, Any],
    active: Path,
    seed: int,
) -> dict[str, Any]:
    task = task_data.task
    frame = task_data.curated.reset_index(drop=True).copy()
    target = task_data.target
    task_dir = active / "tasks" / task
    for name in ("features", "manifests", "predictions", "tuning", "uncertainty"):
        (task_dir / name).mkdir(parents=True, exist_ok=True)
    print(f"[{task}] generating full-cohort P1/P2 features for {len(frame)} records", flush=True)
    x1, feature_meta, feature_report = pipeline.generate_features(frame, task_data.formula)
    x2, p2_columns = pipeline.p2_features(frame, target, task_data.formula)
    feature_report.update({
        "label": FULL_LABEL,
        "comparison_features": len(p2_columns),
        "comparison_missing_cells": int(x2.isna().sum().sum()),
        "comparison_rows_corrected_for_upstream_scientific_notation_parser": int(
            x2.attrs.get("corrected_upstream_parser_rows", 0)
        ),
        "full_curated_records": len(frame),
    })
    if feature_report["failed_rows"] or feature_report["missing_cells"] or feature_report["comparison_missing_cells"]:
        raise RuntimeError(f"{task}: full feature generation failed: {feature_report}")
    feature_meta.to_csv(task_dir / "features" / "p1_metadata.csv", index=False)
    if bool(config["outputs"]["save_full_features"]):
        x1_out = x1.copy()
        x1_out.insert(0, "record_id", frame["record_id"])
        x2_out = x2.copy()
        x2_out.insert(0, "record_id", frame["record_id"])
        x1_out.to_csv(task_dir / "features" / "p1_full.csv.gz", index=False, compression="gzip")
        x2_out.to_csv(task_dir / "features" / "p2_full.csv.gz", index=False, compression="gzip")
    write_json(task_dir / "features" / "feature_report.json", feature_report)
    fractions = x2[[c for c in pipeline.ELEMENT_COLUMNS if c in x2.columns]]
    feature_map = {"P1": x1, "P2": x2}
    target_edges = fixed_target_edges(frame[target].to_numpy(dtype=float))
    anchor_table, anchors = select_anchors(task_data, int(config["full_execution"]["r2_max_anchors"]))
    anchor_table.to_csv(task_dir / "anchor_feasibility.csv", index=False)
    write_json(task_dir / "selected_anchors.json", {
        "task": task, "selection_uses_targets_or_predictions": False,
        "selected_anchors": anchors,
    })

    repeats = int(config["full_execution"]["split_repeats"])
    robustness_repeats = int(config["full_execution"]["robustness_repeats"])
    log_repeats = int(config["full_execution"]["log1p_repeats"])
    tuning_repeat = int(config["models"]["tuning"]["repeat"])
    tuning_cache: dict[tuple[str, str], dict[str, Any]] = {}
    tuning_rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    uq_rows: list[dict[str, Any]] = []
    uq_predictions: list[pd.DataFrame] = []
    domain_rows: list[pd.DataFrame] = []
    split_audits: dict[str, Any] = {}
    representative: dict[str, Any] = {}

    for repeat in range(repeats):
        repeat_seed = seed + repeat * 1000
        print(f"[{task}] split/model repeat {repeat + 1}/{repeats}", flush=True)
        bundle = build_splits(frame, target, x1, fractions, config, repeat_seed, anchors)
        bundle.manifest.insert(1, "repeat", repeat)
        bundle.manifest.to_csv(task_dir / "manifests" / f"splits_repeat_{repeat:02d}.csv.gz", index=False, compression="gzip")
        split_audits[str(repeat)] = bundle.audits

        distance_by_regime: dict[str, dict[str, Any]] = {}
        if repeat == 0:
            for regime in ["R0", "R1G", "R1D", *[f"R2_{a}" for a in anchors]]:
                split = bundle.regimes[regime]
                train_domain = np.r_[split["fit"], split["calibration"]]
                distance_by_regime[regime] = full_domain_distances(
                    x1, fractions, train_domain, split["test"], config,
                    repeat_seed + 500 + len(distance_by_regime),
                    compute_auc=regime in {"R1G", "R1D"},
                )
            domain_rows.append(domain_contrast_table(
                task, repeat, distance_by_regime, config, repeat_seed + 700
            ))

        core_combinations = ["Median_P1", "HGB_P1"]
        if repeat < robustness_repeats:
            core_combinations.extend(config["full_execution"]["robustness_combinations"])
        core_combinations = list(dict.fromkeys(core_combinations))

        if repeat == tuning_repeat:
            for regime in config["full_execution"]["regimes"]:
                split = bundle.regimes[regime]
                for combination in [c for c in core_combinations if c != "Median_P1"]:
                    kind, representation = MODEL_TO_REPRESENTATION[combination]
                    key = (regime, combination)
                    best, table = tune_model(
                        kind,
                        feature_map[representation].iloc[split["fit"]].reset_index(drop=True),
                        frame[target].to_numpy(dtype=float)[split["fit"]],
                        frame.iloc[split["fit"]]["chemical_system"].astype(str).to_numpy(),
                        regime in {"R1G", "R1D"}, config,
                        repeat_seed + 100 + len(tuning_cache),
                    )
                    tuning_cache[key] = best
                    table.insert(0, "task", task)
                    table.insert(1, "regime", regime)
                    table.insert(2, "combination", combination)
                    table["selected"] = table["params_json"] == json.dumps(best, sort_keys=True)
                    tuning_rows.append(table)
            pd.concat(tuning_rows, ignore_index=True).to_csv(task_dir / "tuning" / "inner_cv_results.csv", index=False)
            write_json(task_dir / "tuning" / "selected_parameters.json", {
                f"{regime}|{combo}": params for (regime, combo), params in tuning_cache.items()
            })

        for regime in config["full_execution"]["regimes"]:
            split = bundle.regimes[regime]
            distances = distance_by_regime.get(regime)
            for combination in core_combinations:
                _, representation = MODEL_TO_REPRESENTATION[combination]
                params = None if combination == "Median_P1" else tuning_cache[(regime, combination)]
                summary, prediction = evaluate_combination(
                    task, frame, target, feature_map[representation], split,
                    combination, regime, repeat, config, target_edges, params,
                    distances, repeat_seed + len(metric_rows) + 1,
                )
                metric_rows.append(flatten_metric_summary(summary))
                prediction_frames.append(prediction)
                if repeat == 0 and combination == "HGB_P1":
                    representative[regime] = {
                        "split": split, "params": params,
                        "prediction": prediction.copy(), "seed": repeat_seed + len(metric_rows),
                    }

            if repeat < log_repeats and regime in {"R0", "R1D"}:
                params = tuning_cache[(regime, "HGB_P1")]
                summary, prediction = evaluate_combination(
                    task, frame, target, x1, split, "HGB_P1", regime, repeat,
                    config, target_edges, params, distances,
                    repeat_seed + 800 + repeat, log1p_target=True,
                )
                metric_rows.append(flatten_metric_summary(summary))
                prediction_frames.append(prediction)

        for shifted in ("R1G", "R1D"):
            regime = f"R0M_{shifted}"
            split = bundle.regimes[regime]
            params = tuning_cache[("R0", "HGB_P1")]
            summary, prediction = evaluate_combination(
                task, frame, target, x1, split, "HGB_P1", regime, repeat,
                config, target_edges, params, None, repeat_seed + 900 + repeat,
            )
            metric_rows.append(flatten_metric_summary(summary))
            prediction_frames.append(prediction)

        if repeat == 0:
            for anchor in anchors:
                regime = f"R2_{anchor}"
                for combination in config["full_execution"]["r2_models"]:
                    _, representation = MODEL_TO_REPRESENTATION[combination]
                    params = tuning_cache[("R1D", combination)]
                    summary, prediction = evaluate_combination(
                        task, frame, target, feature_map[representation], bundle.regimes[regime],
                        combination, regime, repeat, config, target_edges, params,
                        distance_by_regime.get(regime), repeat_seed + 1000 + len(metric_rows),
                    )
                    metric_rows.append(flatten_metric_summary(summary))
                    prediction_frames.append(prediction)

            for regime in config["uncertainty"]["ensemble_regimes"]:
                for combination in config["uncertainty"]["ensemble_models"]:
                    _, representation = MODEL_TO_REPRESENTATION[combination]
                    rows, prediction = ensemble_analysis(
                        task, frame, target, feature_map[representation], bundle.regimes[regime],
                        combination, regime, config, tuning_cache[(regime, combination)],
                        distance_by_regime.get(regime), repeat_seed + 2000 + len(uq_rows),
                    )
                    uq_rows.extend(rows)
                    uq_predictions.append(prediction)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    uncertainty = pd.DataFrame(uq_rows)
    uncertainty_predictions = pd.concat(uq_predictions, ignore_index=True)
    domain = pd.concat(domain_rows, ignore_index=True)
    metrics.to_csv(task_dir / "metrics.csv", index=False)
    if bool(config["outputs"]["save_row_predictions"]):
        predictions.to_csv(task_dir / "predictions" / "point_predictions.csv.gz", index=False, compression="gzip")
        uncertainty_predictions.to_csv(task_dir / "uncertainty" / "ensemble_predictions.csv.gz", index=False, compression="gzip")
    uncertainty.to_csv(task_dir / "uncertainty" / "interval_metrics.csv", index=False)
    domain.to_csv(task_dir / "domain_contrasts.csv", index=False)
    write_json(task_dir / "split_audits.json", split_audits)

    # Exact representative rerun: same data, parameters, and seed must reproduce predictions.
    reproducibility = []
    for regime, item in representative.items():
        split = item["split"]
        _, _, rerun_pred, _ = fit_predict_model(
            "hgb", x1, frame[target].to_numpy(dtype=float), split["fit"],
            split["calibration"], split["test"], config, item["seed"], item["params"],
        )
        original = item["prediction"]["y_pred_K"].to_numpy(dtype=float)
        reproducibility.append({
            "task": task, "regime": regime,
            "records": len(original),
            "exactly_identical": bool(np.array_equal(original, rerun_pred)),
            "max_absolute_difference": float(np.max(np.abs(original - rerun_pred))),
        })
    write_json(task_dir / "representative_rerun.json", reproducibility)
    return {
        "task": task,
        "audit": task_data.audit,
        "feature_report": feature_report,
        "selected_anchors": anchors,
        "metrics": metrics,
        "predictions": predictions,
        "uncertainty": uncertainty,
        "uncertainty_predictions": uncertainty_predictions,
        "domain": domain,
        "split_audits": split_audits,
        "reproducibility": reproducibility,
    }


def summarize_model_robustness(metrics: pd.DataFrame) -> pd.DataFrame:
    subset = metrics[
        metrics["regime"].isin(["R0", "R1G", "R1D"])
        & (metrics["target_transform"] == "raw")
    ]
    rows = []
    for (task, combination, regime), block in subset.groupby(["task", "combination", "regime"]):
        rows.append({
            "task": task, "combination": combination, "regime": regime,
            "repeats": len(block), "mae_mean_K": block["mae_K"].mean(),
            "mae_sd_K": block["mae_K"].std(ddof=1),
            "spearman_mean": block["spearman_rho"].mean(),
            "ndcg_mean": block["top_decile_ndcg"].mean(),
            "coverage_90_mean": block["coverage_90"].mean(),
        })
    return pd.DataFrame(rows)


def run_full_study(
    config_path: Path,
    source_repo: Path,
    overwrite: bool = False,
) -> Path:
    project_root = config_path.resolve().parents[1]
    config = load_full_config(config_path.resolve())
    pipeline.PILOT_LABEL = FULL_LABEL
    final = project_root / config["outputs"]["root"]
    if final.exists() and not overwrite:
        raise FileExistsError(
            f"output directory already exists: {final}; pass overwrite=True to replace it"
        )
    active = project_root / "_active_full"
    if active.exists():
        shutil.rmtree(active)
    for name in ("audit", "tasks", "tables", "figures", "logs"):
        (active / name).mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, active / "full_config.yaml")
    start = time.perf_counter()
    process = psutil.Process()
    rss_start = process.memory_info().rss
    print("[full-study] verifying frozen data and curating full cohorts", flush=True)
    manifest = pipeline.acquire_and_verify(config, source_repo.resolve(), project_root)
    environment = pipeline.environment_report()
    environment["label"] = FULL_LABEL
    environment["approved_boosting_model"] = config["models"]["approved_boosting_model"]
    environment["executed_boosting_model"] = config["models"]["executed_boosting_model"]
    environment["boosting_substitution_reason"] = config["models"]["substitution_reason"]
    write_json(active / "audit" / "dataset_manifest.json", manifest)
    write_json(active / "audit" / "environment.json", environment)

    task_objects = [
        pipeline.audit_and_curate_task(task, spec, project_root, config)
        for task, spec in config["dataset"]["files"].items()
    ]
    inherited_audit_root = project_root / "_active_run" / "audit"
    if inherited_audit_root.exists():
        for task_data in task_objects:
            source = inherited_audit_root / task_data.task
            destination = active / "audit" / task_data.task
            if source.exists():
                shutil.copytree(source, destination, dirs_exist_ok=True)
        shutil.rmtree(project_root / "_active_run", ignore_errors=True)
    results = []
    master_seed = int(config["project"]["master_seed"])
    for index, task_data in enumerate(task_objects):
        results.append(run_task_full(task_data, config, active, master_seed + index * 100000))

    metrics = pd.concat([item["metrics"] for item in results], ignore_index=True)
    predictions = pd.concat([item["predictions"] for item in results], ignore_index=True)
    uq = pd.concat([item["uncertainty"] for item in results], ignore_index=True)
    domain = pd.concat([item["domain"] for item in results], ignore_index=True)
    metrics.to_csv(active / "tables" / "all_metrics.csv", index=False)
    uq.to_csv(active / "tables" / "uncertainty_metrics.csv", index=False)
    domain.to_csv(active / "tables" / "domain_separation.csv", index=False)
    robustness = summarize_model_robustness(metrics)
    robustness.to_csv(active / "tables" / "model_representation_robustness.csv", index=False)
    contrasts = primary_contrasts(metrics, config, master_seed + 900000)
    contrasts.to_csv(active / "tables" / "primary_contrasts.csv", index=False)
    correlations, quintiles = distance_reliability_tables(predictions)
    correlations.to_csv(active / "tables" / "distance_error_associations.csv", index=False)
    quintiles.to_csv(active / "tables" / "distance_quintiles.csv", index=False)
    figures = create_figures(
        metrics, predictions, uq, domain, active / "figures",
        int(config["outputs"]["figure_dpi"]),
    )
    relative_figures = [Path(path).relative_to(active).as_posix() for path in figures]

    table1 = pd.DataFrame([{
        "task": item["task"],
        "raw_rows": item["audit"]["raw_rows"],
        "excluded_rows": item["audit"]["excluded_rows"],
        "canonical_records": item["audit"]["retained_after_collapse"],
        "chemical_systems": item["audit"]["chemical_systems"],
        "canonical_duplicate_groups": item["audit"]["canonical_duplicate_groups"],
        "target_min_K": item["audit"]["target_min_K"],
        "target_max_K": item["audit"]["target_max_K"],
    } for item in results])
    table1.to_csv(active / "tables" / "table_1_cohort_audit.csv", index=False)

    r1d_full_pass = all(
        bool(item["domain"].query("regime == 'R1D'")["representation_verified_shift"].all())
        for item in results
    )
    all_splits_pass = all(
        audit["passes"]
        for item in results for repeats in item["split_audits"].values() for audit in repeats.values()
    )
    all_reproducible = all(
        row["exactly_identical"] for item in results for row in item["reproducibility"]
    )
    qc = {
        "label": FULL_LABEL,
        "data_gate": all(
            item["audit"]["retained_after_collapse"] > 1000
            and item["audit"]["parseable_formulas"] == item["audit"]["raw_rows"]
            for item in results
        ),
        "feature_gate": all(
            item["feature_report"]["failed_rows"] == 0
            and item["feature_report"]["missing_cells"] == 0
            and item["feature_report"]["comparison_missing_cells"] == 0
            for item in results
        ),
        "leakage_gate": all_splits_pass,
        "model_gate": bool(metrics["all_predictions_finite"].all()) and set(metrics["task"]) == {"TC", "TN"},
        "ranking_gate": bool(metrics["spearman_rho"].notna().any() and metrics["top_decile_ndcg"].notna().all()),
        "uncertainty_gate": bool(
            not uq.empty
            and uq["empirical_coverage"].between(0, 1).all()
            and (uq["members"] == int(config["uncertainty"]["ensemble_members"])).all()
        ),
        "domain_gate_r1d": r1d_full_pass,
        "reproducibility_gate": all_reproducible,
        "approved_xgboost_executed": False,
        "boosting_family_substitution_audited": True,
    }
    write_json(active / "audit" / "quality_control_gates.json", qc)
    resource = {
        "label": FULL_LABEL,
        "elapsed_seconds": time.perf_counter() - start,
        "rss_start_bytes": rss_start,
        "rss_end_bytes": process.memory_info().rss,
        "gpu_used": False,
        "logical_cpus": psutil.cpu_count(logical=True),
        "normal_workstation_completed": True,
        "figure_files": relative_figures,
    }
    write_json(active / "audit" / "resource_report.json", resource)
    summary = {
        "label": FULL_LABEL,
        "tasks": [item["task"] for item in results],
        "metric_rows": len(metrics),
        "point_prediction_rows": len(predictions),
        "uncertainty_rows": len(uq),
        "domain_contrast_rows": len(domain),
        "selected_anchors": {item["task"]: item["selected_anchors"] for item in results},
        "quality_control": qc,
        "resource": resource,
        "methodology_deviation": {
            "approved": "XGBoost",
            "executed": "scikit-learn HistGradientBoostingRegressor",
            "reason": config["models"]["substitution_reason"],
            "scientific_effect": "boosted-tree family retained, but exact XGBoost robustness claim is unavailable",
        },
    }
    write_json(active / "audit" / "execution_summary.json", summary)
    if final.exists():
        if not overwrite:
            raise FileExistsError(f"output directory appeared during execution: {final}")
        shutil.rmtree(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(active), str(final))
    print(f"[full-study] complete: {final}", flush=True)
    return final / "audit" / "execution_summary.json"
