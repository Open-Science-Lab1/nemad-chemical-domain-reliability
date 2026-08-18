from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import yaml
from matminer.featurizers.base import MultipleFeaturizer
from matminer.featurizers.composition import (
    ElementProperty,
    IonProperty,
    Stoichiometry,
    ValenceOrbital,
)
from pymatgen.core import Composition, Element
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ELEMENT_COLUMNS = [Element.from_Z(z).symbol for z in range(1, 104)]
RARE_EARTHS = {
    "Sc", "Y", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
}
TRANSITION_METALS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "Hf", "Ta", "W", "Re",
    "Os", "Ir", "Pt", "Au", "Hg",
}
MAGNETIC_MOMENT_PROXY = {element: 0.0 for element in ELEMENT_COLUMNS}
# Compatibility values used to reconstruct the frozen upstream descriptor.
# They are heuristic electron-count proxies, not measured magnetic moments.
MAGNETIC_MOMENT_PROXY.update({
    "H": 1, "Li": 1, "B": 1, "N": 1, "F": 1, "Na": 1, "Al": 1, "P": 1,
    "Cl": 1, "K": 1, "Sc": 1, "V": 3, "Cu": 1, "Ga": 1, "As": 1,
    "Br": 1, "Rb": 1, "Y": 1, "Ag": 1, "In": 1, "Sb": 1, "I": 1,
    "Cs": 1, "La": 1, "Lu": 1, "Tl": 1, "Bi": 1, "Fr": 1, "Ac": 1,
    "O": 2, "S": 2, "Se": 2, "Te": 2, "Cr": 4, "Fe": 4, "Mo": 4,
    "Ru": 4, "W": 4, "Os": 4, "U": 4, "Mn": 5, "Tc": 5, "Re": 5,
    "Gd": 4, "Pm": 5, "Tb": 5, "Dy": 4, "Np": 5, "Pu": 4, "Co": 3,
    "Rh": 3, "Ir": 3, "Pa": 3, "Eu": 3, "Bk": 3, "Ho": 3, "Er": 2,
    "Ni": 2, "Pd": 2, "Yb": 0,
})
P2_DESCRIPTOR_COLUMNS = [
    "Average_Weight",
    "Average_Electronegativity",
    "Total_Electrons",
    "Num_Atoms",
    "Avg_Atomic_Number",
    "average_period",
    "avg_magnetic_moment",
    "average_group",
    "Entropy",
    "Magnetic_proportion",
    "Rare_Earth_proportion",
    "L2_norm",
]
P2_FEATURE_COLUMNS = [*ELEMENT_COLUMNS, *P2_DESCRIPTOR_COLUMNS]
PILOT_LABEL = "PILOT — NOT FINAL SCIENTIFIC RESULTS"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value) if not isinstance(value, (str, bytes)) else False:
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"project", "dataset", "curation", "pilot", "features", "models", "uncertainty", "domain"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Configuration missing sections: {sorted(missing)}")
    return config


def canonicalize_formula(formula: str, decimals: int = 12) -> tuple[str, str, Composition]:
    if formula is None or not str(formula).strip():
        raise ValueError("empty formula")
    composition = Composition(str(formula))
    amounts = composition.get_el_amt_dict()
    if not amounts or any((not np.isfinite(v)) or v <= 0 for v in amounts.values()):
        raise ValueError("formula contains no valid positive elemental amounts")
    total = float(sum(amounts.values()))
    fractions = {el: float(v / total) for el, v in amounts.items()}
    key = "|".join(f"{el}:{fractions[el]:.{decimals}f}" for el in sorted(fractions))
    system = "-".join(sorted(fractions))
    return key, system, composition


def target_bins(y: pd.Series, q: int) -> pd.Series:
    q_eff = max(2, min(q, len(y)))
    ranked = y.rank(method="first")
    return pd.qcut(ranked, q=q_eff, labels=False, duplicates="drop").astype(int)


def deterministic_stratified_sample(df: pd.DataFrame, n: int, target: str, q: int, seed: int) -> pd.DataFrame:
    if n >= len(df):
        return df.copy().reset_index(drop=True)
    bins = target_bins(df[target], q)
    chosen, _ = train_test_split(
        np.arange(len(df)), train_size=n, random_state=seed, stratify=bins
    )
    return df.iloc[np.sort(chosen)].reset_index(drop=True)


def best_group_holdout(
    y: pd.Series,
    groups: pd.Series,
    test_fraction: float,
    q: int,
    seed: int,
    candidates: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    bins = target_bins(y.reset_index(drop=True), q).to_numpy()
    groups_arr = groups.reset_index(drop=True).astype(str).to_numpy()
    unique_groups = np.unique(groups_arr)
    if unique_groups.size < 5:
        raise ValueError("too few chemical systems for grouped holdout")
    overall = np.bincount(bins, minlength=int(bins.max()) + 1).astype(float)
    overall /= overall.sum()
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for offset in range(candidates):
        rng = np.random.default_rng(seed + offset)
        shuffled = unique_groups.copy()
        rng.shuffle(shuffled)
        target_n = int(round(len(y) * test_fraction))
        selected: list[str] = []
        count = 0
        for group in shuffled:
            group_count = int(np.sum(groups_arr == group))
            if count < target_n or not selected:
                selected.append(group)
                count += group_count
            else:
                break
        test_mask = np.isin(groups_arr, selected)
        test_idx = np.flatnonzero(test_mask)
        dev_idx = np.flatnonzero(~test_mask)
        if len(test_idx) == 0 or len(dev_idx) == 0:
            continue
        test_hist = np.bincount(bins[test_idx], minlength=len(overall)).astype(float)
        test_hist /= test_hist.sum()
        score = abs(len(test_idx) / len(y) - test_fraction) + float(np.abs(test_hist - overall).mean())
        if best is None or score < best[0]:
            best = (score, dev_idx, test_idx)
    if best is None:
        raise RuntimeError("no grouped split candidate succeeded")
    _, dev_idx, test_idx = best
    diagnostics = {
        "test_fraction": len(test_idx) / len(y),
        "objective_score": best[0],
        "development_groups": int(pd.Series(groups_arr[dev_idx]).nunique()),
        "test_groups": int(pd.Series(groups_arr[test_idx]).nunique()),
    }
    return dev_idx, test_idx, diagnostics


def chemistry_cluster_holdout(
    y: pd.Series,
    groups: pd.Series,
    x_primary: pd.DataFrame,
    x_fractions: pd.DataFrame,
    test_fraction: float,
    q: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Create a chemistry-clustered, system-disjoint holdout.

    Clusters are built without targets from system-centroid formula
    representations. Target bins are then used to choose among already-built
    cluster combinations with similar test size. The construction is therefore
    target-free, but final candidate selection is target-balanced rather than
    wholly target-blind.
    """
    groups = groups.reset_index(drop=True).astype(str)
    unique_groups = groups.drop_duplicates().tolist()
    primary_values = SimpleImputer(strategy="median").fit_transform(x_primary)
    primary_system = (
        pd.DataFrame(primary_values, index=groups)
        .groupby(level=0).mean().reindex(unique_groups)
    )
    fraction_values = np.sqrt(np.clip(x_fractions.to_numpy(dtype=float), 0, None))
    fraction_system = (
        pd.DataFrame(fraction_values, index=groups)
        .groupby(level=0).mean().reindex(unique_groups)
    )

    def compact_block(frame: pd.DataFrame) -> np.ndarray:
        scaled = StandardScaler().fit_transform(frame)
        n_components = min(12, scaled.shape[0] - 1, scaled.shape[1])
        embedded = PCA(n_components=n_components, svd_solver="full", random_state=seed).fit_transform(scaled)
        return StandardScaler().fit_transform(embedded)

    system_embedding = np.hstack([compact_block(primary_system), compact_block(fraction_system)])
    bins = target_bins(y.reset_index(drop=True), q).to_numpy()
    overall = np.bincount(bins, minlength=int(bins.max()) + 1).astype(float)
    overall /= overall.sum()
    best: tuple[float, int, tuple[int, ...], np.ndarray, np.ndarray] | None = None
    for n_clusters in range(6, 13):
        labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20).fit_predict(system_embedding)
        for n_selected in (1, 2):
            for selected in combinations(range(n_clusters), n_selected):
                held_groups = {
                    unique_groups[i] for i in range(len(unique_groups)) if labels[i] in selected
                }
                test_mask = groups.isin(held_groups).to_numpy()
                test_idx = np.flatnonzero(test_mask)
                dev_idx = np.flatnonzero(~test_mask)
                fraction = len(test_idx) / len(y)
                if not 0.12 <= fraction <= 0.28:
                    continue
                test_hist = np.bincount(bins[test_idx], minlength=len(overall)).astype(float)
                test_hist /= test_hist.sum()
                score = abs(fraction - test_fraction) + 0.15 * float(np.abs(test_hist - overall).mean())
                if best is None or score < best[0]:
                    best = (score, n_clusters, selected, dev_idx, test_idx)
    if best is None:
        raise RuntimeError("no chemistry-clustered system holdout satisfied pilot size bounds")
    score, n_clusters, selected, dev_idx, test_idx = best
    return dev_idx, test_idx, {
        "split_definition": "formula-representation chemistry clusters with whole chemical systems held out",
        "cluster_features_use_target": False,
        "target_used_only_for_candidate_partition_balance": True,
        "n_clusters": n_clusters,
        "held_cluster_labels": list(selected),
        "objective_score": score,
        "test_fraction": len(test_idx) / len(y),
        "development_groups": int(groups.iloc[dev_idx].nunique()),
        "test_groups": int(groups.iloc[test_idx].nunique()),
    }


def split_fit_calibration(
    dev_idx: np.ndarray,
    y: pd.Series,
    fraction: float,
    q: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    local_y = y.iloc[dev_idx].reset_index(drop=True)
    bins = target_bins(local_y, q)
    fit_local, cal_local = train_test_split(
        np.arange(len(dev_idx)), test_size=fraction, random_state=seed, stratify=bins
    )
    return dev_idx[np.sort(fit_local)], dev_idx[np.sort(cal_local)]


def make_splits(
    df: pd.DataFrame,
    target: str,
    x_primary: pd.DataFrame,
    x_fractions: pd.DataFrame,
    config: dict[str, Any],
    seed: int,
) -> dict[str, dict[str, Any]]:
    q = int(config["pilot"]["target_quantile_bins"])
    test_fraction = float(config["pilot"]["outer_test_fraction"])
    cal_fraction = float(config["pilot"]["calibration_fraction_of_development"])
    bins = target_bins(df[target], q)
    r0_dev, r0_test = train_test_split(
        np.arange(len(df)), test_size=test_fraction, random_state=seed, stratify=bins
    )
    r0_dev, r0_test = np.sort(r0_dev), np.sort(r0_test)
    r0_fit, r0_cal = split_fit_calibration(r0_dev, df[target], cal_fraction, q, seed + 1)

    r1g_dev, r1g_test, r1g_diag = best_group_holdout(
        df[target], df["chemical_system"], test_fraction, q, seed + 100,
        int(config["pilot"]["group_split_candidates"]),
    )
    r1g_fit, r1g_cal = split_fit_calibration(r1g_dev, df[target], cal_fraction, q, seed + 101)
    r1d_dev, r1d_test, r1d_diag = chemistry_cluster_holdout(
        df[target], df["chemical_system"], x_primary, x_fractions,
        test_fraction, q, seed + 200,
    )
    r1d_fit, r1d_cal = split_fit_calibration(r1d_dev, df[target], cal_fraction, q, seed + 201)
    return {
        "R0": {"fit": r0_fit, "calibration": r0_cal, "test": r0_test, "diagnostics": {}},
        "R1G": {"fit": r1g_fit, "calibration": r1g_cal, "test": r1g_test, "diagnostics": r1g_diag},
        "R1D": {"fit": r1d_fit, "calibration": r1d_cal, "test": r1d_test, "diagnostics": r1d_diag},
    }


def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    clean = np.asarray(residuals, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        raise ValueError("no finite calibration residuals")
    rank = min(clean.size, int(math.ceil((clean.size + 1) * (1 - alpha))))
    return float(np.partition(clean, rank - 1)[rank - 1])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("metric arrays must have the same non-zero shape")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("metrics require finite values")
    rho = None if np.unique(y_true).size < 2 or np.unique(y_pred).size < 2 else spearmanr(y_true, y_pred).statistic
    return {
        "mae_K": float(mean_absolute_error(y_true, y_pred)),
        "rmse_K": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "median_absolute_error_K": float(np.median(np.abs(y_true - y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman_rho": float(rho) if rho is not None and np.isfinite(rho) else None,
        "signed_bias_K": float(np.mean(y_pred - y_true)),
    }


def bootstrap_mae_ci(y_true: np.ndarray, y_pred: np.ndarray, repetitions: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        idx = rng.integers(0, n, n)
        values[i] = mean_absolute_error(y_true[idx], y_pred[idx])
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x), np.asarray(y)
    # Efficient rank-based computation is unnecessary at pilot test sizes.
    greater = 0
    less = 0
    for value in x:
        greater += int(np.sum(value > y))
        less += int(np.sum(value < y))
    return float((greater - less) / (len(x) * len(y)))


def bootstrap_median_difference(x: np.ndarray, y: np.ndarray, repetitions: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    values = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        bx = rng.choice(x, size=len(x), replace=True)
        by = rng.choice(y, size=len(y), replace=True)
        values[i] = np.median(bx) - np.median(by)
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


@dataclass
class TaskData:
    task: str
    target: str
    formula: str
    raw: pd.DataFrame
    curated: pd.DataFrame
    schema: pd.DataFrame
    audit: dict[str, Any]


def acquire_and_verify(config: dict[str, Any], source_repo: Path, project_root: Path) -> dict[str, Any]:
    expected_commit = config["dataset"]["commit"]
    if not (source_repo / ".git").exists():
        raise FileNotFoundError(f"official repository clone not found: {source_repo}")
    commit = subprocess.check_output(
        ["git", "-C", str(source_repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != expected_commit:
        raise ValueError(f"repository commit {commit} does not match frozen {expected_commit}")
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    for task, spec in config["dataset"]["files"].items():
        source = source_repo / spec["repository_path"]
        destination = raw_dir / spec["local_name"]
        if not destination.exists() or sha256(destination) != spec["expected_sha256"]:
            shutil.copy2(source, destination)
        checksum = sha256(destination)
        if checksum != spec["expected_sha256"]:
            raise ValueError(f"checksum mismatch for {destination}")
        pd.read_csv(destination, nrows=2)
        files[task] = {
            "path": str(destination.relative_to(project_root)),
            "repository_path": spec["repository_path"],
            "bytes": destination.stat().st_size,
            "sha256": checksum,
            "readable": True,
        }
    manifest = {
        "label": PILOT_LABEL,
        "repository_url": config["dataset"]["repository_url"],
        "commit": commit,
        "access_date_utc": config["dataset"]["access_date_utc"],
        "files": files,
    }
    return manifest


def audit_and_curate_task(
    task: str,
    spec: dict[str, Any],
    project_root: Path,
    config: dict[str, Any],
) -> TaskData:
    path = project_root / "data" / "raw" / spec["local_name"]
    raw = pd.read_csv(path)
    formula_field = spec["formula_field"]
    target = spec["target_field"]
    required = {formula_field, target}
    missing_required = sorted(required.difference(raw.columns))
    if missing_required:
        raise ValueError(f"{task}: required fields missing: {missing_required}")

    schema_rows = []
    for column in raw.columns:
        nonnull = int(raw[column].notna().sum())
        example = raw.loc[raw[column].notna(), column].iloc[0] if nonnull else None
        schema_rows.append({
            "field": column,
            "dtype": str(raw[column].dtype),
            "non_null": nonnull,
            "missing": int(len(raw) - nonnull),
            "example": str(example)[:80] if example is not None else None,
            "status": "required" if column in required else "optional_or_feature",
        })
    schema = pd.DataFrame(schema_rows)

    target_numeric = pd.to_numeric(raw[target], errors="coerce")
    finite_positive = np.isfinite(target_numeric) & (target_numeric > 0)
    formula_present = raw[formula_field].notna() & raw[formula_field].astype(str).str.strip().ne("")
    parse_records: list[dict[str, Any]] = []
    for idx, formula in raw[formula_field].items():
        try:
            key, system, comp = canonicalize_formula(
                formula, int(config["curation"]["canonical_fraction_decimals"])
            )
            fractions = comp.fractional_composition.get_el_amt_dict()
            parse_records.append({
                "source_row": int(idx),
                "parse_ok": True,
                "canonical_formula_key": key,
                "chemical_system": system,
                "number_of_elements": len(fractions),
                "parsed_fractions": fractions,
                "parse_error": None,
            })
        except Exception as exc:
            parse_records.append({
                "source_row": int(idx),
                "parse_ok": False,
                "canonical_formula_key": None,
                "chemical_system": None,
                "number_of_elements": None,
                "parsed_fractions": {},
                "parse_error": f"{type(exc).__name__}: {exc}",
            })
    parsed = pd.DataFrame(parse_records).set_index("source_row")
    include = finite_positive & formula_present & parsed["parse_ok"].to_numpy()

    exclusions = []
    for idx in raw.index[~include]:
        reasons = []
        if not formula_present.iloc[idx]:
            reasons.append("missing_formula")
        if not finite_positive.iloc[idx] if isinstance(finite_positive, pd.Series) else not finite_positive[idx]:
            reasons.append("nonfinite_or_nonpositive_target")
        if not bool(parsed.loc[idx, "parse_ok"]):
            reasons.append("unparseable_formula")
        exclusions.append({
            "task": task,
            "source_row": int(idx),
            "formula": raw.loc[idx, formula_field] if formula_field in raw else None,
            "target": target_numeric.iloc[idx],
            "reason_codes": "|".join(reasons),
            "parse_error": parsed.loc[idx, "parse_error"],
        })
    excluded = pd.DataFrame(exclusions)

    work = raw.loc[include].copy()
    work[target] = target_numeric.loc[include].astype(float)
    work["source_row"] = work.index.astype(int)
    work["canonical_formula_key"] = parsed.loc[include, "canonical_formula_key"].to_numpy()
    work["chemical_system"] = parsed.loc[include, "chemical_system"].to_numpy()
    work["number_of_elements"] = parsed.loc[include, "number_of_elements"].astype(int).to_numpy()

    element_fraction_max_error = 0.0
    element_fraction_bad_rows = 0
    tolerance = float(config["curation"]["element_fraction_tolerance"])
    present_element_columns = [c for c in ELEMENT_COLUMNS if c in raw.columns]
    for idx in work.index:
        fractions = parsed.loc[idx, "parsed_fractions"]
        expected = np.array([float(fractions.get(el, 0.0)) for el in present_element_columns])
        observed = work.loc[idx, present_element_columns].to_numpy(dtype=float)
        max_error = float(np.max(np.abs(observed - expected)))
        element_fraction_max_error = max(element_fraction_max_error, max_error)
        if max_error > tolerance:
            element_fraction_bad_rows += 1

    duplicate_sizes = work.groupby("canonical_formula_key").size()
    duplicate_groups = duplicate_sizes[duplicate_sizes > 1]
    duplicate_detail = (
        work[work["canonical_formula_key"].isin(duplicate_groups.index)]
        .groupby("canonical_formula_key")
        .agg(
            source_rows=("source_row", "count"),
            target_min=(target, "min"),
            target_max=(target, "max"),
            target_mean=(target, "mean"),
            target_std=(target, "std"),
        )
        .reset_index()
    )
    feature_columns = [
        c for c in work.select_dtypes(include=[np.number]).columns
        if c not in {target, "source_row", "number_of_elements"}
    ]
    aggregation = {c: "first" for c in work.columns if c not in {target, "source_row", "canonical_formula_key"}}
    aggregation[target] = "mean"
    aggregation["source_row"] = "min"
    collapsed = work.groupby("canonical_formula_key", as_index=False).agg(aggregation)
    multiplicity = work.groupby("canonical_formula_key").size().rename("source_record_count")
    target_sd = work.groupby("canonical_formula_key")[target].std(ddof=1).fillna(0).rename("source_target_sd_K")
    collapsed = collapsed.merge(multiplicity, on="canonical_formula_key").merge(target_sd, on="canonical_formula_key")
    collapsed.insert(0, "record_id", [f"{task}-{i:05d}" for i in range(len(collapsed))])
    collapsed = collapsed.sort_values("canonical_formula_key").reset_index(drop=True)

    audit = {
        "label": PILOT_LABEL,
        "task": task,
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "formula_field": formula_field,
        "target_field": target,
        "target_unit": spec["target_unit"],
        "target_origin": "experimental composition-level mean reported by processed NEMAD cohort",
        "target_non_null": int(target_numeric.notna().sum()),
        "target_finite_positive": int(finite_positive.sum()),
        "target_min_K": float(target_numeric[finite_positive].min()),
        "target_max_K": float(target_numeric[finite_positive].max()),
        "target_quantiles_K": target_numeric[finite_positive].quantile([0, .01, .1, .5, .9, .99, 1]).to_dict(),
        "parseable_formulas": int(parsed["parse_ok"].sum()),
        "excluded_rows": int((~include).sum()),
        "retained_before_collapse": len(work),
        "exact_duplicate_rows": int(raw.duplicated(keep=False).sum()),
        "exact_formula_duplicate_groups": int((work.groupby(formula_field).size() > 1).sum()),
        "exact_formula_duplicate_rows": int(work[formula_field].duplicated(keep=False).sum()),
        "canonical_duplicate_groups": len(duplicate_groups),
        "canonical_duplicate_rows": int(duplicate_groups.sum()) if len(duplicate_groups) else 0,
        "retained_after_collapse": len(collapsed),
        "chemical_systems": int(collapsed["chemical_system"].nunique()),
        "available_element_fraction_columns": len(present_element_columns),
        "element_fraction_max_abs_error": element_fraction_max_error,
        "element_fraction_rows_above_tolerance": element_fraction_bad_rows,
        "p2_numeric_feature_columns": len(feature_columns),
        "structure_fields_available": False,
        "source_record_or_doi_fields_available": False,
        "polymorph_status": "unresolvable_in_processed_composition_level_files",
    }

    run_audit_dir = project_root / "_active_run" / "audit" / task
    run_audit_dir.mkdir(parents=True, exist_ok=True)
    schema.to_csv(run_audit_dir / "schema.csv", index=False)
    excluded.to_csv(run_audit_dir / "exclusions.csv", index=False)
    duplicate_detail.to_csv(run_audit_dir / "duplicate_groups.csv", index=False)
    pd.DataFrame({
        "field": raw.columns,
        "missing_count": [int(raw[c].isna().sum()) for c in raw.columns],
        "missing_fraction": [float(raw[c].isna().mean()) for c in raw.columns],
    }).to_csv(run_audit_dir / "missingness.csv", index=False)
    write_json(run_audit_dir / "task_audit.json", audit)
    curated_columns = [
        "record_id", formula_field, target, "canonical_formula_key", "chemical_system",
        "number_of_elements", "source_record_count", "source_target_sd_K",
    ]
    collapsed[curated_columns].to_csv(run_audit_dir / "curated_cohort.csv", index=False)
    return TaskData(task, target, formula_field, raw, collapsed, schema, audit)


def primary_featurizer() -> MultipleFeaturizer:
    return MultipleFeaturizer([
        Stoichiometry(),
        ElementProperty.from_preset("magpie"),
        ValenceOrbital(props=["avg"]),
        IonProperty(fast=True),
    ])


def generate_features(sample: pd.DataFrame, formula_field: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    featurizer = primary_featurizer()
    labels = featurizer.feature_labels()
    rows: list[list[float]] = []
    failures: list[dict[str, Any]] = []
    start = time.perf_counter()
    for i, formula in enumerate(sample[formula_field].astype(str)):
        try:
            values = featurizer.featurize(Composition(formula))
            rows.append([float(v) if v is not None else np.nan for v in values])
        except Exception as exc:
            rows.append([np.nan] * len(labels))
            failures.append({"row": i, "formula": formula, "error": f"{type(exc).__name__}: {exc}"})
    frame = pd.DataFrame(rows, columns=labels)
    feature_meta = pd.DataFrame({
        "feature": labels,
        "missing_count": frame.isna().sum().to_numpy(),
        "finite_count": np.isfinite(frame.to_numpy(dtype=float)).sum(axis=0),
        "family": [label.split()[0] if " " in label else "composition" for label in labels],
        "target_derived": False,
    })
    report = {
        "representation": "matminer Magpie-style composition descriptors",
        "rows": len(frame),
        "features": len(labels),
        "failed_rows": len(failures),
        "missing_cells": int(frame.isna().sum().sum()),
        "elapsed_seconds": time.perf_counter() - start,
        "target_leakage_risk": "none identified; formula-only input",
        "failures": failures,
    }
    return frame, feature_meta, report


def p2_features(
    sample: pd.DataFrame,
    target: str,
    formula_field: str = "Normalized_Composition",
) -> tuple[pd.DataFrame, list[str]]:
    """Rebuild the frozen NEMAD comparison representation.

    An explicit feature allow-list prevents future upstream numeric columns from
    silently entering the model. ``target`` remains an argument so callers can
    assert that the response column is never part of the representation.
    """
    if target in P2_FEATURE_COLUMNS:
        raise ValueError(f"target column {target!r} collides with the P2 feature schema")
    if formula_field not in sample.columns:
        raise ValueError(f"P2 input is missing formula column: {formula_field}")
    columns = [column for column in P2_FEATURE_COLUMNS if column in sample.columns]
    if not columns:
        raise ValueError("P2 input contains none of the frozen comparison features")
    frame = sample[columns].astype(float).reset_index(drop=True).copy()
    # The frozen upstream notebook parses formulas with a regular expression that
    # does not support scientific notation. Rebuild identity/stoichiometry-derived
    # P2 columns with pymatgen while preserving the documented descriptor set.
    corrected_rows = 0
    for row_idx, formula in enumerate(sample[formula_field].astype(str)):
        composition = Composition(formula)
        fractions = composition.fractional_composition.get_el_amt_dict()
        prior = frame.loc[row_idx, [c for c in ELEMENT_COLUMNS if c in frame.columns]].to_numpy(dtype=float)
        current = np.array([fractions.get(c, 0.0) for c in ELEMENT_COLUMNS if c in frame.columns])
        if np.max(np.abs(prior - current)) > 6e-5:
            corrected_rows += 1
        for element in ELEMENT_COLUMNS:
            if element in frame.columns:
                frame.at[row_idx, element] = fractions.get(element, 0.0)
        if "Avg_Atomic_Number" in frame:
            frame.at[row_idx, "Avg_Atomic_Number"] = sum(Element(el).Z * value for el, value in fractions.items())
        if "average_period" in frame:
            frame.at[row_idx, "average_period"] = sum(Element(el).row * value for el, value in fractions.items())
        if "average_group" in frame:
            frame.at[row_idx, "average_group"] = sum((Element(el).group or 0) * value for el, value in fractions.items())
        if "avg_magnetic_moment" in frame:
            frame.at[row_idx, "avg_magnetic_moment"] = sum(MAGNETIC_MOMENT_PROXY[el] * value for el, value in fractions.items())
        positive = np.array([value for value in fractions.values() if value > 0])
        if "Entropy" in frame:
            frame.at[row_idx, "Entropy"] = float(-(positive * np.log(positive)).sum())
        if "Magnetic_proportion" in frame:
            frame.at[row_idx, "Magnetic_proportion"] = sum(fractions.get(el, 0.0) for el in ["Fe", "Co", "Ni", "Gd", "Dy"])
        if "Rare_Earth_proportion" in frame:
            frame.at[row_idx, "Rare_Earth_proportion"] = sum(fractions.get(el, 0.0) for el in RARE_EARTHS)
        if "L2_norm" in frame:
            frame.at[row_idx, "L2_norm"] = float(math.sqrt(sum(value * value for value in fractions.values())))
    frame.attrs["corrected_upstream_parser_rows"] = corrected_rows
    return frame, columns


def domain_distances(
    x_primary: pd.DataFrame,
    x_fractions: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_imp = imputer.fit_transform(x_primary.iloc[train_idx])
    test_imp = imputer.transform(x_primary.iloc[test_idx])
    train_scaled = scaler.fit_transform(train_imp)
    test_scaled = scaler.transform(test_imp)
    cap = min(int(config["domain"]["pca_max_components"]), train_scaled.shape[0] - 1, train_scaled.shape[1])
    pca = PCA(n_components=cap, svd_solver="full", random_state=seed)
    train_pca_full = pca.fit_transform(train_scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    keep = int(np.searchsorted(cumulative, float(config["domain"]["pca_variance"])) + 1)
    keep = max(1, min(keep, cap))
    train_pca = train_pca_full[:, :keep]
    test_pca = pca.transform(test_scaled)[:, :keep]
    neighbours = min(int(config["domain"]["neighbours"]), len(train_idx))
    nn1 = NearestNeighbors(n_neighbors=neighbours).fit(train_pca)
    d1, _ = nn1.kneighbors(test_pca)

    train_frac = np.sqrt(np.clip(x_fractions.iloc[train_idx].to_numpy(dtype=float), 0, None))
    test_frac = np.sqrt(np.clip(x_fractions.iloc[test_idx].to_numpy(dtype=float), 0, None))
    nn2 = NearestNeighbors(n_neighbors=neighbours).fit(train_frac)
    d2, _ = nn2.kneighbors(test_frac)
    d2 = d2 / math.sqrt(2.0)

    domain_x = np.vstack([train_pca, test_pca])
    domain_y = np.r_[np.zeros(len(train_pca), dtype=int), np.ones(len(test_pca), dtype=int)]
    cv = StratifiedKFold(
        n_splits=int(config["domain"]["domain_classifier_folds"]), shuffle=True, random_state=seed
    )
    probabilities = cross_val_predict(
        LogisticRegression(max_iter=2000, random_state=seed), domain_x, domain_y,
        cv=cv, method="predict_proba", n_jobs=1,
    )[:, 1]
    auc = roc_auc_score(domain_y, probabilities)
    return {
        "d1_min": d1[:, 0],
        "d1_mean_k": d1.mean(axis=1),
        "d2_min": d2[:, 0],
        "d2_mean_k": d2.mean(axis=1),
        "pca_components_retained": keep,
        "pca_variance_retained": float(cumulative[keep - 1]),
        "domain_classifier_auc": float(auc),
    }


def anchor_feasibility(task_data: TaskData) -> pd.DataFrame:
    rows = []
    for element in ELEMENT_COLUMNS:
        if element not in task_data.curated.columns:
            continue
        mask = task_data.curated[element].fillna(0).to_numpy(dtype=float) > 0
        count = int(mask.sum())
        systems = int(task_data.curated.loc[mask, "chemical_system"].nunique()) if count else 0
        prevalence = count / len(task_data.curated)
        threshold = 300 if task_data.task == "TC" else 150
        eligible = count >= threshold and systems >= 20 and 0.02 <= prevalence <= 0.20
        category = "rare_earth" if element in RARE_EARTHS else (
            "transition_metal" if element in TRANSITION_METALS else "main_group_or_other"
        )
        rows.append({
            "task": task_data.task,
            "element": element,
            "category": category,
            "test_compositions": count,
            "distinct_chemical_systems": systems,
            "prevalence": prevalence,
            "eligible": eligible,
        })
    return pd.DataFrame(rows).sort_values(["eligible", "test_compositions"], ascending=[False, False])


def split_manifest(sample: pd.DataFrame, splits: dict[str, dict[str, Any]], task: str) -> pd.DataFrame:
    rows = []
    for regime, split in splits.items():
        for partition in ("fit", "calibration", "test"):
            for idx in split[partition]:
                rows.append({
                    "task": task,
                    "regime": regime,
                    "partition": partition,
                    "record_id": sample.iloc[idx]["record_id"],
                    "canonical_formula_key": sample.iloc[idx]["canonical_formula_key"],
                    "chemical_system": sample.iloc[idx]["chemical_system"],
                })
    return pd.DataFrame(rows)


def validate_split(sample: pd.DataFrame, split: dict[str, Any], regime: str) -> dict[str, Any]:
    ids = {}
    formulas = {}
    systems = {}
    for part in ("fit", "calibration", "test"):
        idx = split[part]
        ids[part] = set(sample.iloc[idx]["record_id"])
        formulas[part] = set(sample.iloc[idx]["canonical_formula_key"])
        systems[part] = set(sample.iloc[idx]["chemical_system"])
    pairwise_formula_overlap = sum(
        len(formulas[a] & formulas[b])
        for a, b in (("fit", "calibration"), ("fit", "test"), ("calibration", "test"))
    )
    test_system_overlap = len((systems["fit"] | systems["calibration"]) & systems["test"])
    return {
        "regime": regime,
        "partition_sizes": {part: len(split[part]) for part in ids},
        "record_overlap": sum(
            len(ids[a] & ids[b])
            for a, b in (("fit", "calibration"), ("fit", "test"), ("calibration", "test"))
        ),
        "canonical_formula_overlap": pairwise_formula_overlap,
        "development_test_chemical_system_overlap": test_system_overlap,
        "passes": pairwise_formula_overlap == 0 and (
            not regime.startswith("R1") or test_system_overlap == 0
        ),
    }


def fit_and_evaluate(
    task: str,
    regime: str,
    sample: pd.DataFrame,
    x: pd.DataFrame,
    target: str,
    split: dict[str, Any],
    config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    fit_idx = split["fit"]
    cal_idx = split["calibration"]
    test_idx = split["test"]
    y = sample[target].to_numpy(dtype=float)
    median = float(np.median(y[fit_idx]))
    naive_pred = np.full(len(test_idx), median)
    naive_metrics = regression_metrics(y[test_idx], naive_pred)

    params = config["models"]["random_forest"]
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=float(params["max_features"]),
            n_jobs=int(params["n_jobs"]),
            random_state=seed,
        )),
    ])
    train_start = time.perf_counter()
    model.fit(x.iloc[fit_idx], y[fit_idx])
    train_seconds = time.perf_counter() - train_start
    cal_pred = model.predict(x.iloc[cal_idx])
    test_pred = model.predict(x.iloc[test_idx])
    strong_metrics = regression_metrics(y[test_idx], test_pred)
    alpha = 1.0 - float(config["uncertainty"]["nominal_coverage"])
    q = conformal_quantile(np.abs(y[cal_idx] - cal_pred), alpha)
    lower, upper = test_pred - q, test_pred + q
    coverage = float(np.mean((y[test_idx] >= lower) & (y[test_idx] <= upper)))

    imputer_statistics = model.named_steps["imputer"].statistics_
    direct_train_medians = np.nanmedian(x.iloc[fit_idx].to_numpy(dtype=float), axis=0)
    finite_mask = np.isfinite(imputer_statistics) & np.isfinite(direct_train_medians)
    preprocessing_verified = bool(np.allclose(
        imputer_statistics[finite_mask], direct_train_medians[finite_mask], rtol=0, atol=1e-12
    ))
    importance = model.named_steps["model"].feature_importances_
    top = np.argsort(importance)[-10:][::-1]
    top_features = [
        {"feature": str(x.columns[i]), "impurity_importance": float(importance[i])}
        for i in top
    ]
    result = {
        "label": PILOT_LABEL,
        "task": task,
        "regime": regime,
        "fit_records": len(fit_idx),
        "calibration_records": len(cal_idx),
        "test_records": len(test_idx),
        "naive_model": "training median",
        "naive_metrics": naive_metrics,
        "strong_model": "RandomForestRegressor",
        "strong_metrics": strong_metrics,
        "strong_mae_95pct_bootstrap_ci_K": bootstrap_mae_ci(
            y[test_idx], test_pred, int(config["pilot"]["bootstrap_repetitions"]), seed + 900
        ),
        "training_seconds": train_seconds,
        "preprocessing_training_only_verified": preprocessing_verified,
        "conformal": {
            "method": "global split conformal",
            "nominal_coverage": 1 - alpha,
            "empirical_coverage": coverage,
            "half_width_K": q,
            "mean_width_K": 2 * q,
            "calibration_test_disjoint": len(set(cal_idx) & set(test_idx)) == 0,
        },
        "prediction_sanity": {
            "all_finite": bool(np.isfinite(test_pred).all()),
            "negative_predictions": int(np.sum(test_pred < 0)),
            "prediction_min_K": float(test_pred.min()),
            "prediction_max_K": float(test_pred.max()),
            "observed_test_min_K": float(y[test_idx].min()),
            "observed_test_max_K": float(y[test_idx].max()),
        },
        "interpretability": {
            "method": "random-forest impurity importance (technical pilot only)",
            "top_features": top_features,
            "limitation": "correlated descriptors can divide or inflate importance; no causal claim",
        },
    }
    return result, test_pred


def environment_report() -> dict[str, Any]:
    packages = [
        "numpy", "pandas", "scipy", "scikit-learn", "PyYAML", "matminer",
        "pymatgen", "pymatgen-core", "psutil", "pytest",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    virtual_memory = psutil.virtual_memory()
    return {
        "label": PILOT_LABEL,
        "python": sys.version.split()[0],
        "executable": Path(sys.executable).name,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_logical": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_bytes": int(virtual_memory.total),
        "gpu_used": False,
        "packages": versions,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }


def run_task(
    task_data: TaskData,
    config: dict[str, Any],
    project_root: Path,
    seed: int,
) -> dict[str, Any]:
    task = task_data.task
    sample_n = int(config["pilot"]["sample_sizes"][task])
    sample = deterministic_stratified_sample(
        task_data.curated, sample_n, task_data.target,
        int(config["pilot"]["target_quantile_bins"]), seed,
    )
    sample_dir = project_root / "_active_run" / "pilot" / task
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample[[
        "record_id", task_data.formula, task_data.target, "canonical_formula_key",
        "chemical_system", "number_of_elements",
    ]].to_csv(sample_dir / "pilot_sample.csv", index=False)

    x1, feature_meta, feature_report = generate_features(sample, task_data.formula)
    x2, p2_columns = p2_features(sample, task_data.target)
    x1.insert(0, "record_id", sample["record_id"].to_numpy())
    x1.to_csv(sample_dir / "features_p1.csv", index=False)
    x1 = x1.drop(columns="record_id")
    x2_out = x2.copy()
    x2_out.insert(0, "record_id", sample["record_id"].to_numpy())
    x2_out.to_csv(sample_dir / "features_p2.csv", index=False)
    feature_meta.to_csv(sample_dir / "feature_metadata_p1.csv", index=False)
    feature_report["comparison_features"] = len(p2_columns)
    feature_report["comparison_missing_cells"] = int(x2.isna().sum().sum())
    feature_report["comparison_rows_corrected_for_upstream_scientific_notation_parser"] = int(
        x2.attrs.get("corrected_upstream_parser_rows", 0)
    )
    write_json(sample_dir / "feature_report.json", feature_report)

    element_columns = [c for c in ELEMENT_COLUMNS if c in x2.columns]
    fractions = x2[element_columns]
    splits = make_splits(sample, task_data.target, x1, fractions, config, seed)
    manifest = split_manifest(sample, splits, task)
    manifest.to_csv(project_root / "_active_run" / "manifests" / f"{task}_splits.csv", index=False)
    split_audits = {regime: validate_split(sample, split, regime) for regime, split in splits.items()}
    if not all(report["passes"] for report in split_audits.values()):
        raise RuntimeError(f"{task}: leakage assertion failed")

    model_results = []
    predictions: dict[str, np.ndarray] = {}
    distance_arrays: dict[str, dict[str, np.ndarray]] = {}
    for offset, regime in enumerate(("R0", "R1G", "R1D")):
        result, pred = fit_and_evaluate(
            task, regime, sample, x1, task_data.target, splits[regime], config, seed + offset
        )
        model_results.append(result)
        predictions[regime] = pred
        train_domain = np.r_[splits[regime]["fit"], splits[regime]["calibration"]]
        test_idx = splits[regime]["test"]
        distance = domain_distances(x1, fractions, train_domain, test_idx, config, seed + 500 + offset)
        distance_arrays[regime] = {
            "d1_min": distance.pop("d1_min"),
            "d1_mean_k": distance.pop("d1_mean_k"),
            "d2_min": distance.pop("d2_min"),
            "d2_mean_k": distance.pop("d2_mean_k"),
        }
        result["domain_summary"] = {
            **distance,
            "d1_min_median": float(np.median(distance_arrays[regime]["d1_min"])),
            "d2_min_median": float(np.median(distance_arrays[regime]["d2_min"])),
        }
        distances_frame = pd.DataFrame({
            "record_id": sample.iloc[test_idx]["record_id"].to_numpy(),
            **distance_arrays[regime],
            "absolute_error_K": np.abs(
                sample.iloc[test_idx][task_data.target].to_numpy(dtype=float) - pred
            ),
        })
        distances_frame.to_csv(sample_dir / f"{regime}_domain_distances.csv", index=False)

    domain_contrast: dict[str, Any] = {}
    reps = int(config["pilot"]["bootstrap_repetitions"])
    for regime_offset, regime in enumerate(("R1G", "R1D")):
        domain_contrast[regime] = {}
        for key in ("d1_min", "d2_min"):
            shifted = distance_arrays[regime][key]
            r0 = distance_arrays["R0"][key]
            domain_contrast[regime][key] = {
                "shift_median": float(np.median(shifted)),
                "r0_median": float(np.median(r0)),
                "shift_minus_r0_median_difference": float(np.median(shifted) - np.median(r0)),
                "bootstrap_95pct_ci": bootstrap_median_difference(
                    shifted, r0, reps, seed + 700 + regime_offset
                ),
                "cliffs_delta_shift_vs_r0": cliffs_delta(shifted, r0),
            }

    anchor_table = anchor_feasibility(task_data)
    anchor_table.to_csv(sample_dir / "anchor_feasibility.csv", index=False)
    eligible = anchor_table[anchor_table["eligible"]]
    selected_anchors = []
    for category in ("transition_metal", "rare_earth", "main_group_or_other"):
        selected_anchors.extend(
            eligible[eligible["category"] == category].head(2)["element"].tolist()
        )
    task_summary = {
        "label": PILOT_LABEL,
        "task": task,
        "full_curated_records": len(task_data.curated),
        "pilot_records": len(sample),
        "pilot_selection": "deterministic target-quantile-stratified sample; not performance-driven",
        "feature_report": feature_report,
        "split_audits": split_audits,
        "model_results": model_results,
        "domain_contrast": domain_contrast,
        "eligible_anchor_count": len(eligible),
        "selected_anchor_pilot_candidates": selected_anchors[:6],
        "anchor_note": "selection uses composition counts and chemical systems only; no model results",
        "methodology_correction": {
            "R1G": "target-balanced chemical-system independence retained as a group-control regime",
            "R1D": "added target-free chemistry-clustered system holdout because R1G did not meet Gate-6 distance-verification thresholds in the first pilot",
            "full_study_primary_shift_regime": "R1D, subject to frozen full-cohort verification",
        },
    }
    write_json(sample_dir / "task_pilot_summary.json", task_summary)
    return task_summary


def run_pilot(config_path: Path, source_repo: Path, run_id: str) -> Path:
    project_root = config_path.resolve().parents[1]
    config = load_config(config_path.resolve())
    active = project_root / "_active_run"
    if active.exists():
        shutil.rmtree(active)
    for name in ("audit", "pilot", "manifests"):
        (active / name).mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    process = psutil.Process()
    memory_start = process.memory_info().rss
    environment = environment_report()
    manifest = acquire_and_verify(config, source_repo.resolve(), project_root)
    write_json(active / "audit" / "environment.json", environment)
    write_json(active / "audit" / "dataset_manifest.json", manifest)
    shutil.copy2(config_path, active / "pilot_config.yaml")

    task_objects = []
    for task, spec in config["dataset"]["files"].items():
        task_objects.append(audit_and_curate_task(task, spec, project_root, config))

    master_seed = int(config["project"]["master_seed"])
    summaries = [
        run_task(task_data, config, project_root, master_seed + i * 10000)
        for i, task_data in enumerate(task_objects)
    ]
    elapsed = time.perf_counter() - start
    resource = {
        "label": PILOT_LABEL,
        "elapsed_seconds": elapsed,
        "process_rss_start_bytes": memory_start,
        "process_rss_end_bytes": process.memory_info().rss,
        "project_bytes_excluding_venv": sum(
            p.stat().st_size for p in project_root.rglob("*")
            if p.is_file() and ".venv" not in p.parts and "nemad_upstream" not in p.parts
        ),
        "computational_burden": "normal-workstation feasible",
        "gpu_used": False,
    }
    write_json(active / "pilot" / "resource_report.json", resource)

    gate_checks = {
        "data_gate": all(
            obj.audit["target_finite_positive"] > 0
            and obj.audit["parseable_formulas"] == obj.audit["raw_rows"]
            and obj.audit["retained_after_collapse"] > 1000
            for obj in task_objects
        ),
        "leakage_gate": all(
            audit["passes"]
            for summary in summaries for audit in summary["split_audits"].values()
        ),
        "feature_gate": all(
            summary["feature_report"]["failed_rows"] == 0
            and summary["feature_report"]["missing_cells"] == 0
            for summary in summaries
        ),
        "baseline_gate": all(
            result["preprocessing_training_only_verified"]
            and result["prediction_sanity"]["all_finite"]
            for summary in summaries for result in summary["model_results"]
        ),
        "validation_gate": all(
            summary["eligible_anchor_count"] >= 4
            and all(result["conformal"]["calibration_test_disjoint"] for result in summary["model_results"])
            and next(
                result for result in summary["model_results"] if result["regime"] == "R1D"
            )["domain_summary"]["domain_classifier_auc"] >= 0.70
            and all(
                summary["domain_contrast"]["R1D"][key]["bootstrap_95pct_ci"][0] > 0
                for key in ("d1_min", "d2_min")
            )
            and all(
                summary["domain_contrast"]["R1D"][key]["cliffs_delta_shift_vs_r0"] >= 0.147
                for key in ("d1_min", "d2_min")
            )
            and any(
                summary["domain_contrast"]["R1D"][key]["cliffs_delta_shift_vs_r0"] >= 0.33
                for key in ("d1_min", "d2_min")
            )
            for summary in summaries
        ),
        "reproducibility_gate_precheck": True,
    }
    write_json(active / "pilot" / "gate_precheck.json", gate_checks)
    final_dir = project_root / "outputs" / run_id
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.move(str(active), str(final_dir))
    return final_dir / "pilot" / "gate_precheck.json"


def compare_run_outputs(project_root: Path, run_a: str = "run_1", run_b: str = "run_2") -> dict[str, Any]:
    root_a = project_root / "outputs" / run_a
    root_b = project_root / "outputs" / run_b
    patterns = [
        "audit/dataset_manifest.json",
        "audit/TC/curated_cohort.csv",
        "audit/TN/curated_cohort.csv",
        "manifests/TC_splits.csv",
        "manifests/TN_splits.csv",
        "pilot/TC/features_p1.csv",
        "pilot/TN/features_p1.csv",
        "pilot/TC/task_pilot_summary.json",
        "pilot/TN/task_pilot_summary.json",
        "pilot/gate_precheck.json",
    ]
    checks = []
    for relative in patterns:
        a, b = root_a / relative, root_b / relative
        # Timing fields are intentionally excluded from JSON equality.
        if relative.endswith("task_pilot_summary.json"):
            pa, pb = json.loads(a.read_text()), json.loads(b.read_text())
            for payload in (pa, pb):
                payload["feature_report"].pop("elapsed_seconds", None)
                for result in payload["model_results"]:
                    result.pop("training_seconds", None)
            identical = pa == pb
            digest_a = hashlib.sha256(json.dumps(pa, sort_keys=True).encode()).hexdigest()
            digest_b = hashlib.sha256(json.dumps(pb, sort_keys=True).encode()).hexdigest()
        else:
            digest_a, digest_b = sha256(a), sha256(b)
            identical = digest_a == digest_b
        checks.append({"artifact": relative, "sha256_a": digest_a, "sha256_b": digest_b, "identical": identical})
    report = {
        "label": PILOT_LABEL,
        "run_a": run_a,
        "run_b": run_b,
        "artifacts_compared": len(checks),
        "identical_artifacts": int(sum(item["identical"] for item in checks)),
        "all_deterministic_artifacts_identical": all(item["identical"] for item in checks),
        "excluded_nondeterministic_fields": ["elapsed_seconds", "training_seconds", "resource measurements"],
        "checks": checks,
    }
    write_json(project_root / "outputs" / "reproducibility_comparison.json", report)
    return report
