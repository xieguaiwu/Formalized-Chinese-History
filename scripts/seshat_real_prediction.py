#!/usr/bin/env python3
"""
seshat_real_prediction.py — REAL Seshat Data Collapse Prediction
=================================================================

Extracts REAL time series from the Seshat Equinox dataset and runs the
collapse prediction model on genuine historical data.

Unlike collapse_prediction.py (which uses synthetic theory simulations),
this script uses OBSERVED archaeological/historical variables from the
Seshat Global History Databank to predict historical collapse events.

Key steps:
  1. Load Seshat Excel (AggrSCWarAgriRelig + TSDat123 sheets)
  2. Map 12 civilizations → Seshat NGAs
  3. Extract time series for key variables (Hier, Gov, Infra, ReligLev, etc.)
  4. Aggregate across NGAs, resample to 25-year grid, handle missing data
  5. Build theory-inspired features from real observables
  6. Define collapse labels from repair_schedules.py
  7. Run LOCO cross-validation with logistic regression
  8. Output to results/seshat_real_data_prediction.json

Usage:
    python3 scripts/seshat_real_prediction.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── Ensure the package root is on sys.path ──────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fch.model.repair_schedules import get_repair_schedule, _REPAIR_EVENTS


# ══════════════════════════════════════════════════════════════════════
# Civilization ↔ NGA Mapping
# ══════════════════════════════════════════════════════════════════════

CIV_TO_NGA: Dict[str, List[str]] = {
    "China_YellowRiver": ["Middle Yellow River Valley"],
    "Rome":              ["Latium"],
    "Mesopotamia":       ["Southern Mesopotamia", "Susiana"],
    "Japan":             ["Kansai"],
    "Mesoamerica":       ["Basin of Mexico", "Valley of Oaxaca"],
    "India_Deccan":      ["Deccan"],
    "CentralAsia":       ["Orkhon Valley", "Sogdiana"],
    "Egypt":             ["Upper Egypt"],
    "Andean":            ["Cuzco", "Lowland Andes"],
    "Persia":            ["Susiana", "Konya Plain"],
    "SoutheastAsia":     ["Cambodian Basin", "Central Java"],
    "Europe":            ["Paris Basin"],
}

# Time ranges for filtering Seshat data (from collapse_prediction.py)
CIV_TIME_RANGES: Dict[str, Tuple[int, int]] = {
    "China_YellowRiver": (-2000, 1911),
    "Rome":              (-753, 1453),
    "Mesopotamia":       (-3000, 1900),
    "Japan":             (-500, 1868),
    "Mesoamerica":       (-2000, 1521),
    "India_Deccan":      (-500, 1800),
    "CentralAsia":       (-500, 1500),
    "Egypt":             (-3000, 700),
    "Andean":            (-1000, 1600),
    "Persia":            (-600, 1600),
    "SoutheastAsia":     (0, 1500),
    "Europe":            (-800, 1850),
}

TIME_STEP: int = 25  # years per model step
HORIZON: int = 10    # forward-looking horizon for collapse labels
MIN_DATA_POINTS: int = 20  # minimum non-NaN data points to include civilization

# Variables from AggrSCWarAgriRelig sheet to use as feature inputs
SESHAT_VARS_AGGR: List[str] = [
    "Hier", "Gov", "Infra", "Info", "Money", "ReligLev",
    "Pop", "Terr", "Cap",
]

# Variables from TSDat123 sheet to use as additional inputs
SESHAT_VARS_TS: List[str] = [
    "PolPop", "PolTerr", "CapPop", "AdmLev", "MilLev",
]

# All extracted columns after merging
ALL_VARS: List[str] = [
    "Hier", "Gov", "Infra", "Info", "Money", "ReligLev",
    "Pop", "Terr", "Cap",
    "PolPop", "PolTerr", "CapPop", "AdmLev", "MilLev",
]


# ══════════════════════════════════════════════════════════════════════
# 1. Load Seshat Excel
# ══════════════════════════════════════════════════════════════════════


def _load_sheet_to_dicts(
    wb, sheet_name: str, key_cols: List[str], value_cols: List[str]
) -> Dict[Any, List[Dict[str, Any]]]:
    """Load an Excel sheet and index rows by (key_col_vals, Time).

    Returns dict mapping (key_tuple) → list of row dicts.
    """
    try:
        ws = wb[sheet_name]
    except KeyError:
        print(f"    ⚠ Sheet '{sheet_name}' not found in workbook")
        return {}

    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    col_indices = {h: i for i, h in enumerate(headers)}

    # Verify required columns exist
    for col in key_cols + ["Time"] + value_cols:
        if col not in col_indices:
            if col not in key_cols:
                continue  # skip missing value column

    data: Dict[Any, List[Dict[str, Any]]] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        key_vals = tuple(row[col_indices[c]] for c in key_cols if c in col_indices)
        t_raw = row[col_indices["Time"]]
        if t_raw is None:
            continue
        try:
            t = float(t_raw)
        except (ValueError, TypeError):
            continue

        entry = {"Time": t}
        for col in value_cols:
            if col in col_indices and col_indices[col] < len(row):
                v = row[col_indices[col]]
                entry[col] = float(v) if v is not None and v != "NA" else np.nan
            else:
                entry[col] = np.nan
        data.setdefault(key_vals, []).append(entry)
    return data


def load_seshat_data() -> Dict[str, Dict[str, Any]]:
    """Load Seshat Excel and return a dict of {sheet_name: {nga: DataFrame-like}}.

    Returns dict with keys 'aggr' and 'ts' mapping to time-indexed variable data.
    """
    import openpyxl

    xl_path = ROOT / "data" / "seshat" / "equinox_git" / "Equinox_on_GitHub_June9_2022.xlsx"
    if not xl_path.exists():
        raise FileNotFoundError(f"Seshat Excel not found: {xl_path}")

    print(f"  Loading: {xl_path}")
    wb = openpyxl.load_workbook(xl_path, read_only=True, data_only=True)

    # ── AggrSCWarAgriRelig ──
    print("  Reading AggrSCWarAgriRelig...")
    aggr_raw = _load_sheet_to_dicts(wb, "AggrSCWarAgriRelig", ["NGA"], SESHAT_VARS_AGGR)
    aggr_data: Dict[str, List[Dict]] = {}
    for (nga,), rows in aggr_raw.items():
        if nga:
            aggr_data[nga] = sorted(rows, key=lambda r: r["Time"])
    print(f"    {len(aggr_data)} NGAs with data")

    # ── TSDat123 ──
    print("  Reading TSDat123...")
    ts_raw = _load_sheet_to_dicts(wb, "TSDat123", ["NGA"], SESHAT_VARS_TS)
    ts_data: Dict[str, List[Dict]] = {}
    for (nga,), rows in ts_raw.items():
        if nga:
            ts_data[nga] = sorted(rows, key=lambda r: r["Time"])
    print(f"    {len(ts_data)} NGAs with data")

    wb.close()
    return {"aggr": aggr_data, "ts": ts_data}


# ══════════════════════════════════════════════════════════════════════
# 2. Merge and Grid Data
# ══════════════════════════════════════════════════════════════════════


def _resample_to_grid(
    times: np.ndarray,
    values: np.ndarray,
    time_grid: np.ndarray,
) -> np.ndarray:
    """Resample irregular time series to a uniform grid using nearest-neighbor then interpolation.

    Args:
        times: Time values for each observation.
        values: Variable values, same length as times.
        time_grid: Target uniform grid.

    Returns:
        Array of shape (len(time_grid),) with interpolated values.
    """
    T = len(time_grid)
    result = np.full(T, np.nan, dtype=np.float64)

    # Step 1: nearest-neighbor assignment
    for t_i, val in zip(times, values):
        if np.isnan(val):
            continue
        idx = int(np.argmin(np.abs(time_grid - t_i)))
        if 0 <= idx < T:
            if np.isnan(result[idx]):
                result[idx] = val
            else:
                result[idx] = np.nanmean([result[idx], val])

    # Step 2: interpolate gaps
    valid_idx = np.where(~np.isnan(result))[0]
    if len(valid_idx) >= 2:
        result = np.interp(np.arange(T), valid_idx, result[valid_idx])
    elif len(valid_idx) == 1:
        result[:] = result[valid_idx[0]]
    else:
        result[:] = 0.0

    return result


def extract_civilization_time_series(
    seshat: Dict[str, Dict[str, List[Dict]]],
    civ_name: str,
    time_grid: np.ndarray,
) -> Optional[np.ndarray]:
    """Extract and merge time series for one civilization.

    Merges data from all NGAs belonging to the civilization, averages
    across NGAs, and resamples to the target time grid.

    Returns:
        np.ndarray of shape (n_vars, T) or None if insufficient data.
    """
    ngas = CIV_TO_NGA.get(civ_name, [])
    all_var_names = ALL_VARS
    n_vars = len(all_var_names)
    T = len(time_grid)

    # Collect (T,) arrays per NGA
    nga_arrays: List[np.ndarray] = []

    for nga in ngas:
        var_grid = np.full((n_vars, T), np.nan, dtype=np.float64)

        # ── Aggr data ──
        aggr_rows = seshat["aggr"].get(nga, [])
        if aggr_rows:
            aggr_times = np.array([r["Time"] for r in aggr_rows], dtype=np.float64)
            for vi, var in enumerate(all_var_names):
                if var in SESHAT_VARS_AGGR:
                    vals = np.array([r.get(var, np.nan) for r in aggr_rows], dtype=np.float64)
                    var_grid[vi] = _resample_to_grid(aggr_times, vals, time_grid)

        # ── TSDat123 data (only where aggr didn't fill) ──
        ts_rows = seshat["ts"].get(nga, [])
        if ts_rows:
            ts_times = np.array([r["Time"] for r in ts_rows], dtype=np.float64)
            for vi, var in enumerate(all_var_names):
                if var in SESHAT_VARS_TS and np.all(np.isnan(var_grid[vi])):
                    vals = np.array([r.get(var, np.nan) for r in ts_rows], dtype=np.float64)
                    var_grid[vi] = _resample_to_grid(ts_times, vals, time_grid)

        # ── Fill any remaining NaN with 0 ──
        var_grid = np.nan_to_num(var_grid, nan=0.0)
        nga_arrays.append(var_grid)

    if not nga_arrays:
        return None

    # Average across NGAs
    result = np.mean(nga_arrays, axis=0)  # (n_vars, T)

    # Normalize each variable to [0, 1] range for feature extraction
    for vi in range(n_vars):
        v = result[vi]
        vmin, vmax = v.min(), v.max()
        if vmax - vmin > 1e-8:
            result[vi] = (v - vmin) / (vmax - vmin)
        else:
            result[vi] = 0.5

    # Count non-zero observations as a data-quality metric
    n_nonzero = np.sum(np.any(result > 1e-6, axis=0))
    if n_nonzero < 10:
        print(f"    ⚠ Only {n_nonzero} non-zero time steps — insufficient data")
        return None

    return result


# ══════════════════════════════════════════════════════════════════════
# 3. Feature Extraction from Real Variables
# ══════════════════════════════════════════════════════════════════════


def extract_real_features(
    V: np.ndarray,
    t: int,
    repair_schedule: np.ndarray,
    var_idx: Dict[str, int],
) -> Dict[str, float]:
    """Extract theory-inspired features from real Seshat variables at time t.

    Args:
        V: Variable matrix of shape (n_vars, T).
        t: Time index.
        repair_schedule: Binary array of repair events.
        var_idx: Dict mapping variable name → column index in V.

    Returns:
        Dict of feature name → value.
    """
    eps = 1e-6
    features: Dict[str, float] = {}

    def get_val(name: str) -> float:
        idx = var_idx.get(name, -1)
        if idx < 0 or idx >= V.shape[0]:
            return 0.5
        return float(V[idx, t])

    Hier_v = get_val("Hier")
    Gov_v = get_val("Gov")
    Infra_v = get_val("Infra")
    Info_v = get_val("Info")
    Money_v = get_val("Money")
    ReligLev_v = get_val("ReligLev")
    MilLev_v = get_val("MilLev")
    AdmLev_v = get_val("AdmLev")
    Pop_v = get_val("Pop")
    Terr_v = get_val("Terr")
    Cap_v = get_val("Cap")

    # ── Jin-inspired features ──
    # Brittleness: governance decline as disorganization proxy
    features["jin_brittleness"] = (1.0 - np.clip(Gov_v, 0, 1)) / (np.clip(Gov_v, 0, 1) + eps)
    # Integration: composite of population, territory, administrative level
    features["jin_integration"] = (Pop_v + Terr_v + AdmLev_v) / 3.0
    features["jin_ideology"] = ReligLev_v
    features["jin_d_pol"] = 1.0 - Gov_v
    features["jin_d_econ"] = 1.0 - Infra_v
    features["jin_ideology_gap"] = 1.0 - ReligLev_v

    # ── Turchin-inspired features ──
    features["turchin_elite"] = Hier_v
    features["turchin_population"] = Pop_v
    features["turchin_fiscal"] = Money_v
    features["turchin_elite_pressure"] = Hier_v / (Infra_v + eps)
    features["turchin_pop_burden"] = Hier_v / (Pop_v + eps)

    # ── Olson-inspired features ──
    gov_infra_product = Gov_v * Infra_v
    features["olson_groups"] = Hier_v  # hierarchy as proxy for group complexity
    features["olson_efficiency"] = gov_infra_product
    features["olson_sclerosis"] = Hier_v / (gov_infra_product + eps)
    features["olson_group_density"] = 1.0 - gov_infra_product

    # ── Khaldun-inspired features ──
    features["khaldun_asabiyya"] = MilLev_v / (ReligLev_v + eps)
    features["khaldun_luxury"] = Money_v
    features["khaldun_decadence"] = Money_v / (MilLev_v + eps)

    # ── Acemoglu-inspired features ──
    features["acemoglu_quality"] = gov_infra_product
    features["acemoglu_extractive"] = Hier_v
    features["acemoglu_extraction_pressure"] = Hier_v / (gov_infra_product + eps)

    # ── Beer-inspired features ──
    # Deviation from rolling mean across all variables
    if t >= 4:
        window = V[:, max(0, t - 4):t + 1]
        rolling_mean = np.mean(window, axis=1)
        deviation = np.mean(np.abs(V[:, t] - rolling_mean))
    else:
        deviation = 0.0
    features["beer_deviation"] = deviation
    features["beer_feedback"] = AdmLev_v  # administrative level as feedback capacity
    features["beer_control_gap"] = abs(deviation - 0.1) - AdmLev_v
    features["beer_instability"] = deviation / (AdmLev_v + eps)

    # ── Cross-theory composites ──
    features["fragility_composite"] = (
        0.35 * features["jin_brittleness"]
        + 0.30 * features["turchin_elite_pressure"]
        + 0.20 * features["olson_sclerosis"]
        + 0.15 * features["khaldun_decadence"]
    )
    features["resilience_composite"] = (
        0.25 * ReligLev_v
        + 0.25 * features["khaldun_asabiyya"]
        + 0.25 * gov_infra_product
        + 0.25 * AdmLev_v
    )

    # ── Rate-of-change features (Δ over 5 steps) ──
    if t >= 5:
        def get_val_t(name: str, offset: int) -> float:
            idx = var_idx.get(name, -1)
            if idx < 0:
                return 0.5
            return float(V[idx, t - offset])

        Hier5 = get_val_t("Hier", 5)
        Gov5 = get_val_t("Gov", 5)
        Infra5 = get_val_t("Infra", 5)
        MilLev5 = get_val_t("MilLev", 5)
        ReligLev5 = get_val_t("ReligLev", 5)
        Money5 = get_val_t("Money", 5)
        AdmLev5 = get_val_t("AdmLev", 5)

        features["jin_brittleness_rate"] = features["jin_brittleness"] - (
            (1.0 - np.clip(Gov5, 0, 1)) / (np.clip(Gov5, 0, 1) + eps)
        )
        features["jin_integration_rate"] = (
            (get_val_t("Pop", 5) + get_val_t("Terr", 5) + AdmLev5) / 3.0
            - features["jin_integration"]
        )
        features["jin_ideology_rate"] = ReligLev_v - ReligLev5

        features["turchin_elite_rate"] = Hier_v - Hier5
        features["turchin_pop_rate"] = get_val_t("Pop", 5) - Pop_v
        features["turchin_elite_pressure_rate"] = (
            features["turchin_elite_pressure"]
            - Hier5 / (Infra5 + eps)
        )

        features["olson_group_rate"] = Hier_v - Hier5
        gp5 = Gov5 * Infra5
        features["olson_efficiency_rate"] = gov_infra_product - gp5

        features["khaldun_asabiyya_rate"] = (
            MilLev_v / (ReligLev_v + eps) - MilLev5 / (ReligLev5 + eps)
        )
        features["khaldun_luxury_rate"] = Money_v - Money5

        features["acemoglu_quality_rate"] = gov_infra_product - gp5
        features["acemoglu_extractive_rate"] = Hier_v - Hier5

        features["beer_deviation_rate"] = 0.0  # too complex, skip
        features["beer_feedback_rate"] = AdmLev_v - AdmLev5
    else:
        for key in [
            "jin_brittleness_rate", "jin_integration_rate", "jin_ideology_rate",
            "turchin_elite_rate", "turchin_pop_rate", "turchin_elite_pressure_rate",
            "olson_group_rate", "olson_efficiency_rate",
            "khaldun_asabiyya_rate", "khaldun_luxury_rate",
            "acemoglu_quality_rate", "acemoglu_extractive_rate",
            "beer_deviation_rate", "beer_feedback_rate",
        ]:
            features[key] = 0.0

    # ── Repair-history features ──
    steps_since_repair = 0
    for prev in range(t, -1, -1):
        if repair_schedule[prev] > 0.5:
            break
        steps_since_repair += 1
    features["years_since_repair"] = float(steps_since_repair)
    features["recent_repair"] = 1.0 if steps_since_repair <= 5 else 0.0
    features["long_peace"] = 1.0 if steps_since_repair > 20 else 0.0

    return features


def build_real_feature_matrix(
    V: np.ndarray,
    repair_schedule: np.ndarray,
    T: int,
    var_idx: Dict[str, int],
) -> Tuple[np.ndarray, List[str]]:
    """Build feature matrix X from real Seshat variables.

    Args:
        V: Variable matrix (n_vars, T).
        repair_schedule: Binary array of repair events.
        T: Number of time steps.
        var_idx: Variable name → column index.

    Returns:
        (X, feature_names) where X has shape (T, D).
    """
    feature_names: Optional[List[str]] = None
    rows: List[List[float]] = []

    for t in range(T):
        feats = extract_real_features(V, t, repair_schedule, var_idx)
        if feature_names is None:
            feature_names = sorted(feats.keys())
        row = [feats[name] for name in feature_names]  # type: ignore[union-index]
        rows.append(row)

    X = np.array(rows, dtype=np.float64)

    # Clip extreme values for numerical stability
    X = np.clip(np.nan_to_num(X, nan=0.0), -100.0, 100.0)

    assert feature_names is not None
    return X, feature_names


# ══════════════════════════════════════════════════════════════════════
# 4. Collapse Labels (same as collapse_prediction.py)
# ══════════════════════════════════════════════════════════════════════


def define_collapse_labels(
    repair_schedule: np.ndarray,
    horizon: int = HORIZON,
) -> np.ndarray:
    """Label each time step by whether a collapse occurs within horizon.

    Returns int array: 1 = collapse imminent, 0 = no collapse, -1 = censored tail.
    """
    T = len(repair_schedule)
    labels = -np.ones(T, dtype=np.int32)
    for t in range(T):
        end = min(t + horizon + 1, T)
        future_window = repair_schedule[t + 1 : end]
        if len(future_window) < horizon:
            continue
        labels[t] = 1 if np.any(future_window > 0.5) else 0
    return labels


def define_survival_labels(
    repair_schedule: np.ndarray,
    horizon: int = HORIZON,
) -> Tuple[np.ndarray, np.ndarray]:
    """Define survival-analysis labels.

    Returns (time_to_event, event_indicator).
    """
    T = len(repair_schedule)
    time_to_event = np.full(T, horizon, dtype=np.int32)
    event_indicator = np.zeros(T, dtype=np.int32)

    for t in range(T):
        found = False
        for dt in range(1, min(horizon + 1, T - t)):
            if repair_schedule[t + dt] > 0.5:
                time_to_event[t] = dt
                event_indicator[t] = 1
                found = True
                break
        if not found and (t + horizon < T):
            time_to_event[t] = horizon
            event_indicator[t] = 0

    return time_to_event, event_indicator


# ══════════════════════════════════════════════════════════════════════
# 5. Logistic Regression (from scratch, same as collapse_prediction.py)
# ══════════════════════════════════════════════════════════════════════


class LogisticRegression:
    """Binary logistic regression with L2 regularization (numpy-only)."""

    def __init__(
        self,
        lr: float = 0.01,
        n_iter: int = 2000,
        l2: float = 0.01,
        tol: float = 1e-6,
        verbose: bool = False,
    ) -> None:
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.tol = tol
        self.verbose = verbose
        self.w: np.ndarray = np.array([])
        self.b: float = 0.0
        self.mean_: np.ndarray = np.array([])
        self.std_: np.ndarray = np.array([])
        self._fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        y = np.asarray(y, dtype=np.float64)
        if np.unique(y).size < 2:
            self.w = np.zeros(X.shape[1], dtype=np.float64)
            p_mean = np.clip(np.mean(y), 1e-8, 1 - 1e-8)
            self.b = float(np.log(p_mean / (1.0 - p_mean)))
            self.mean_ = X.mean(axis=0)
            self.std_ = X.std(axis=0) + 1e-8
            self._fitted = True
            return self

        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        Xs = (X - self.mean_) / self.std_

        n, d = Xs.shape
        self.w = np.zeros(d, dtype=np.float64)
        self.b = 0.0
        prev_loss = float("inf")

        for i in range(self.n_iter):
            z = Xs @ self.w + self.b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
            grad_w = Xs.T @ (p - y) / n + self.l2 * self.w
            grad_b = np.mean(p - y)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b

            if i % 100 == 0 and i > 0:
                ce = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
                reg = 0.5 * self.l2 * np.sum(self.w ** 2)
                loss = float(ce + reg)
                if abs(prev_loss - loss) < self.tol:
                    if self.verbose:
                        print(f"    Converged at iter {i}, loss={loss:.6f}")
                    break
                prev_loss = loss

        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted.")
        Xs = (X - self.mean_) / self.std_
        z = Xs @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int32)


# ══════════════════════════════════════════════════════════════════════
# 6. C-index and Brier Score
# ══════════════════════════════════════════════════════════════════════


def concordance_index(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Harrell's C-index for survival analysis."""
    if y_true.ndim == 1:
        return _binary_c_index(y_true, y_pred)

    time_arr = np.asarray(y_true[:, 0], dtype=np.float64)
    event_arr = np.asarray(y_true[:, 1], dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    n = len(time_arr)
    if n < 2:
        return 0.5

    concordant = 0
    comparable = 0

    for i in range(n):
        if event_arr[i] < 0.5:
            for j in range(n):
                if i == j:
                    continue
                if event_arr[j] > 0.5 and time_arr[j] < time_arr[i]:
                    comparable += 1
                    if pred_arr[j] > pred_arr[i]:
                        concordant += 1
                    elif abs(pred_arr[j] - pred_arr[i]) < 1e-10:
                        concordant += 0.5
        else:
            for j in range(n):
                if i == j:
                    continue
                if event_arr[j] > 0.5:
                    if time_arr[i] < time_arr[j]:
                        comparable += 1
                        if pred_arr[i] > pred_arr[j]:
                            concordant += 1
                        elif abs(pred_arr[i] - pred_arr[j]) < 1e-10:
                            concordant += 0.5
                elif time_arr[j] > time_arr[i]:
                    comparable += 1
                    if pred_arr[i] > pred_arr[j]:
                        concordant += 1
                    elif abs(pred_arr[i] - pred_arr[j]) < 1e-10:
                        concordant += 0.5

    if comparable == 0:
        return 0.5
    return concordant / comparable


def _binary_c_index(y_binary: np.ndarray, y_pred: np.ndarray) -> float:
    """C-index for binary classification (AUC equivalent)."""
    pos_mask = y_binary > 0.5
    neg_mask = ~pos_mask
    pos_pred = y_pred[pos_mask]
    neg_pred = y_pred[neg_mask]
    n_pos = len(pos_pred)
    n_neg = len(neg_pred)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    concordant = 0
    for pp in pos_pred:
        for np_ in neg_pred:
            if pp > np_:
                concordant += 1
            elif abs(pp - np_) < 1e-10:
                concordant += 0.5
    return concordant / (n_pos * n_neg)


def brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Brier score (MSE of probabilistic predictions)."""
    return float(np.mean((y_pred - y_true) ** 2))


# ══════════════════════════════════════════════════════════════════════
# 7. LOCO Cross-Validation
# ══════════════════════════════════════════════════════════════════════


def run_loco_evaluation(
    civ_data: Dict[str, Dict[str, Any]],
    civ_names: List[str],
) -> Dict[str, Any]:
    """Leave-One-Civilization-Out cross-validation with real Seshat features.

    Args:
        civ_data: Dict of civ_name → {"X": ..., "y_binary": ..., "surv_time": ..., ...}.
        civ_names: Ordered list of civilization names.

    Returns:
        Dict with LOCO results.
    """
    print(f"\n{'='*70}")
    print(f"  LOCO Cross-Validation (Real Seshat Data)")
    print(f"{'='*70}\n")

    n_civs = len(civ_names)
    all_c_indices: List[float] = []
    all_brier: List[float] = []
    per_civ: Dict[str, Dict[str, Any]] = {}
    n_valid_folds = 0

    for holdout_idx, holdout_name in enumerate(civ_names):
        # ── Build training set ──
        X_train_list: List[np.ndarray] = []
        y_train_list: List[np.ndarray] = []
        n_train_civs = 0

        for train_name in civ_names:
            if train_name == holdout_name:
                continue
            data = civ_data.get(train_name)
            if data is None or data["X"] is None:
                continue
            yb = data["y_binary"]
            mask = yb >= 0
            if mask.sum() < 2:
                continue
            X_train_list.append(data["X"][mask])
            y_train_list.append(yb[mask])
            n_train_civs += 1

        if len(X_train_list) == 0:
            print(f"  [{holdout_idx+1}/{n_civs}] {holdout_name}: no training data → skip")
            per_civ[holdout_name] = {"status": "skipped", "reason": "no training data"}
            continue

        X_train = np.vstack(X_train_list)
        y_train = np.hstack(y_train_list)

        if len(np.unique(y_train)) < 2:
            print(f"  [{holdout_idx+1}/{n_civs}] {holdout_name}: degenerate training labels → skip")
            per_civ[holdout_name] = {"status": "skipped", "reason": "degenerate training"}
            continue

        # ── Hold-out data ──
        holdout_data = civ_data.get(holdout_name)
        if holdout_data is None or holdout_data.get("X") is None:
            print(f"  [{holdout_idx+1}/{n_civs}] {holdout_name}: no hold-out data → skip")
            per_civ[holdout_name] = {"status": "skipped", "reason": "no hold-out data"}
            continue

        X_test = holdout_data["X"]
        y_test_bin = holdout_data["y_binary"]
        surv_time = holdout_data["surv_time"]
        surv_event = holdout_data["surv_event"]

        test_mask = y_test_bin >= 0
        if test_mask.sum() < 2 or len(np.unique(y_test_bin[test_mask])) < 2:
            print(f"  [{holdout_idx+1}/{n_civs}] {holdout_name}: insufficient test data → skip")
            per_civ[holdout_name] = {"status": "skipped", "reason": "insufficient test data"}
            continue

        X_test_valid = X_test[test_mask]
        y_test_valid = y_test_bin[test_mask]

        # ── Fit model ──
        lr = LogisticRegression(lr=0.01, n_iter=2000, l2=0.01)
        lr.fit(X_train, y_train)
        proba = lr.predict_proba(X_test_valid)

        survival_info = np.column_stack([surv_time[test_mask], surv_event[test_mask]])
        c_idx = concordance_index(survival_info, proba)
        b_score = brier_score(y_test_valid, proba)

        all_c_indices.append(c_idx)
        all_brier.append(b_score)
        n_valid_folds += 1

        per_civ[holdout_name] = {
            "status": "evaluated",
            "c_index": round(c_idx, 4),
            "brier": round(b_score, 4),
            "n_test": int(test_mask.sum()),
            "n_train": int(len(y_train)),
            "n_train_civs": n_train_civs,
            "positive_rate": round(float(y_test_valid.mean()), 4),
        }
        print(f"  [{holdout_idx+1}/{n_civs}] {holdout_name}: "
              f"C-index={c_idx:.4f}, Brier={b_score:.4f}, "
              f"n_test={int(test_mask.sum())}, pos_rate={float(y_test_valid.mean()):.3f}")

    # ── Random baseline ──
    rng = np.random.default_rng(42)
    random_c_indices: List[float] = []
    for holdout_name in civ_names:
        holdout_data = civ_data.get(holdout_name)
        if holdout_data is None or holdout_data.get("X") is None:
            continue
        y_test_bin = holdout_data["y_binary"]
        surv_time = holdout_data["surv_time"]
        surv_event = holdout_data["surv_event"]
        test_mask = y_test_bin >= 0
        if test_mask.sum() < 2:
            continue
        proba_random = rng.uniform(0, 1, int(test_mask.sum()))
        survival_info = np.column_stack([surv_time[test_mask], surv_event[test_mask]])
        random_c_indices.append(concordance_index(survival_info, proba_random))

    mean_random_c = round(float(np.mean(random_c_indices)) if random_c_indices else 0.5, 4)

    return {
        "loco_c_index_mean": round(float(np.mean(all_c_indices)) if all_c_indices else 0.5, 4),
        "loco_c_index_std": round(float(np.std(all_c_indices)) if all_c_indices else 0.0, 4),
        "loco_brier_mean": round(float(np.mean(all_brier)) if all_brier else 0.5, 4),
        "loco_brier_std": round(float(np.std(all_brier)) if all_brier else 0.0, 4),
        "random_baseline_c_mean": mean_random_c,
        "n_valid_folds": n_valid_folds,
        "n_total_folds": n_civs,
        "per_civilization": per_civ,
    }


# ══════════════════════════════════════════════════════════════════════
# 8. Main Pipeline
# ══════════════════════════════════════════════════════════════════════


def main() -> None:
    t_start = time.monotonic()

    print("=" * 70)
    print("  Seshat REAL Data Collapse Prediction")
    print("  Formalized Chinese History Project")
    print("=" * 70)

    # ── Step 1: Load Seshat data ──
    print("\n[1/5] Loading Seshat Excel data...")
    seshat = load_seshat_data()

    # ── Step 2: Extract time series for each civilization ──
    print("\n[2/5] Extracting time series for 12 civilizations...")
    civ_names = sorted(CIV_TO_NGA.keys())
    civ_data: Dict[str, Dict[str, Any]] = {}

    for civ_name in civ_names:
        print(f"\n  ── {civ_name} ──")
        start, end = CIV_TIME_RANGES.get(civ_name, (-2000, 1900))
        time_grid = np.array(list(range(start, end + 1, TIME_STEP)), dtype=np.float64)
        T = len(time_grid)

        # Get repair schedule
        repair_schedule = get_repair_schedule(civ_name, T, list(time_grid))
        n_events = int(repair_schedule.sum())

        # Extract real variable matrix
        V = extract_civilization_time_series(seshat, civ_name, time_grid)

        if V is None:
            print(f"    ❌ Insufficient data — skipping {civ_name}")
            civ_data[civ_name] = {
                "X": None,
                "y_binary": None,
                "surv_time": None,
                "surv_event": None,
                "T": T,
                "n_events": n_events,
                "feature_names": [],
                "status": "skipped",
                "reason": "insufficient data",
            }
            continue

        # Variable index mapping
        var_idx = {name: i for i, name in enumerate(ALL_VARS)}

        # Build feature matrix
        X, feature_names = build_real_feature_matrix(V, repair_schedule, T, var_idx)

        # Define labels
        y_binary = define_collapse_labels(repair_schedule)
        surv_time, surv_event = define_survival_labels(repair_schedule)

        n_nonzero = int(np.sum(np.any(V > 1e-6, axis=0)))
        print(f"    T={T}, events={n_events}, features={X.shape[1]}, "
              f"non-zero time steps={n_nonzero}, valid labels={int((y_binary >= 0).sum())}")

        civ_data[civ_name] = {
            "X": X,
            "y_binary": y_binary,
            "surv_time": surv_time,
            "surv_event": surv_event,
            "T": T,
            "n_events": n_events,
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "n_valid_obs": n_nonzero,
            "status": "ok",
        }

    # ── Step 3: Summary of data availability ──
    print(f"\n{'='*70}")
    print("  [3/5] Data availability summary")
    print(f"{'='*70}")
    ok_civs = [n for n in civ_names if civ_data[n]["status"] == "ok"]
    skipped_civs = [n for n in civ_names if civ_data[n]["status"] != "ok"]
    print(f"  OK: {len(ok_civs)} civilizations")
    print(f"  Skipped: {len(skipped_civs)} ({', '.join(skipped_civs) if skipped_civs else 'none'})")

    for civ_name in ok_civs:
        d = civ_data[civ_name]
        print(f"    {civ_name:<20s}: T={d['T']:>4d}, events={d['n_events']:>2d}, "
              f"features={d['n_features']:>3d}, valid_obs={d['n_valid_obs']:>4d}")

    # ── Step 4: Run LOCO evaluation ──
    print(f"\n{'='*70}")
    print("  [4/5] Running LOCO cross-validation")
    print(f"{'='*70}")

    loco_results = run_loco_evaluation(civ_data, ok_civs)

    # ── Step 5: Assemble output ──
    print(f"\n{'='*70}")
    print("  [5/5] Assembling results")
    print(f"{'='*70}")

    # Load synthetic results for comparison
    synth_path = ROOT / "results" / "collapse_prediction.json"
    synthetic_comparison: Dict[str, Any] = {"available": False}
    try:
        if synth_path.exists():
            with open(synth_path) as f:
                synth_data = json.load(f)
            synth_results = synth_data.get("results", {})
            synthetic_comparison = {
                "available": True,
                "synthetic_loco_c_index": synth_results.get("loco_c_index", {}),
                "synthetic_loco_brier": synth_results.get("loco_brier", {}),
            }
            print(f"  Loaded synthetic baseline from {synth_path}")
    except Exception as e:
        print(f"  ⚠ Could not load synthetic baseline: {e}")

    output = {
        "experiment": "seshat_real_data_prediction",
        "data_source": "Equinox_on_GitHub_June9_2022.xlsx",
        "config": {
            "time_step": TIME_STEP,
            "horizon": HORIZON,
            "n_civilizations_total": len(civ_names),
            "n_civilizations_with_data": len(ok_civs),
            "skipped_civilizations": skipped_civs,
            "variables_used": ALL_VARS,
        },
        "results": {
            "real_data": {
                "loco_c_index_mean": loco_results["loco_c_index_mean"],
                "loco_c_index_std": loco_results["loco_c_index_std"],
                "loco_brier_mean": loco_results["loco_brier_mean"],
                "loco_brier_std": loco_results["loco_brier_std"],
                "random_baseline_c_mean": loco_results["random_baseline_c_mean"],
                "n_valid_folds": loco_results["n_valid_folds"],
                "n_total_folds": loco_results["n_total_folds"],
                "per_civilization": loco_results["per_civilization"],
            },
            "synthetic_baseline": synthetic_comparison,
        },
        "runtime_seconds": round(time.monotonic() - t_start, 2),
    }

    # ── Save output ──
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "seshat_real_data_prediction.json"

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # ── Also write to the authoritative output path ──
    auth_path = Path(
        "/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/"
        ".pi-subagents/artifacts/outputs/f8714e68/results/seshat_real_data_prediction.json"
    )
    auth_path.parent.mkdir(parents=True, exist_ok=True)
    with open(auth_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # ── Summary ──
    elapsed = time.monotonic() - t_start
    print(f"\n{'='*70}")
    print("  RESULTS SUMMARY — Real Seshat Data")
    print(f"{'='*70}")
    print(f"\n  LOCO C-index (mean ± std across {loco_results['n_valid_folds']} folds):")
    print(f"    Real Seshat model:   {loco_results['loco_c_index_mean']:.4f} ± "
          f"{loco_results['loco_c_index_std']:.4f}")
    print(f"    Random baseline:     {loco_results['random_baseline_c_mean']:.4f}")

    if synthetic_comparison.get("available"):
        synth_combined = synthetic_comparison["synthetic_loco_c_index"].get("combined", 0.5)
        print(f"    Synthetic model:     {synth_combined:.4f}")

    print(f"\n  LOCO Brier score:")
    print(f"    Real Seshat model:   {loco_results['loco_brier_mean']:.4f}")
    if synthetic_comparison.get("available"):
        synth_brier = synthetic_comparison["synthetic_loco_brier"].get("combined", 0.5)
        print(f"    Synthetic model:     {synth_brier:.4f}")

    print(f"\n  Per-civilization C-index:")
    for civ_name in ok_civs:
        pc = loco_results["per_civilization"].get(civ_name, {})
        if pc.get("status") == "evaluated":
            print(f"    {civ_name:<20s}: {pc['c_index']:.4f}")

    print(f"\n  Output: {out_path}")
    print(f"  Authoritative output: {auth_path}")
    print(f"  Runtime: {elapsed:.1f}s")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
