#!/usr/bin/env python3
"""
real_data_direct_prediction.py — Collapse Prediction DIRECTLY on Seshat Real Data
=================================================================================

Trains collapse prediction models DIRECTLY on Seshat archaeological/historical
variables (NOT synthetic theory simulations).

Unlike seshat_real_prediction.py (which extracted theory-inspired proxies from
real variables and transferred from synthetic models — C=0.438), this script:

1. Extracts RAW Seshat time series for 12 civilizations
2. Engineers features directly from real variables (levels, rates, ratios,
   composites, temporal, interactions)
3. Trains logistic regression (L1/L2) and gradient boosting DIRECTLY on
   real data via LOCO cross-validation
4. Reports which real Seshat variables are most predictive of collapse

Usage:
    python3 scripts/real_data_direct_prediction.py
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

from fch.model.repair_schedules import get_repair_schedule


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

TIME_STEP: int = 25
HORIZON: int = 10

# ── Seshat variable definitions ──
SESHAT_VARS_AGGR: List[str] = [
    "Hier", "Gov", "Infra", "Info", "Money", "ReligLev",
    "Pop", "Terr", "Cap",
]

SESHAT_VARS_TS: List[str] = [
    "PolPop", "PolTerr", "CapPop", "AdmLev", "MilLev",
]

ALL_VARS: List[str] = [
    "Hier", "Gov", "Infra", "Info", "Money", "ReligLev",
    "Pop", "Terr", "Cap",
    "PolPop", "PolTerr", "CapPop", "AdmLev", "MilLev",
]

# Variable name aliases for feature naming clarity
VAR_ALIASES: Dict[str, str] = {
    "Hier": "Hierarchy", "Gov": "Governance", "Infra": "Infrastructure",
    "Info": "Information", "Money": "Monetization", "ReligLev": "ReligiousLevel",
    "Pop": "Population", "Terr": "Territory", "Cap": "Capital",
    "PolPop": "PolityPopulation", "PolTerr": "PolityTerritory",
    "CapPop": "CapitalPopulation", "AdmLev": "AdminLevel", "MilLev": "MilitaryLevel",
}


# ══════════════════════════════════════════════════════════════════════
# 1. Seshat Data Loading (reused from seshat_real_prediction.py)
# ══════════════════════════════════════════════════════════════════════


def _load_sheet_to_dicts(
    wb, sheet_name: str, key_cols: List[str], value_cols: List[str]
) -> Dict[Any, List[Dict[str, Any]]]:
    """Load an Excel sheet and index rows by (key_col_vals, Time)."""
    try:
        ws = wb[sheet_name]
    except KeyError:
        print(f"    ⚠ Sheet '{sheet_name}' not found in workbook")
        return {}

    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    col_indices = {h: i for i, h in enumerate(headers)}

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


def load_seshat_data() -> Dict[str, Dict[str, List[Dict]]]:
    """Load Seshat Excel and return aggregated + TSDat123 data by NGA."""
    import openpyxl

    xl_path = ROOT / "data" / "seshat" / "equinox_git" / "Equinox_on_GitHub_June9_2022.xlsx"
    if not xl_path.exists():
        raise FileNotFoundError(f"Seshat Excel not found: {xl_path}")

    print(f"  Loading: {xl_path}")
    wb = openpyxl.load_workbook(xl_path, read_only=True, data_only=True)

    print("  Reading AggrSCWarAgriRelig...")
    aggr_raw = _load_sheet_to_dicts(wb, "AggrSCWarAgriRelig", ["NGA"], SESHAT_VARS_AGGR)
    aggr_data: Dict[str, List[Dict]] = {}
    for (nga,), rows in aggr_raw.items():
        if nga:
            aggr_data[nga] = sorted(rows, key=lambda r: r["Time"])
    print(f"    {len(aggr_data)} NGAs with data")

    print("  Reading TSDat123...")
    ts_raw = _load_sheet_to_dicts(wb, "TSDat123", ["NGA"], SESHAT_VARS_TS)
    ts_data: Dict[str, List[Dict]] = {}
    for (nga,), rows in ts_raw.items():
        if nga:
            ts_data[nga] = sorted(rows, key=lambda r: r["Time"])
    print(f"    {len(ts_data)} NGAs with data")

    wb.close()
    return {"aggr": aggr_data, "ts": ts_data}


def _resample_to_grid(
    times: np.ndarray, values: np.ndarray, time_grid: np.ndarray,
) -> np.ndarray:
    """Resample irregular time series to a uniform grid."""
    T = len(time_grid)
    result = np.full(T, np.nan, dtype=np.float64)

    for t_i, val in zip(times, values):
        if np.isnan(val):
            continue
        idx = int(np.argmin(np.abs(time_grid - t_i)))
        if 0 <= idx < T:
            result[idx] = val if np.isnan(result[idx]) else np.nanmean([result[idx], val])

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

    Returns np.ndarray of shape (n_vars, T) or None if insufficient data.
    All variables are normalized to [0, 1] range.
    """
    ngas = CIV_TO_NGA.get(civ_name, [])
    n_vars = len(ALL_VARS)
    T = len(time_grid)

    nga_arrays: List[np.ndarray] = []

    for nga in ngas:
        var_grid = np.full((n_vars, T), np.nan, dtype=np.float64)

        aggr_rows = seshat["aggr"].get(nga, [])
        if aggr_rows:
            aggr_times = np.array([r["Time"] for r in aggr_rows], dtype=np.float64)
            for vi, var in enumerate(ALL_VARS):
                if var in SESHAT_VARS_AGGR:
                    vals = np.array([r.get(var, np.nan) for r in aggr_rows], dtype=np.float64)
                    var_grid[vi] = _resample_to_grid(aggr_times, vals, time_grid)

        ts_rows = seshat["ts"].get(nga, [])
        if ts_rows:
            ts_times = np.array([r["Time"] for r in ts_rows], dtype=np.float64)
            for vi, var in enumerate(ALL_VARS):
                if var in SESHAT_VARS_TS and np.all(np.isnan(var_grid[vi])):
                    vals = np.array([r.get(var, np.nan) for r in ts_rows], dtype=np.float64)
                    var_grid[vi] = _resample_to_grid(ts_times, vals, time_grid)

        var_grid = np.nan_to_num(var_grid, nan=0.0)
        nga_arrays.append(var_grid)

    if not nga_arrays:
        return None

    result = np.mean(nga_arrays, axis=0)

    # Normalize each variable to [0, 1]
    for vi in range(n_vars):
        v = result[vi]
        vmin, vmax = v.min(), v.max()
        if vmax - vmin > 1e-8:
            result[vi] = (v - vmin) / (vmax - vmin)
        else:
            result[vi] = 0.5

    # Count non-zero time steps
    n_nonzero = int(np.sum(np.any(result > 1e-6, axis=0)))
    if n_nonzero < 10:
        print(f"    ⚠ Only {n_nonzero} non-zero time steps — insufficient data")
        return None

    return result


# ══════════════════════════════════════════════════════════════════════
# 2. Feature Engineering DIRECTLY from Real Seshat Variables
# ══════════════════════════════════════════════════════════════════════


def _safe_get(V: np.ndarray, vi: int, t: int, default: float = 0.5) -> float:
    """Safely get a variable value at time t, with bounds checking."""
    if vi < 0 or vi >= V.shape[0] or t < 0 or t >= V.shape[1]:
        return default
    val = float(V[vi, t])
    return val if not np.isnan(val) else default


def _rate_of_change(V: np.ndarray, vi: int, t: int, window: int) -> float:
    """Compute ΔX/Δt over specified window (years)."""
    steps = window // TIME_STEP
    if t < steps or steps < 1:
        return 0.0
    val_now = _safe_get(V, vi, t)
    val_past = _safe_get(V, vi, t - steps)
    return val_now - val_past


def _trend_slope(V: np.ndarray, vi: int, t: int, lookback_steps: int = 10) -> float:
    """Linear regression slope over last N time points."""
    if t < 3:
        return 0.0
    window_start = max(0, t - lookback_steps)
    window_size = t - window_start + 1
    if window_size < 3:
        return 0.0
    x = np.arange(window_size, dtype=np.float64)
    y = np.array([_safe_get(V, vi, window_start + j) for j in range(window_size)],
                 dtype=np.float64)
    x_mean = x.mean()
    y_mean = y.mean()
    num = np.sum((x - x_mean) * (y - y_mean))
    den = np.sum((x - x_mean) ** 2)
    if abs(den) < 1e-10:
        return 0.0
    return float(num / den)


def _volatility(V: np.ndarray, vi: int, t: int, lookback_steps: int = 10) -> float:
    """Standard deviation over last N time points."""
    window_start = max(0, t - lookback_steps)
    window_size = t - window_start + 1
    if window_size < 2:
        return 0.0
    vals = np.array([_safe_get(V, vi, window_start + j) for j in range(window_size)],
                    dtype=np.float64)
    return float(np.std(vals))


def extract_real_features_direct(
    V: np.ndarray,
    t: int,
    repair_schedule: np.ndarray,
    var_idx: Dict[str, int],
    n_vars: int,
) -> Dict[str, float]:
    """Extract features DIRECTLY from real Seshat variables at time t.

    No theory proxy mapping. Uses raw Seshat variables for:
      - Levels (current values)
      - Rates of change (Δ over 5, 10, 25 year windows)
      - Ratios between variables
      - Composite fragility/resilience indices
      - Temporal features (trend, volatility)
      - Interaction features

    Args:
        V: Variable matrix of shape (n_vars, T).
        t: Time index.
        repair_schedule: Binary array of repair events.
        var_idx: Dict mapping variable name → column index in V.
        n_vars: Total number of variables in V.

    Returns:
        Dict of feature name → value.
    """
    eps = 1e-6
    features: Dict[str, float] = {}

    # ── Helper: get value by name ──
    def g(name: str) -> float:
        return _safe_get(V, var_idx.get(name, -1), t)

    # ── Convenience: get all level values ──
    hier = g("Hier")
    gov = g("Gov")
    infra = g("Infra")
    info = g("Info")
    money = g("Money")
    relig = g("ReligLev")
    mil = g("MilLev")
    adm = g("AdmLev")
    pop = g("Pop")
    terr = g("Terr")
    cap = g("Cap")
    polpop = g("PolPop")
    polterr = g("PolTerr")
    cappop = g("CapPop")

    # ── 2a. LEVELS: raw Seshat variable values ──
    for var in ALL_VARS:
        features[f"level_{var}"] = g(var)

    # ── 2b. RATES OF CHANGE: ΔX/Δt over 5, 10, 25 year windows ──
    rate_vars = ["Hier", "Gov", "Infra", "Info", "Money", "ReligLev",
                 "MilLev", "AdmLev", "Pop", "PolPop"]
    for var in rate_vars:
        vi = var_idx.get(var, -1)
        if vi < 0:
            continue
        for window in [5, 10, 25]:
            delta = _rate_of_change(V, vi, t, window)
            features[f"rate_{var}_w{window}"] = delta

    # ── 2c. RATIOS ──
    features["ratio_gov_infra"] = gov / (infra + eps)
    features["ratio_hier_gov"] = hier / (gov + eps)
    features["ratio_mil_gov"] = mil / (gov + eps)
    features["ratio_pop_terr"] = (pop + polpop) / (terr + polterr + eps)  # population density

    # ── 2d. COMPOSITE INDICES ──
    features["composite_fragility"] = (1.0 - np.clip(gov, 0, 1)) * \
                                       (1.0 - np.clip(infra, 0, 1)) * np.clip(hier, 0, 1)
    features["composite_resilience"] = np.clip(gov, 0, 1) * np.clip(infra, 0, 1) * \
                                        (1.0 - np.clip(hier, 0, 1))
    features["composite_elite_burden"] = hier / (np.clip(gov, 0, 1) * np.clip(infra, 0, 1) + eps)
    features["composite_military_pressure"] = mil / (np.clip(gov, 0, 1) + eps)
    features["composite_fiscal_capacity"] = money * infra
    features["composite_admin_complexity"] = adm * hier

    # ── 2e. TEMPORAL FEATURES ──
    # Years since last repair event
    steps_since_repair = 0
    for prev in range(t, -1, -1):
        if repair_schedule[prev] > 0.5:
            break
        steps_since_repair += 1
    features["temporal_years_since_event"] = float(steps_since_repair * TIME_STEP)
    features["temporal_steps_since_event"] = float(steps_since_repair)
    features["temporal_recent_event"] = 1.0 if steps_since_repair <= 5 else 0.0

    # Trend slopes for key variables
    trend_vars = ["Hier", "Gov", "Infra", "Money", "MilLev", "Pop", "PolPop"]
    for var in trend_vars:
        vi = var_idx.get(var, -1)
        if vi < 0:
            continue
        features[f"trend_{var}"] = _trend_slope(V, vi, t, 10)

    # Volatility for key variables
    vol_vars = ["Hier", "Gov", "Infra", "Money", "MilLev", "Pop"]
    for var in vol_vars:
        vi = var_idx.get(var, -1)
        if vi < 0:
            continue
        features[f"volatility_{var}"] = _volatility(V, vi, t, 10)

    # ── 2f. INTERACTION FEATURES ──
    features["interact_gov_mil"] = gov * mil
    features["interact_infra_hier"] = infra * hier
    features["interact_govinv_pop"] = (1.0 - np.clip(gov, 0, 1)) * (pop + polpop) / 2.0

    # ── 2g. ADDITIONAL DERIVED FEATURES ──
    # State capacity composite
    features["derived_state_capacity"] = (gov + infra + money) / 3.0
    # Social cohesion
    features["derived_social_cohesion"] = (1.0 - np.clip(hier, 0, 1)) * relig
    # Military burden
    features["derived_military_burden"] = mil / ((pop + polpop + eps) / 2.0)
    # Scar tissue (accumulated repair density)
    scar = 0.0
    scar_window = min(t, 20)
    if scar_window > 0:
        scar = float(np.sum(repair_schedule[max(0, t - scar_window):t + 1]) / (scar_window + 1))
    features["derived_scar_tissue"] = scar

    return features


def build_real_feature_matrix_direct(
    V: np.ndarray,
    repair_schedule: np.ndarray,
    T: int,
    var_idx: Dict[str, int],
    n_vars: int,
) -> Tuple[np.ndarray, List[str]]:
    """Build feature matrix X from direct Seshat variables.

    Returns (X, feature_names) where X has shape (T, D).
    """
    feature_names: Optional[List[str]] = None
    rows: List[List[float]] = []

    for t in range(T):
        feats = extract_real_features_direct(V, t, repair_schedule, var_idx, n_vars)
        if feature_names is None:
            feature_names = sorted(feats.keys())
        row = [feats[name] for name in feature_names]  # type: ignore[union-index]
        rows.append(row)

    X = np.array(rows, dtype=np.float64)
    X = np.clip(np.nan_to_num(X, nan=0.0), -100.0, 100.0)

    assert feature_names is not None
    return X, feature_names


# ══════════════════════════════════════════════════════════════════════
# 3. Collapse Labels (same as collapse_prediction.py)
# ══════════════════════════════════════════════════════════════════════


def define_collapse_labels(
    repair_schedule: np.ndarray,
    horizon: int = HORIZON,
) -> np.ndarray:
    """Label each time step by whether a collapse occurs within horizon."""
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
    """Define survival-analysis labels (time_to_event, event_indicator)."""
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
# 4. Logistic Regression (L2 and L1, from scratch)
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

    @property
    def coefficients(self) -> np.ndarray:
        return self.w / self.std_


class LogisticRegressionL1:
    """Binary logistic regression with L1 (Lasso) regularization.

    Uses proximal gradient descent (soft-thresholding).
    """

    def __init__(
        self,
        lr: float = 0.01,
        n_iter: int = 3000,
        l1: float = 0.01,
        tol: float = 1e-6,
        verbose: bool = False,
    ) -> None:
        self.lr = lr
        self.n_iter = n_iter
        self.l1 = l1
        self.tol = tol
        self.verbose = verbose
        self.w: np.ndarray = np.array([])
        self.b: float = 0.0
        self.mean_: np.ndarray = np.array([])
        self.std_: np.ndarray = np.array([])
        self._fitted: bool = False

    def _soft_threshold(self, w: np.ndarray, threshold: float) -> np.ndarray:
        """Proximal operator for L1 (soft-thresholding)."""
        return np.sign(w) * np.maximum(np.abs(w) - threshold, 0.0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionL1":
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

            # Gradient of smooth part
            grad_w = Xs.T @ (p - y) / n
            grad_b = np.mean(p - y)

            # Proximal gradient step for w (FISTA-style)
            self.w = self._soft_threshold(self.w - self.lr * grad_w, self.lr * self.l1)
            self.b -= self.lr * grad_b

            if i % 100 == 0 and i > 0:
                ce = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
                reg = self.l1 * np.sum(np.abs(self.w))
                loss = float(ce + reg)
                if abs(prev_loss - loss) < self.tol:
                    if self.verbose:
                        print(f"    L1 Converged at iter {i}, loss={loss:.6f}")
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

    @property
    def coefficients(self) -> np.ndarray:
        return self.w / self.std_

    @property
    def n_nonzero(self) -> int:
        return int(np.sum(np.abs(self.w) > 1e-8))


# ══════════════════════════════════════════════════════════════════════
# 5. Simple Gradient Boosting (from scratch)
# ══════════════════════════════════════════════════════════════════════


class SimpleDecisionTreeRegressor:
    """Minimal decision tree regressor for gradient boosting.

    Uses greedy top-down induction with max_depth constraint.
    Predicts the mean of samples in each leaf.
    """

    def __init__(self, max_depth: int = 2, min_samples_leaf: int = 5):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self._tree: Optional[dict] = None

    def fit(self, X: np.ndarray, residuals: np.ndarray) -> "SimpleDecisionTreeRegressor":
        self._tree = self._build_tree(X, residuals, depth=0)
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> dict:
        n = len(y)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.std(y) < 1e-8:
            return {"is_leaf": True, "value": float(np.mean(y))}

        # Find best split
        best_gain = -1.0
        best_feat = -1
        best_thresh = 0.0
        total_var = np.var(y) * n  # total sum of squares

        d = X.shape[1]
        # Limit to subset of features for speed
        feat_indices = np.random.choice(d, min(d, max(1, d // 2)), replace=False)

        for fi in feat_indices:
            col = X[:, fi]
            unique_vals = np.unique(col)
            if len(unique_vals) <= 1:
                continue
            # Use quantile-based thresholds for speed
            thresholds = np.quantile(col, [0.25, 0.5, 0.75])

            for thresh in thresholds:
                left_mask = col <= thresh
                right_mask = ~left_mask
                n_left = left_mask.sum()
                n_right = right_mask.sum()
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                left_var = np.var(y[left_mask]) * n_left if n_left > 1 else 0.0
                right_var = np.var(y[right_mask]) * n_right if n_right > 1 else 0.0
                gain = total_var - left_var - right_var

                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(fi)
                    best_thresh = float(thresh)

        if best_feat < 0:
            return {"is_leaf": True, "value": float(np.mean(y))}

        left_mask = X[:, best_feat] <= best_thresh
        return {
            "is_leaf": False,
            "feature": best_feat,
            "threshold": best_thresh,
            "left": self._build_tree(X[left_mask], y[left_mask], depth + 1),
            "right": self._build_tree(X[~left_mask], y[~left_mask], depth + 1),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(x) for x in X], dtype=np.float64)

    def _predict_one(self, x: np.ndarray) -> float:
        node = self._tree
        while node is not None and not node.get("is_leaf", True):
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        if node is None:
            return 0.0
        return float(node["value"])


class GradientBoostingClassifier:
    """Simple gradient boosting for binary classification.

    Uses decision trees as base learners, fits to pseudo-residuals
    of logistic loss.
    """

    def __init__(
        self,
        n_estimators: int = 30,
        learning_rate: float = 0.05,
        max_depth: int = 2,
        subsample: float = 0.7,
        min_samples_leaf: int = 5,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees: List[SimpleDecisionTreeRegressor] = []
        self.init_pred: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingClassifier":
        y = np.asarray(y, dtype=np.float64)
        n = len(y)

        # Initialize with log-odds of base rate
        p0 = np.clip(np.mean(y), 1e-8, 1 - 1e-8)
        self.init_pred = float(np.log(p0 / (1.0 - p0)))
        F = np.full(n, self.init_pred, dtype=np.float64)

        rng = np.random.default_rng(self.random_state)

        for i in range(self.n_estimators):
            p = 1.0 / (1.0 + np.exp(-np.clip(F, -50.0, 50.0)))
            # Pseudo-residuals for logistic loss: y - p
            residuals = y - p

            # Subsample
            if self.subsample < 1.0:
                n_sub = max(int(n * self.subsample), self.min_samples_leaf * 2)
                idx = rng.choice(n, n_sub, replace=False)
            else:
                idx = np.arange(n)
                n_sub = n

            tree = SimpleDecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(X[idx], residuals[idx])

            # Update with learning rate
            pred_update = tree.predict(X)
            F += self.learning_rate * pred_update

            self.trees.append(tree)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        F = np.full(X.shape[0], self.init_pred, dtype=np.float64)
        for tree in self.trees:
            F += self.learning_rate * tree.predict(X)
        return 1.0 / (1.0 + np.exp(-np.clip(F, -50.0, 50.0)))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int32)


# ══════════════════════════════════════════════════════════════════════
# 6. C-index and Brier Score (same as collapse_prediction.py)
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
# 7. LOCO Cross-Validation with Direct Real Data
# ══════════════════════════════════════════════════════════════════════


def run_loco_direct(
    civ_data: Dict[str, Dict[str, Any]],
    civ_names: List[str],
) -> Dict[str, Any]:
    """Leave-One-Civilization-Out cross-validation.

    Trains on all civilizations except the held-out one.
    Evaluates logistic L2, logistic L1, and gradient boosting.
    """
    print(f"\n{'='*70}")
    print(f"  LOCO Cross-Validation (Direct Real Seshat Data)")
    print(f"{'='*70}\n")

    n_civs = len(civ_names)
    model_results: Dict[str, Dict[str, Any]] = {
        "logistic_l2": {"c_indices": [], "briers": []},
        "logistic_l1": {"c_indices": [], "briers": []},
        "gradient_boosting": {"c_indices": [], "briers": []},
    }
    per_civ: Dict[str, Dict[str, Any]] = {}
    l1_weights_accum: Dict[int, float] = {}  # feature index → sum of abs weights
    n_l1_folds = 0
    n_valid_folds = 0

    rng = np.random.default_rng(42)

    for holdout_idx, holdout_name in enumerate(civ_names):
        # ── Build training set from all other civilizations ──
        X_train_list: List[np.ndarray] = []
        y_train_list: List[np.ndarray] = []
        feature_names: Optional[List[str]] = None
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
            if feature_names is None:
                feature_names = data["feature_names"]
            X_train_list.append(data["X"][mask])
            y_train_list.append(yb[mask])
            n_train_civs += 1

        if len(X_train_list) == 0:
            print(f"  [{holdout_idx + 1}/{n_civs}] {holdout_name}: no training data → skip")
            per_civ[holdout_name] = {"status": "skipped", "reason": "no training data"}
            continue

        X_train = np.vstack(X_train_list)
        y_train = np.hstack(y_train_list)

        if len(np.unique(y_train)) < 2:
            print(f"  [{holdout_idx + 1}/{n_civs}] {holdout_name}: degenerate training → skip")
            per_civ[holdout_name] = {"status": "skipped", "reason": "degenerate training"}
            continue

        # ── Hold-out data ──
        holdout_data = civ_data.get(holdout_name)
        if holdout_data is None or holdout_data.get("X") is None:
            print(f"  [{holdout_idx + 1}/{n_civs}] {holdout_name}: no hold-out data → skip")
            per_civ[holdout_name] = {"status": "skipped", "reason": "no hold-out data"}
            continue

        X_test = holdout_data["X"]
        y_test_bin = holdout_data["y_binary"]
        surv_time = holdout_data["surv_time"]
        surv_event = holdout_data["surv_event"]

        test_mask = y_test_bin >= 0
        if test_mask.sum() < 2 or len(np.unique(y_test_bin[test_mask])) < 2:
            print(f"  [{holdout_idx + 1}/{n_civs}] {holdout_name}: insufficient test data → skip")
            per_civ[holdout_name] = {"status": "skipped", "reason": "insufficient test data"}
            continue

        X_test_valid = X_test[test_mask]
        y_test_valid = y_test_bin[test_mask]
        survival_info = np.column_stack([surv_time[test_mask], surv_event[test_mask]])

        n_valid_folds += 1
        per_civ_entry: Dict[str, Any] = {
            "status": "evaluated",
            "n_test": int(test_mask.sum()),
            "n_train": int(len(y_train)),
            "n_train_civs": n_train_civs,
            "positive_rate": round(float(y_test_valid.mean()), 4),
        }

        # ── Model 1: Logistic Regression L2 ──
        lr_l2 = LogisticRegression(lr=0.01, n_iter=2000, l2=0.01)
        lr_l2.fit(X_train, y_train)
        proba_l2 = lr_l2.predict_proba(X_test_valid)
        c_l2 = concordance_index(survival_info, proba_l2)
        b_l2 = brier_score(y_test_valid, proba_l2)
        model_results["logistic_l2"]["c_indices"].append(c_l2)
        model_results["logistic_l2"]["briers"].append(b_l2)
        per_civ_entry["logistic_l2_c_index"] = round(c_l2, 4)
        per_civ_entry["logistic_l2_brier"] = round(b_l2, 4)

        # ── Model 2: Logistic Regression L1 ──
        lr_l1 = LogisticRegressionL1(lr=0.01, n_iter=3000, l1=0.01)
        lr_l1.fit(X_train, y_train)
        proba_l1 = lr_l1.predict_proba(X_test_valid)
        c_l1 = concordance_index(survival_info, proba_l1)
        b_l1 = brier_score(y_test_valid, proba_l1)
        model_results["logistic_l1"]["c_indices"].append(c_l1)
        model_results["logistic_l1"]["briers"].append(b_l1)
        per_civ_entry["logistic_l1_c_index"] = round(c_l1, 4)
        per_civ_entry["logistic_l1_brier"] = round(b_l1, 4)

        # Accumulate L1 weights for feature importance
        if feature_names:
            for fi in range(len(feature_names)):
                l1_weights_accum[fi] = l1_weights_accum.get(fi, 0.0) + abs(
                    float(lr_l1.coefficients[fi])
                )
        n_l1_folds += 1

        # ── Model 3: Gradient Boosting ──
        gbm = GradientBoostingClassifier(
            n_estimators=30,
            learning_rate=0.05,
            max_depth=2,
            subsample=0.7,
            random_state=42 + holdout_idx,
        )
        gbm.fit(X_train, y_train)
        proba_gbm = gbm.predict_proba(X_test_valid)
        c_gbm = concordance_index(survival_info, proba_gbm)
        b_gbm = brier_score(y_test_valid, proba_gbm)
        model_results["gradient_boosting"]["c_indices"].append(c_gbm)
        model_results["gradient_boosting"]["briers"].append(b_gbm)
        per_civ_entry["gradient_boosting_c_index"] = round(c_gbm, 4)
        per_civ_entry["gradient_boosting_brier"] = round(b_gbm, 4)

        per_civ[holdout_name] = per_civ_entry
        print(
            f"  [{holdout_idx + 1}/{n_civs}] {holdout_name:<20s}: "
            f"L2 C={c_l2:.4f} B={b_l2:.4f}, "
            f"L1 C={c_l1:.4f} B={b_l1:.4f}, "
            f"GBM C={c_gbm:.4f} B={b_gbm:.4f}, "
            f"pos_rate={float(y_test_valid.mean()):.3f}"
        )

    # ── Random baseline ──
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

    # ── Aggregate results ──
    aggregated: Dict[str, Dict[str, float]] = {}
    for model_name, res in model_results.items():
        ci_list = res["c_indices"]
        br_list = res["briers"]
        aggregated[model_name] = {
            "c_index_mean": round(float(np.mean(ci_list)) if ci_list else 0.5, 4),
            "c_index_std": round(float(np.std(ci_list)) if ci_list else 0.0, 4),
            "brier_mean": round(float(np.mean(br_list)) if br_list else 0.5, 4),
            "brier_std": round(float(np.std(br_list)) if br_list else 0.0, 4),
            "all_c_indices": [round(float(v), 4) for v in ci_list],
            "all_briers": [round(float(v), 4) for v in br_list],
        }

    # ── Feature importance from L1 ──
    # Get feature names from first available civilization
    feature_importance: Dict[str, float] = {}
    first_civ = next((c for c in civ_names if civ_data.get(c) and civ_data[c].get("feature_names")), None)
    if first_civ and n_l1_folds > 0:
        fn = civ_data[first_civ]["feature_names"]
        for fi, total_w in sorted(l1_weights_accum.items(), key=lambda x: x[1], reverse=True):
            if fi < len(fn):
                feature_importance[fn[fi]] = round(total_w / n_l1_folds, 6)

    return {
        "models": aggregated,
        "per_civilization": per_civ,
        "feature_importance": feature_importance,
        "random_baseline_c_mean": mean_random_c,
        "n_valid_folds": n_valid_folds,
        "n_total_folds": n_civs,
    }


# ══════════════════════════════════════════════════════════════════════
# 8. Main Pipeline
# ══════════════════════════════════════════════════════════════════════


def main() -> None:
    t_start = time.monotonic()

    print("=" * 70)
    print("  Real Data DIRECT Collapse Prediction")
    print("  Formalized Chinese History Project")
    print("=" * 70)
    print()
    print("  KEY INSIGHT: Features come DIRECTLY from real Seshat variables,")
    print("  NOT from synthetic theory simulations. No theory proxy mapping.")
    print()

    # ── Step 1: Load Seshat data ──
    print("[1/5] Loading Seshat Excel data...")
    t1 = time.monotonic()
    seshat = load_seshat_data()
    print(f"  Done in {time.monotonic() - t1:.1f}s")

    # ── Step 2: Extract time series for each civilization ──
    print("\n[2/5] Extracting time series for 12 civilizations...")
    t2 = time.monotonic()
    civ_names = sorted(CIV_TO_NGA.keys())
    civ_data: Dict[str, Dict[str, Any]] = {}

    for civ_name in civ_names:
        print(f"\n  ── {civ_name} ──")
        start, end = CIV_TIME_RANGES.get(civ_name, (-2000, 1900))
        time_grid = np.array(list(range(start, end + 1, TIME_STEP)), dtype=np.float64)
        T = len(time_grid)

        repair_schedule = get_repair_schedule(civ_name, T, list(time_grid))
        n_events = int(repair_schedule.sum())

        V = extract_civilization_time_series(seshat, civ_name, time_grid)

        if V is None:
            print(f"    ❌ Insufficient data — skipping {civ_name}")
            civ_data[civ_name] = {
                "X": None, "y_binary": None, "surv_time": None, "surv_event": None,
                "T": T, "n_events": n_events, "feature_names": [],
                "status": "skipped", "reason": "insufficient data",
            }
            continue

        n_vars = V.shape[0]
        var_idx = {name: i for i, name in enumerate(ALL_VARS)}

        X, feature_names = build_real_feature_matrix_direct(V, repair_schedule, T, var_idx, n_vars)
        y_binary = define_collapse_labels(repair_schedule)
        surv_time, surv_event = define_survival_labels(repair_schedule)

        n_nonzero = int(np.sum(np.any(V > 1e-6, axis=0)))
        print(f"    T={T}, events={n_events}, features={X.shape[1]}, "
              f"non-zero ts={n_nonzero}, valid labels={int((y_binary >= 0).sum())}")
        print(f"    Feature examples: {', '.join(feature_names[:8])}...")

        civ_data[civ_name] = {
            "X": X, "y_binary": y_binary, "surv_time": surv_time, "surv_event": surv_event,
            "T": T, "n_events": n_events, "feature_names": feature_names,
            "n_features": len(feature_names), "n_valid_obs": n_nonzero,
            "status": "ok",
        }

    print(f"\n  Done in {time.monotonic() - t2:.1f}s")

    # ── Step 3: Data availability summary ──
    print(f"\n[3/5] Data availability summary")
    ok_civs = [n for n in civ_names if civ_data[n]["status"] == "ok"]
    skipped_civs = [n for n in civ_names if civ_data[n]["status"] != "ok"]
    print(f"  OK: {len(ok_civs)} civilizations")
    print(f"  Skipped: {len(skipped_civs)} ({', '.join(skipped_civs) if skipped_civs else 'none'})")
    total_time_steps = sum(civ_data[n]["T"] for n in ok_civs)
    total_events = sum(civ_data[n]["n_events"] for n in ok_civs)
    print(f"  Total time steps: {total_time_steps}, total events: {total_events}")

    for civ_name in ok_civs:
        d = civ_data[civ_name]
        print(f"    {civ_name:<20s}: T={d['T']:>4d}, events={d['n_events']:>2d}, "
              f"features={d['n_features']:>4d}")

    # ── Step 4: Run LOCO evaluation ──
    print(f"\n[4/5] Running LOCO cross-validation (direct real data)...")
    t4 = time.monotonic()
    loco_results = run_loco_direct(civ_data, ok_civs)
    print(f"\n  Done in {time.monotonic() - t4:.1f}s")

    # ── Step 5: Assemble output ──
    print(f"\n[5/5] Assembling results...")

    # Build top-10 feature importance from L1
    feature_importance = loco_results.get("feature_importance", {})
    top10_features = dict(
        sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
    )

    # Determine the direct_real best C-index for comparison
    best_model_name = max(
        loco_results["models"],
        key=lambda m: loco_results["models"][m]["c_index_mean"],
    )
    direct_real_c = loco_results["models"][best_model_name]["c_index_mean"]

    output = {
        "experiment": "real_data_direct_prediction",
        "description": "Collapse prediction trained directly on Seshat real data features",
        "config": {
            "time_step": TIME_STEP,
            "horizon": HORIZON,
            "n_civilizations_total": len(civ_names),
            "n_civilizations_ok": len(ok_civs),
            "skipped_civilizations": skipped_civs,
            "variables_used": ALL_VARS,
        },
        "models": {
            "logistic_l2": {
                "c_index": loco_results["models"]["logistic_l2"]["c_index_mean"],
                "c_index_std": loco_results["models"]["logistic_l2"]["c_index_std"],
                "brier": loco_results["models"]["logistic_l2"]["brier_mean"],
                "brier_std": loco_results["models"]["logistic_l2"]["brier_std"],
            },
            "logistic_l1": {
                "c_index": loco_results["models"]["logistic_l1"]["c_index_mean"],
                "c_index_std": loco_results["models"]["logistic_l1"]["c_index_std"],
                "brier": loco_results["models"]["logistic_l1"]["brier_mean"],
                "brier_std": loco_results["models"]["logistic_l1"]["brier_std"],
            },
            "gradient_boosting": {
                "c_index": loco_results["models"]["gradient_boosting"]["c_index_mean"],
                "c_index_std": loco_results["models"]["gradient_boosting"]["c_index_std"],
                "brier": loco_results["models"]["gradient_boosting"]["brier_mean"],
                "brier_std": loco_results["models"]["gradient_boosting"]["brier_std"],
            },
        },
        "feature_importance": feature_importance,
        "top10_features": top10_features,
        "per_civilization": loco_results["per_civilization"],
        "comparison": {
            "synthetic_transfer": 0.438,
            "direct_real": direct_real_c,
            "direct_real_best_model": best_model_name,
            "random": loco_results["random_baseline_c_mean"],
        },
        "runtime_seconds": round(time.monotonic() - t_start, 2),
    }

    # ── Save output ──
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "real_data_direct_prediction.json"

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # ── Also write to authoritative output path ──
    auth_path = Path(
        "/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/"
        ".pi-subagents/artifacts/outputs/b2075fa6/results/real_data_direct_prediction.json"
    )
    auth_path.parent.mkdir(parents=True, exist_ok=True)
    with open(auth_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # ── Summary ──
    elapsed = time.monotonic() - t_start
    print(f"\n{'='*70}")
    print("  RESULTS SUMMARY — Direct Real Seshat Data")
    print(f"{'='*70}")
    print()
    print(f"  Model comparison (C-index, mean ± std across {loco_results['n_valid_folds']} folds):")
    for model_name in ["logistic_l2", "logistic_l1", "gradient_boosting"]:
        m = loco_results["models"][model_name]
        marker = " ★" if model_name == best_model_name else ""
        print(f"    {model_name:<20s}: {m['c_index_mean']:.4f} ± {m['c_index_std']:.4f}{marker}")
    print(f"    {'random':<20s}: {loco_results['random_baseline_c_mean']:.4f}")

    print(f"\n  Brier score:")
    for model_name in ["logistic_l2", "logistic_l1", "gradient_boosting"]:
        m = loco_results["models"][model_name]
        print(f"    {model_name:<20s}: {m['brier_mean']:.4f} ± {m['brier_std']:.4f}")

    print(f"\n  Comparison with previous experiment:")
    print(f"    Synthetic→Real transfer:  0.438")
    print(f"    Direct real (best: {best_model_name}): {direct_real_c:.4f}")
    print(f"    Random baseline:          {loco_results['random_baseline_c_mean']:.4f}")

    if top10_features:
        print(f"\n  Top-10 features (L1 avg abs coefficient):")
        for name, imp in top10_features.items():
            print(f"    {name:<45s}: {imp:.6f}")

    print(f"\n  Per-civilization C-index:")
    for civ_name in ok_civs:
        pc = loco_results["per_civilization"].get(civ_name, {})
        if pc.get("status") == "evaluated":
            best_civ_c = max(
                pc.get("logistic_l2_c_index", 0),
                pc.get("logistic_l1_c_index", 0),
                pc.get("gradient_boosting_c_index", 0),
            )
            print(f"    {civ_name:<20s}: L2={pc.get('logistic_l2_c_index', 'N/A'):.4f} "
                  f"L1={pc.get('logistic_l1_c_index', 'N/A')} "
                  f"GBM={pc.get('gradient_boosting_c_index', 'N/A')} "
                  if isinstance(pc.get('logistic_l2_c_index'), float)
                  else f"    {civ_name:<20s}: best={best_civ_c:.4f}")

    print(f"\n  Output: {out_path}")
    print(f"  Authoritative output: {auth_path}")
    print(f"  Runtime: {elapsed:.1f}s")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
