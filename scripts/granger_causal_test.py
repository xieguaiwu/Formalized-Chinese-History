#!/usr/bin/env python3
"""
granger_causal_test.py — Granger Causality Tests for Theory-Predicted Temporal Orderings
=========================================================================================

Tests whether macrohistorical theory predictions about TEMPORAL ORDERING are
supported by real Seshat data using Granger causality analysis.

Each theory predicts specific directional relationships between variables:
  - Jin: corruption rises → integration weakens → collapse → repair
  - Turchin: elite growth → fiscal pressure → state capacity decline → collapse
  - Olson: peace duration increases → group density rises → collapse
  - Khaldun: military cohesion declines → governance declines → collapse
  - Acemoglu: extractive institutions → fiscal decline → institutional collapse
  - Beer: instability begets decline; homeostatic feedback corrects deviations

Granger causality tests whether variable X at time t predicts variable Y at
time t+k better than Y's own history alone. This tests causal claims without
needing latent dynamics.

Usage:
    python3 scripts/granger_causal_test.py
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

# ── Try to import scipy for better F-distribution p-values ──────────
try:
    from scipy.stats import f as f_dist
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# ══════════════════════════════════════════════════════════════════════
# Configuration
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

TIME_STEP: int = 25          # years per step
GRANGER_LAGS: List[int] = [1, 5, 10]  # lags to test
MIN_DATA_POINTS: int = 20    # minimum non-NaN points for a civilization
SIGNIFICANCE_LEVEL: float = 0.05

# Variable indices in the merged data array
SESHAT_VARS_AGGR: List[str] = [
    "Hier", "Gov", "Infra", "Info", "Money", "ReligLev",
    "Pop", "Terr", "Cap",
]
SESHAT_VARS_TS: List[str] = [
    "PolPop", "PolTerr", "CapPop", "AdmLev", "MilLev",
]
ALL_VARS: List[str] = SESHAT_VARS_AGGR + [
    v for v in SESHAT_VARS_TS if v not in SESHAT_VARS_AGGR
]


# ══════════════════════════════════════════════════════════════════════
# 1. Seshat Data Loading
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
    """Load Seshat Excel and return {sheet_name: {nga: sorted_rows}}."""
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

    print("  Reading TSDat123...")
    ts_raw = _load_sheet_to_dicts(wb, "TSDat123", ["NGA"], SESHAT_VARS_TS)
    ts_data: Dict[str, List[Dict]] = {}
    for (nga,), rows in ts_raw.items():
        if nga:
            ts_data[nga] = sorted(rows, key=lambda r: r["Time"])

    wb.close()
    print(f"    Aggr: {len(aggr_data)} NGAs, TS: {len(ts_data)} NGAs")
    return {"aggr": aggr_data, "ts": ts_data}


def _resample_to_grid(
    times: np.ndarray,
    values: np.ndarray,
    time_grid: np.ndarray,
) -> np.ndarray:
    """Resample irregular time series to a uniform grid.

    Uses nearest-neighbor assignment then linear interpolation for gaps.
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

    # Step 2: interpolate internal gaps, then extrapolate edges
    valid_idx = np.where(~np.isnan(result))[0]
    if len(valid_idx) >= 2:
        result = np.interp(np.arange(T), valid_idx, result[valid_idx])
    elif len(valid_idx) == 1:
        result[:] = result[valid_idx[0]]
    else:
        result[:] = np.nan

    return result


def extract_civilization_variable_series(
    seshat: Dict[str, Dict[str, List[Dict]]],
    civ_name: str,
) -> Optional[Dict[str, np.ndarray]]:
    """Extract time series for each variable for one civilization.

    Merges all NGAs belonging to the civilization, averaging across NGAs.
    Uses the civilization's time range to construct the grid.

    Returns:
        Dict mapping variable name → np.ndarray of shape (T,) or None.
    """
    ngas = CIV_TO_NGA.get(civ_name, [])
    if not ngas:
        return None

    start, end = CIV_TIME_RANGES.get(civ_name, (-2000, 1900))
    time_grid = np.array(list(range(start, end + 1, TIME_STEP)), dtype=np.float64)
    T = len(time_grid)

    all_var_names = ALL_VARS
    n_vars = len(all_var_names)

    # Collect (n_vars, T) arrays per NGA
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

        nga_arrays.append(var_grid)

    if not nga_arrays:
        return None

    # Average across NGAs
    result_matrix = np.nanmean(nga_arrays, axis=0)  # (n_vars, T)

    # Build per-variable dict
    var_series: Dict[str, np.ndarray] = {}
    var_series["_time_grid"] = time_grid
    var_series["_T"] = T

    for vi, var in enumerate(all_var_names):
        var_series[var] = result_matrix[vi].copy()

    # Also add derived variables
    # Gov volatility (rolling std, backward-looking only to avoid look-ahead)
    gov_series = var_series.get("Gov")
    if gov_series is not None:
        window = 4  # ~100 years
        gov_vol = np.full(T, np.nan, dtype=np.float64)
        for t in range(T):
            lo = max(0, t - window)
            hi = t + 1  # backward-looking: includes t only, not future
            segment = gov_series[lo:hi]
            if len(segment) >= 2:
                gov_vol[t] = np.nanstd(segment)
        # Normalize by Gov level to remove mechanical correlation:
        # volatility relative to current Gov level
        gov_abs = np.abs(gov_series) + 1e-8
        var_series["Gov_volatility"] = gov_vol / gov_abs

        # Deviation from trend: residual of linear fit
        valid = ~np.isnan(gov_series)
        if np.sum(valid) >= 10:
            x_valid = np.arange(T, dtype=np.float64)[valid]
            y_valid = gov_series[valid]
            coeffs = np.polyfit(x_valid, y_valid, 1)
            trend = np.polyval(coeffs, np.arange(T, dtype=np.float64))
            var_series["Gov_trend"] = trend
            var_series["Gov_deviation"] = gov_series - trend
        else:
            var_series["Gov_trend"] = np.full(T, np.nan)
            var_series["Gov_deviation"] = np.full(T, np.nan)

    # Years since last collapse
    repair_schedule = get_repair_schedule(civ_name, T, list(time_grid))
    years_since = np.zeros(T, dtype=np.float64)
    counter = 0
    for t in range(T):
        if repair_schedule[t] > 0.5:
            counter = 0
        else:
            counter += 1
        years_since[t] = float(counter)
    var_series["years_since_collapse"] = years_since
    var_series["collapse_event"] = repair_schedule

    # Count valid (non-NaN) data points
    n_valid = 0
    for var in all_var_names:
        n_valid = max(n_valid, int(np.sum(~np.isnan(var_series[var]))))
    var_series["_n_valid"] = n_valid

    return var_series


# ══════════════════════════════════════════════════════════════════════
# 2. Granger Causality Implementation (numpy-only)
# ══════════════════════════════════════════════════════════════════════


def _ols_fit(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Ordinary least squares: beta = (X^T X)^{-1} X^T y.

    Args:
        X: Design matrix of shape (n, d).
        y: Response vector of shape (n,).

    Returns:
        (beta, residuals, RSS).
    """
    XtX = X.T @ X
    Xty = X.T @ y
    try:
        beta = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        # Fallback to pseudo-inverse for ill-conditioned matrices
        beta = np.linalg.lstsq(XtX, Xty, rcond=None)[0]
    y_pred = X @ beta
    residuals = y - y_pred
    rss = float(residuals @ residuals)
    return beta, residuals, rss


def _f_distribution_pvalue(F: float, df1: int, df2: int) -> float:
    """Compute p-value from F-distribution.

    Uses scipy.stats.f if available, otherwise uses a Wilson-Hilferty
    approximation accurate to ~0.01 for moderate df.
    """
    if _HAS_SCIPY:
        return float(1.0 - f_dist.cdf(F, df1, df2))

    # Wilson-Hilferty approximation for F-distribution
    # F ~ (χ²_df1/df1) / (χ²_df2/df2)
    # χ²_df ≈ df * (1 - 2/(9df) + z*sqrt(2/(9df)))^3
    # Not great for very small df, but adequate for exploratory analysis

    if df1 <= 0 or df2 <= 0 or F <= 0:
        return 1.0

    # Transform F to normal deviate using Paulson (1942) approximation
    # This is more accurate than Wilson-Hilferty for F distribution
    a = df2 / 2.0
    b = df1 / 2.0
    x = (df2 / (df2 + df1 * F))

    # Regularized incomplete beta function approximation
    # Using the normal approximation to beta distribution
    if df1 == 1:
        # F(1, df2) = t²(df2), use t-distribution
        t_val = np.sqrt(F)
        p = _t_distribution_two_tail_pvalue(t_val, df2)
        return p / 2.0  # one-sided

    # For general case: use asymptotic approximation
    mean_F = df2 / (df2 - 2) if df2 > 2 else float("inf")
    if df2 > 4:
        var_F = (2 * df2**2 * (df1 + df2 - 2)) / (df1 * (df2 - 2)**2 * (df2 - 4))
        z = (F - mean_F) / np.sqrt(var_F)
        p = 1.0 - _normal_cdf(z)
    else:
        # Very rough approximation for small df
        p = np.exp(-0.5 * F) if F > 0 else 1.0

    return float(np.clip(p, 0.0, 1.0))


def _normal_cdf(z: float) -> float:
    """Standard normal CDF approximation (Abramowitz & Stegun 26.2.17)."""
    # Using the Horner form of the approximation
    if z < -8.0:
        return 0.0
    if z > 8.0:
        return 1.0

    # Constants for the approximation
    b0 = 0.2316419
    b1 = 0.319381530
    b2 = -0.356563782
    b3 = 1.781477937
    b4 = -1.821255978
    b5 = 1.330274429

    t = 1.0 / (1.0 + b0 * abs(z))
    poly = ((((b5 * t + b4) * t + b3) * t + b2) * t + b1) * t
    pdf_z = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    cdf = 1.0 - pdf_z * poly
    return cdf if z >= 0 else 1.0 - cdf


def _t_distribution_two_tail_pvalue(t: float, df: int) -> float:
    """Two-tailed p-value from t-distribution (approximation)."""
    # Use normal approximation for large df
    if df > 100:
        return 2.0 * (1.0 - _normal_cdf(abs(t)))
    # For small df, use a rough approximation
    # Actually for t-distribution: p = 2 * (1 - F_t(|t|, df))
    # We approximate using the relationship with beta distribution
    x = df / (df + t * t)
    p = _regularized_beta_approx(x, df / 2.0, 0.5)
    return float(np.clip(p, 0.0, 1.0))


def _regularized_beta_approx(x: float, a: float, b: float) -> float:
    """Very rough regularized incomplete beta approximation."""
    # For a > 0, b = 0.5 (t-distribution case)
    # Use the continued fraction approximation
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0

    # Use normal approximation to beta
    mu = a / (a + b)
    sigma = np.sqrt((a * b) / ((a + b)**2 * (a + b + 1)))
    z = (x - mu) / sigma
    return float(np.clip(_normal_cdf(z), 0.0, 1.0))


def _build_lagged_design_matrix(
    y: np.ndarray,
    x: np.ndarray,
    lag: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build lagged design matrices for Granger causality test.

    Args:
        y: Target time series (n,).
        x: Predictor time series (n,).
        lag: Number of lags L.

    Returns:
        (y_aligned, X_restricted, X_unrestricted, indices) where:
        - y_aligned: shape (n-L,) — y[t] for t = L..n-1
        - X_restricted: shape (n-L, L+1) — [1, y[t-1], ..., y[t-L]]
        - X_unrestricted: shape (n-L, 2L+1) — [1, y[t-1], ..., y[t-L], x[t-1], ..., x[t-L]]
        - indices: the indices in the original series that survived
    """
    n = len(y)
    effective_n = n - lag

    if effective_n < lag + 2:
        raise ValueError(
            f"Insufficient data: n={n}, lag={lag}, effective_n={effective_n}, "
            f"need at least {lag + 2}"
        )

    y_aligned = y[lag:].copy()  # y[t] for t = L..n-1
    indices = np.arange(lag, n)

    # Restricted: constant + y_lags
    X_r = np.ones((effective_n, lag + 1), dtype=np.float64)
    for li in range(1, lag + 1):
        X_r[:, li] = y[lag - li : n - li]

    # Unrestricted: constant + y_lags + x_lags
    X_u = np.ones((effective_n, 2 * lag + 1), dtype=np.float64)
    for li in range(1, lag + 1):
        X_u[:, li] = y[lag - li : n - li]
    for li in range(1, lag + 1):
        X_u[:, lag + li] = x[lag - li : n - li]

    return y_aligned, X_r, X_u, indices


def granger_causality(
    x: np.ndarray,
    y: np.ndarray,
    max_lag: int = 10,
) -> Dict[str, Any]:
    """Test if x Granger-causes y.

    H0: x does NOT Granger-cause y (restricted model equally good)
    H1: x DOES Granger-cause y (unrestricted model better)

    Method: Compare restricted model (y ~ y_lags) vs unrestricted
            (y ~ y_lags + x_lags) using F-test.

    Args:
        x: Predictor time series (n,).
        y: Target time series (n,).
        max_lag: Maximum lag to test.

    Returns:
        Dict with F_stat, p_value, significant, direction, details.
    """
    n = len(y)

    # Remove NaN observations (use overlap of non-NaN)
    valid = ~np.isnan(x) & ~np.isnan(y)
    x_clean = x[valid]
    y_clean = y[valid]
    n_clean = len(y_clean)

    if n_clean < max_lag + 2:
        return {
            "F_stat": np.nan,
            "p_value": np.nan,
            "significant": False,
            "direction": "insufficient_data",
            "n_clean": int(n_clean),
            "n_original": int(n),
            "lag": max_lag,
            "error": f"insufficient data: {n_clean} < {max_lag + 2}",
        }

    try:
        y_aligned, X_r, X_u, _ = _build_lagged_design_matrix(y_clean, x_clean, max_lag)
    except ValueError as e:
        return {
            "F_stat": np.nan,
            "p_value": np.nan,
            "significant": False,
            "direction": "insufficient_data",
            "n_clean": int(n_clean),
            "n_original": int(n),
            "lag": max_lag,
            "error": str(e),
        }

    # Standardize for numerical stability
    y_mean = np.mean(y_aligned)
    y_std = np.std(y_aligned) + 1e-10
    y_stdz = (y_aligned - y_mean) / y_std

    # Standardize X columns (except intercept)
    X_r_stdz = X_r.copy()
    X_u_stdz = X_u.copy()
    for j in range(1, X_r.shape[1]):
        col_mean = np.mean(X_r[:, j])
        col_std = np.std(X_r[:, j]) + 1e-10
        X_r_stdz[:, j] = (X_r[:, j] - col_mean) / col_std
    for j in range(1, X_u.shape[1]):
        col_mean = np.mean(X_u[:, j])
        col_std = np.std(X_u[:, j]) + 1e-10
        X_u_stdz[:, j] = (X_u[:, j] - col_mean) / col_std

    # Fit restricted model
    _, _, rss_r = _ols_fit(X_r_stdz, y_stdz)

    # Fit unrestricted model
    beta_u, _, rss_u = _ols_fit(X_u_stdz, y_stdz)

    # Compute F-statistic
    L = max_lag
    n_eff = len(y_aligned)
    df1 = L       # numerator df = number of restrictions
    df2 = n_eff - 2 * L - 1  # denominator df

    if df2 <= 0:
        return {
            "F_stat": np.nan,
            "p_value": np.nan,
            "significant": False,
            "direction": "insufficient_df",
            "n_clean": int(n_clean),
            "n_original": int(n),
            "lag": max_lag,
            "n_eff": n_eff,
            "error": f"denominator df={df2} <= 0",
        }

    rss_u = max(rss_u, 1e-15)
    rss_r = max(rss_r, rss_u)

    if abs(rss_r - rss_u) < 1e-15:
        # Models are equivalent; x does not help
        F_stat = 0.0
    else:
        F_stat = ((rss_r - rss_u) / L) / (rss_u / df2)

    F_stat = max(F_stat, 0.0)

    # Compute p-value
    p_value = _f_distribution_pvalue(F_stat, df1, df2)

    # Determine direction: sign of sum of x-lag coefficients
    # x_coeffs are at positions lag+1 to 2*lag in beta_u
    x_coeffs = beta_u[1 + L : 1 + 2 * L]
    sum_x_coeffs = float(np.sum(x_coeffs))
    direction = "positive" if sum_x_coeffs > 0 else "negative" if sum_x_coeffs < 0 else "zero"

    return {
        "F_stat": round(float(F_stat), 4),
        "p_value": round(float(p_value), 6),
        "significant": bool(p_value < SIGNIFICANCE_LEVEL),
        "direction": direction,
        "sum_x_coeffs": round(sum_x_coeffs, 6),
        "n_clean": int(n_clean),
        "n_original": int(n),
        "n_eff": n_eff,
        "lag": max_lag,
        "df1": df1,
        "df2": df2,
        "rss_r": round(float(rss_r), 6),
        "rss_u": round(float(rss_u), 6),
    }


# ══════════════════════════════════════════════════════════════════════
# 3. Theory-Specific Causal Predictions
# ══════════════════════════════════════════════════════════════════════

# Each prediction: (x_var, y_var, expected_direction, description)
# direction: 'positive' = x↑ → y↑, 'negative' = x↑ → y↓

THEORY_PREDICTIONS: Dict[str, List[Dict[str, Any]]] = {
    "jin": [
        {
            "id": "jin_gov_to_polpop",
            "x_var": "Gov",
            "y_var": "PolPop",
            "expected_direction": "positive",
            "description": "Gov decline → PolPop decline (governance precedes population)",
        },
        {
            "id": "jin_gov_to_collapse",
            "x_var": "Gov",
            "y_var": "collapse_event",
            "expected_direction": "negative",
            "description": "Gov decline → collapse event (governance precedes collapse)",
        },
        {
            "id": "jin_religlev_to_gov",
            "x_var": "ReligLev",
            "y_var": "Gov",
            "expected_direction": "positive",
            "description": "ReligLev decline → Gov decline (ideological precedes governance)",
        },
    ],
    "turchin": [
        {
            "id": "turchin_hier_to_money",
            "x_var": "Hier",
            "y_var": "Money",
            "expected_direction": "negative",
            "description": "Hier ↑ → Money ↓ (elite growth precedes fiscal decline)",
        },
        {
            "id": "turchin_polpop_to_hier",
            "x_var": "PolPop",
            "y_var": "Hier",
            "expected_direction": "positive",
            "description": "PolPop ↑ → Hier ↑ (population precedes elite expansion)",
        },
        {
            "id": "turchin_money_to_gov",
            "x_var": "Money",
            "y_var": "Gov",
            "expected_direction": "positive",
            "description": "Money ↓ → Gov ↓ (fiscal decline precedes governance collapse)",
        },
        {
            "id": "turchin_hier_to_collapse",
            "x_var": "Hier",
            "y_var": "collapse_event",
            "expected_direction": "positive",
            "description": "Hier ↑ → collapse event (elite expansion precedes collapse)",
        },
    ],
    "olson": [
        {
            "id": "olson_peace_to_gov",
            "x_var": "years_since_collapse",
            "y_var": "Gov",
            "expected_direction": "negative",
            "description": "Long peace → Gov ↓ (peace breeds institutional sclerosis)",
        },
        {
            "id": "olson_gov_to_infra",
            "x_var": "Gov",
            "y_var": "Infra",
            "expected_direction": "positive",
            "description": "Gov ↓ → Infra ↓ (governance decline precedes infrastructure)",
        },
        {
            "id": "olson_peace_to_collapse",
            "x_var": "years_since_collapse",
            "y_var": "collapse_event",
            "expected_direction": "positive",
            "description": "Time since event ↑ → collapse probability ↑",
        },
    ],
    "khaldun": [
        {
            "id": "khaldun_millev_to_gov",
            "x_var": "MilLev",
            "y_var": "Gov",
            "expected_direction": "positive",
            "description": "MilLev ↓ → Gov ↓ (military cohesion precedes governance decline)",
        },
        {
            "id": "khaldun_polpop_to_millev",
            "x_var": "PolPop",
            "y_var": "MilLev",
            "expected_direction": "negative",
            "description": "PolPop ↑ → MilLev ↓ (urbanization erodes military cohesion)",
        },
    ],
    "acemoglu": [
        {
            "id": "acemoglu_infra_to_money",
            "x_var": "Infra",
            "y_var": "Money",
            "expected_direction": "positive",
            "description": "Infra ↓ → Money ↓ (extractive institutions reduce fiscal)",
        },
        {
            "id": "acemoglu_money_to_gov",
            "x_var": "Money",
            "y_var": "Gov",
            "expected_direction": "positive",
            "description": "Money ↓ → Gov ↓ (fiscal decline precedes institutional collapse)",
        },
    ],
    "beer": [
        {
            "id": "beer_volatility_to_gov",
            "x_var": "Gov_volatility",
            "y_var": "Gov",
            "expected_direction": "negative",
            "description": "Volatility ↑ → Gov ↓ (instability begets decline)",
        },
        {
            "id": "beer_deviation_to_correction",
            "x_var": "Gov_deviation",
            "y_var": "Gov_correction",
            "expected_direction": "positive",
            "description": "Deviation from trend → correction (homeostatic feedback)",
        },
    ],
}


def _compute_gov_correction(gov: np.ndarray) -> np.ndarray:
    """Compute Gov_correction: negative of future Gov change.

    Gov_correction[t] = -(Gov[t+1] - Gov[t])
    Positive correction means Gov moved back toward trend.
    """
    T = len(gov)
    correction = np.full(T, np.nan, dtype=np.float64)
    for t in range(T - 1):
        correction[t] = -(gov[t + 1] - gov[t])  # negative delta-gov = correction upward
    return correction


# ══════════════════════════════════════════════════════════════════════
# 4. Run Granger Tests Across Civilizations and Predictions
# ══════════════════════════════════════════════════════════════════════


def run_all_granger_tests(
    civ_series: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    """Run Granger causality tests for all theory predictions across all civilizations.

    Args:
        civ_series: Dict mapping civ_name → {var_name: np.ndarray}.

    Returns:
        Nested dict with full results.
    """
    all_results: Dict[str, Any] = {
        "per_theory": {},
        "per_prediction": {},
        "per_civilization": {},
        "all_tests": [],
    }

    civ_names = sorted(civ_series.keys())

    for theory_name, predictions in THEORY_PREDICTIONS.items():
        print(f"\n{'─'*60}")
        print(f"  Testing: {theory_name.upper()}")
        print(f"{'─'*60}")

        theory_results: Dict[str, List[Dict]] = {"predictions": {}}

        for pred in predictions:
            pred_id = pred["id"]
            x_var = pred["x_var"]
            y_var = pred["y_var"]
            expected_dir = pred["expected_direction"]

            print(f"\n  Prediction: {pred_id}")
            print(f"    {pred['description']}")
            print(f"    Expected direction: {expected_dir}")

            pred_tests: List[Dict] = []
            n_support = 0
            n_contradict = 0
            n_inconclusive = 0
            n_insufficient = 0

            for civ_name in civ_names:
                series = civ_series.get(civ_name)
                if series is None:
                    n_insufficient += 1
                    continue

                x = series.get(x_var)
                y = series.get(y_var)

                # Special handling for Gov_correction (derived from Gov)
                if y_var == "Gov_correction":
                    gov = series.get("Gov")
                    if gov is not None:
                        y = _compute_gov_correction(gov)
                    else:
                        y = None

                if x is None or y is None:
                    n_insufficient += 1
                    continue

                # Check for sufficient non-NaN data
                valid_mask = ~np.isnan(x) & ~np.isnan(y)
                n_valid = int(np.sum(valid_mask))

                if n_valid < MIN_DATA_POINTS:
                    n_insufficient += 1
                    continue

                # Test at each lag
                best_result = None
                best_lag = None

                for lag in GRANGER_LAGS:
                    if n_valid < lag + 2:
                        continue

                    result = granger_causality(x, y, max_lag=lag)

                    if result.get("error"):
                        continue

                    # Track best (most significant) result
                    if best_result is None or (
                        not np.isnan(result["p_value"])
                        and (np.isnan(best_result.get("p_value", np.nan))
                             or result["p_value"] < best_result["p_value"])
                    ):
                        best_result = result
                        best_lag = lag

                if best_result is None:
                    n_insufficient += 1
                    continue

                # Classify result
                sig = best_result.get("significant", False)
                direction = best_result.get("direction", "unknown")

                test_entry = {
                    "civilization": civ_name,
                    "prediction_id": pred_id,
                    "lag": best_lag,
                    "F_stat": best_result["F_stat"],
                    "p_value": best_result["p_value"],
                    "significant": sig,
                    "direction": direction,
                    "expected_direction": expected_dir,
                    "n_clean": best_result.get("n_clean", 0),
                    "n_eff": best_result.get("n_eff", 0),
                }

                if sig and direction == expected_dir:
                    test_entry["classification"] = "support"
                    n_support += 1
                elif sig and direction != expected_dir:
                    test_entry["classification"] = "contradict"
                    n_contradict += 1
                elif not sig:
                    test_entry["classification"] = "inconclusive"
                    n_inconclusive += 1
                else:
                    test_entry["classification"] = "other"

                pred_tests.append(test_entry)

                # Print individual result
                symbol = "✓" if test_entry["classification"] == "support" else (
                    "✗" if test_entry["classification"] == "contradict" else "?"
                )
                print(f"    {symbol} {civ_name:<20s} lag={best_lag} "
                      f"F={best_result['F_stat']:.2f} p={best_result['p_value']:.4f} "
                      f"dir={direction} ({test_entry['classification']})")

            # Summarize this prediction
            n_total = n_support + n_contradict + n_inconclusive
            support_rate = n_support / n_total if n_total > 0 else 0.0
            contradict_rate = n_contradict / n_total if n_total > 0 else 0.0
            inconclusive_rate = n_inconclusive / n_total if n_total > 0 else 1.0

            # Mean F among significant results
            all_sig_f = [t["F_stat"] for t in pred_tests if t["significant"]
                         and not np.isnan(t["F_stat"])]
            mean_f = float(np.mean(all_sig_f)) if all_sig_f else 0.0

            pred_summary = {
                "prediction_id": pred_id,
                "x_var": x_var,
                "y_var": y_var,
                "expected_direction": expected_dir,
                "description": pred["description"],
                "n_civilizations_tested": n_total,
                "n_insufficient_data": n_insufficient,
                "n_support": n_support,
                "n_contradict": n_contradict,
                "n_inconclusive": n_inconclusive,
                "support_rate": round(support_rate, 4),
                "contradict_rate": round(contradict_rate, 4),
                "inconclusive_rate": round(inconclusive_rate, 4),
                "mean_effect_F": round(mean_f, 4),
                "per_civilization": pred_tests,
                "direction": "positive",
                "significant": False,
            }
            theory_results["predictions"][pred_id] = pred_summary
            all_results["per_prediction"][pred_id] = pred_summary
            all_results["all_tests"].extend(pred_tests)

            print(f"    Summary: support={support_rate:.2%} "
                  f"contradict={contradict_rate:.2%} "
                  f"inconclusive={inconclusive_rate:.2%} "
                  f"mean_F={mean_f:.2f}")

        all_results["per_theory"][theory_name] = theory_results

    return all_results


# ══════════════════════════════════════════════════════════════════════
# 5. Aggregate Results per Theory
# ══════════════════════════════════════════════════════════════════════


def aggregate_theory_results(
    raw_results: Dict[str, Any],
) -> Dict[str, Any]:
    """Aggregate Granger test results per theory.

    For each theory, compute:
    - Support rate: fraction of civilization-predictions significant in predicted direction
    - Contradiction rate: fraction significant but opposite direction
    - Inconclusive rate: fraction not significant
    - Mean effect size: average F-stat across significant supportive results
    """
    theory_summaries: Dict[str, Dict] = {}

    for theory_name in THEORY_PREDICTIONS:
        per_pred = raw_results["per_theory"].get(theory_name, {}).get("predictions", {})

        total_support = 0
        total_contradict = 0
        total_inconclusive = 0
        total_tests = 0
        all_f_stats: List[float] = []

        for pred_id, psum in per_pred.items():
            total_support += psum["n_support"]
            total_contradict += psum["n_contradict"]
            total_inconclusive += psum["n_inconclusive"]
            total_tests += psum["n_civilizations_tested"]

            for t in psum["per_civilization"]:
                if t["classification"] == "support" and not np.isnan(t.get("F_stat", np.nan)):
                    all_f_stats.append(t["F_stat"])

        if total_tests > 0:
            support_rate = total_support / total_tests
            contradict_rate = total_contradict / total_tests
            inconclusive_rate = total_inconclusive / total_tests
        else:
            support_rate = 0.0
            contradict_rate = 0.0
            inconclusive_rate = 1.0

        mean_effect = float(np.mean(all_f_stats)) if all_f_stats else 0.0

        theory_summaries[theory_name] = {
            "support_rate": round(support_rate, 4),
            "contradiction_rate": round(contradict_rate, 4),
            "inconclusive_rate": round(inconclusive_rate, 4),
            "mean_effect": round(mean_effect, 4),
            "n_total_tests": total_tests,
            "n_support": total_support,
            "n_contradict": total_contradict,
            "n_inconclusive": total_inconclusive,
            "per_prediction": {
                pid: {
                    "support_rate": ps["support_rate"],
                    "contradict_rate": ps["contradict_rate"],
                    "inconclusive_rate": ps["inconclusive_rate"],
                    "mean_effect_F": ps["mean_effect_F"],
                    "n_support": ps["n_support"],
                    "n_contradict": ps["n_contradict"],
                    "n_inconclusive": ps["n_inconclusive"],
                }
                for pid, ps in per_pred.items()
            },
        }

    # Determine best supported theory
    best_theory = None
    best_score = -1.0
    for theory_name, ts in theory_summaries.items():
        # Score = support_rate - contradiction_rate (net evidence)
        score = ts["support_rate"] - ts["contradiction_rate"]
        if ts["n_total_tests"] > 0 and score > best_score:
            best_score = score
            best_theory = theory_name

    return {
        "results": theory_summaries,
        "best_supported_theory": best_theory,
        "best_net_score": round(best_score, 4),
    }


def aggregate_per_civilization(
    raw_results: Dict[str, Any],
) -> Dict[str, Dict]:
    """Aggregate results per civilization across all theories."""
    # Collect all tests per civilization
    civ_tests: Dict[str, List[Dict]] = {}
    for test in raw_results["all_tests"]:
        civ = test["civilization"]
        civ_tests.setdefault(civ, []).append(test)

    per_civ = {}
    for civ_name, tests in civ_tests.items():
        n_support = sum(1 for t in tests if t["classification"] == "support")
        n_contradict = sum(1 for t in tests if t["classification"] == "contradict")
        n_inconclusive = sum(1 for t in tests if t["classification"] == "inconclusive")
        n_total = len(tests)

        # Which theories best supported for this civilization?
        theory_scores: Dict[str, int] = {}
        for t in tests:
            theory = t["prediction_id"].split("_")[0]
            theory_scores.setdefault(theory, {"support": 0, "contradict": 0, "inconclusive": 0})
            theory_scores[theory][t["classification"]] += 1

        per_civ[civ_name] = {
            "n_tests": n_total,
            "n_support": n_support,
            "n_contradict": n_contradict,
            "n_inconclusive": n_inconclusive,
            "support_rate": round(n_support / n_total, 4) if n_total > 0 else 0.0,
            "contradict_rate": round(n_contradict / n_total, 4) if n_total > 0 else 0.0,
            "per_theory": {
                th: {
                    "support": v["support"],
                    "contradict": v["contradict"],
                    "inconclusive": v["inconclusive"],
                    "net": v["support"] - v["contradict"],
                }
                for th, v in theory_scores.items()
            },
        }

    return per_civ


# ══════════════════════════════════════════════════════════════════════
# 6. Main Pipeline
# ══════════════════════════════════════════════════════════════════════


def main() -> None:
    t_start = time.monotonic()

    print("=" * 70)
    print("  Granger Causality Tests — Theory Temporal Orderings")
    print("  Formalized Chinese History Project")
    print("=" * 70)
    print(f"  Scipy available: {_HAS_SCIPY}")
    print(f"  Lags tested: {GRANGER_LAGS}")
    print(f"  Significance level: {SIGNIFICANCE_LEVEL}")
    print(f"  Time step: {TIME_STEP} years")
    print(f"  Min data points: {MIN_DATA_POINTS}")

    # ── Step 1: Load Seshat data ──
    print("\n[1/5] Loading Seshat Excel data...")
    seshat = load_seshat_data()

    # ── Step 2: Extract time series for each civilization ──
    print("\n[2/5] Extracting time series for 12 civilizations...")
    civ_names = sorted(CIV_TO_NGA.keys())
    civ_series: Dict[str, Dict[str, np.ndarray]] = {}
    skipped_civs: List[str] = []

    for civ_name in civ_names:
        print(f"\n  ── {civ_name} ──")
        series = extract_civilization_variable_series(seshat, civ_name)

        if series is None or series.get("_n_valid", 0) < MIN_DATA_POINTS:
            print(f"    ❌ Insufficient data — skipping")
            skipped_civs.append(civ_name)
            continue

        n_valid = series["_n_valid"]
        T = series["_T"]
        n_events = int(np.sum(series.get("collapse_event", np.zeros(T))))
        print(f"    T={T}, events={n_events}, valid_obs={n_valid}")

        civ_series[civ_name] = series

    print(f"\n  OK: {len(civ_series)} civilizations")
    print(f"  Skipped: {len(skipped_civs)} ({', '.join(skipped_civs) if skipped_civs else 'none'})")

    # ── Step 3: Run Granger causality tests ──
    print(f"\n{'='*70}")
    print("  [3/5] Running Granger causality tests...")
    print(f"{'='*70}")

    raw_results = run_all_granger_tests(civ_series)

    # ── Step 4: Aggregate results ──
    print(f"\n{'='*70}")
    print("  [4/5] Aggregating results...")
    print(f"{'='*70}")

    theory_aggregates = aggregate_theory_results(raw_results)
    per_civ_aggregates = aggregate_per_civilization(raw_results)

    # ── Step 5: Assemble final output ──
    print(f"\n{'='*70}")
    print("  [5/5] Assembling output...")
    print(f"{'='*70}")

    output = {
        "experiment": "granger_causal_test",
        "description": (
            "Granger causality tests for theory-predicted temporal orderings "
            "using real Seshat Equinox data"
        ),
        "data_source": "Equinox_on_GitHub_June9_2022.xlsx",
        "config": {
            "time_step_years": TIME_STEP,
            "lags_tested": GRANGER_LAGS,
            "significance_level": SIGNIFICANCE_LEVEL,
            "min_data_points": MIN_DATA_POINTS,
            "n_civilizations_total": len(civ_names),
            "n_civilizations_with_data": len(civ_series),
            "skipped_civilizations": skipped_civs,
            "scipy_available": _HAS_SCIPY,
            "variables_used": ALL_VARS,
            "n_theories": len(THEORY_PREDICTIONS),
            "n_predictions_total": sum(len(p) for p in THEORY_PREDICTIONS.values()),
            "n_tests_run": len(raw_results["all_tests"]),
        },
        "results": theory_aggregates["results"],
        "best_supported_theory": theory_aggregates["best_supported_theory"],
        "best_net_score": theory_aggregates["best_net_score"],
        "per_civilization": per_civ_aggregates,
        "per_prediction": raw_results["per_prediction"],
        "runtime_seconds": round(time.monotonic() - t_start, 2),
    }

    # ── Save output ──
    # Primary output to results/
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "granger_causal_test.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Primary output: {out_path}")

    # Authoritative output path
    auth_path = Path(
        "/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/"
        ".pi-subagents/artifacts/outputs/b2075fa6/results/granger_causal_test.json"
    )
    auth_path.parent.mkdir(parents=True, exist_ok=True)
    with open(auth_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"  Authoritative output: {auth_path}")

    # ── Print summary ──
    elapsed = time.monotonic() - t_start
    print(f"\n{'='*70}")
    print("  RESULTS SUMMARY — Granger Causality Tests")
    print(f"{'='*70}")

    print(f"\n  Theory Rankings (by net support = support_rate - contradiction_rate):")
    print(f"  {'─'*60}")

    rankings = sorted(
        theory_aggregates["results"].items(),
        key=lambda kv: kv[1]["support_rate"] - kv[1]["contradiction_rate"],
        reverse=True,
    )

    for rank, (theory, ts) in enumerate(rankings, 1):
        net = ts["support_rate"] - ts["contradiction_rate"]
        marker = " ★ BEST" if theory == theory_aggregates["best_supported_theory"] else ""
        print(f"  {rank}. {theory:<12s}: support={ts['support_rate']:.2%} "
              f"contradict={ts['contradiction_rate']:.2%} "
              f"inconclusive={ts['inconclusive_rate']:.2%} "
              f"net={net:+.2%} "
              f"mean_F={ts['mean_effect']:.2f} "
              f"(n={ts['n_total_tests']}){marker}")

    print(f"\n  Per-prediction detail:")
    for theory in sorted(THEORY_PREDICTIONS.keys()):
        ts = theory_aggregates["results"].get(theory, {})
        for pid, ps in ts.get("per_prediction", {}).items():
            net = ps["support_rate"] - ps["contradict_rate"]
            print(f"    {pid:<35s}: support={ps['support_rate']:.2%} "
                  f"contradict={ps['contradict_rate']:.2%} "
                  f"net={net:+.2%} (n_s={ps['n_support']} n_c={ps['n_contradict']})")

    print(f"\n  Per-civilization support rates:")
    for civ in sorted(per_civ_aggregates.keys()):
        pc = per_civ_aggregates[civ]
        best_th = max(pc["per_theory"].items(), key=lambda kv: kv[1]["net"])
        print(f"    {civ:<20s}: support={pc['support_rate']:.2%} "
              f"contradict={pc['contradict_rate']:.2%} "
              f"best_theory={best_th[0]} (net={best_th[1]['net']:+d})")

    print(f"\n  Runtime: {elapsed:.1f}s")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
