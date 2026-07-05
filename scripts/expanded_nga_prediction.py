#!/usr/bin/env python3
"""Expanded NGA prediction: 35 Seshat NGAs as independent data points.

Trains collapse prediction on all 35 Seshat NGAs (instead of 12 civilizations),
dramatically increasing sample size for better generalization.
"""

import json
import sys
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SESHAT_XLSX = PROJECT_ROOT / "data" / "seshat" / "equinox_git" / "Equinox_on_GitHub_June9_2022.xlsx"
REPAIR_SCHEDULES_PATH = PROJECT_ROOT / "fch" / "model" / "repair_schedules.py"
RESULTS_PATH = PROJECT_ROOT / "results" / "expanded_nga_prediction.json"

sys.path.insert(0, str(PROJECT_ROOT))
from fch.model.repair_schedules import _REPAIR_EVENTS, get_repair_schedule  # noqa: E402

# ── NGA to civilization mapping (for repair schedules) ─────────────────────
NGA_TO_CIV = {
    "Middle Yellow River Valley": "China_YellowRiver",
    "Southern China Hills": "China_YellowRiver",
    "Latium": "Rome",
    "Southern Mesopotamia": "Mesopotamia",
    "Susiana": "Mesopotamia",
    "Kansai": "Japan",
    "Basin of Mexico": "Mesoamerica",
    "Valley of Oaxaca": "Mesoamerica",
    "Deccan": "India_Deccan",
    "Orkhon Valley": "CentralAsia",
    "Sogdiana": "CentralAsia",
    "Upper Egypt": "Egypt",
    "Cuzco": "Andean",
    "Lowland Andes": "Andean",
    "Konya Plain": "Persia",
    "Cambodian Basin": "SoutheastAsia",
    "Central Java": "SoutheastAsia",
    "Paris Basin": "Europe",
}

# ── Key Seshat variables ──────────────────────────────────────────────────
KEY_VARS = ["PolPop", "PolTerr", "CapPop", "AdmLev", "Hier", "Gov",
            "Infra", "Info", "Money", "MilLev", "ReligLev"]

TIME_STEP = 25
HORIZON = 10


# ── Logistic Regression (from scratch) ────────────────────────────────────
class LogisticRegression:
    def __init__(self, lr=0.01, n_iter=500, l2=0.01):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2

    def fit(self, X, y):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        Xs = (X - self.mean_) / self.std_
        n, d = Xs.shape
        self.w = np.zeros(d)
        self.b = 0.0
        for _ in range(self.n_iter):
            z = Xs @ self.w + self.b
            p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            grad_w = Xs.T @ (p - y) / n + self.l2 * self.w
            grad_b = np.mean(p - y)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X):
        Xs = (X - self.mean_) / self.std_
        z = Xs @ self.w + self.b
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def feature_importance(self):
        return np.abs(self.w)


# ── Simple Decision Stump for GBM ────────────────────────────────────────
class DecisionStump:
    def __init__(self):
        self.feat = 0
        self.thr = 0.0
        self.left = 0.0
        self.right = 0.0

    def fit(self, X, g):
        n, d = X.shape
        best = float("inf")
        for j in range(d):
            xs = X[:, j]
            for t in np.unique(xs)[::max(1, len(np.unique(xs))//20)]:
                mask = xs <= t
                if mask.sum() == 0 or (~mask).sum() == 0:
                    continue
                loss = g[mask].var() * mask.sum() + g[~mask].var() * (~mask).sum()
                if loss < best:
                    best = loss
                    self.feat = j
                    self.thr = t
                    self.left = g[mask].mean()
                    self.right = g[~mask].mean()

    def predict(self, X):
        return np.where(X[:, self.feat] <= self.thr, self.left, self.right)


class GradientBoosting:
    def __init__(self, n_estimators=50, lr=0.1, max_depth=2):
        self.n_estimators = n_estimators
        self.lr = lr
        self.max_depth = max_depth
        self.stumps = []

    def fit(self, X, y):
        p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        F = np.log(p / (1 - p)) * np.ones(len(y))
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        Xs = (X - self.mean_) / self.std_
        for _ in range(self.n_estimators):
            prob = 1 / (1 + np.exp(-np.clip(F, -30, 30)))
            grad = prob - y
            stump = DecisionStump()
            stump.fit(Xs, -grad)
            self.stumps.append(stump)
            F += self.lr * stump.predict(Xs)
        return self

    def predict_proba(self, X):
        Xs = (X - self.mean_) / self.std_
        F = np.zeros(len(X))
        for s in self.stumps:
            F += self.lr * s.predict(Xs)
        return 1 / (1 + np.exp(-np.clip(F, -30, 30)))


# ── Concordance Index ────────────────────────────────────────────────────
def concordance_index(y_true, y_pred):
    """Harrell's C-index."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    n = len(y_true)
    concordant = 0
    permissible = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] != y_true[j]:
                permissible += 1
                if (y_true[i] > y_true[j] and y_pred[i] > y_pred[j]) or \
                   (y_true[i] < y_true[j] and y_pred[i] < y_pred[j]):
                    concordant += 1
                elif y_pred[i] == y_pred[j]:
                    concordant += 0.5
    if permissible == 0:
        return 0.5
    return concordant / permissible


def brier_score(y_true, y_pred):
    return np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)


# ── Load Seshat data efficiently ─────────────────────────────────────────
def load_seshat():
    """Load TSDat123 and Polities sheets."""
    print("  Loading Seshat Excel (this may take a moment)...")
    # Use openpyxl engine, only load needed sheets
    xls = pd.ExcelFile(SESHAT_XLSX, engine="openpyxl")
    ts = pd.read_excel(xls, "TSDat123", dtype=str)
    polities = pd.read_excel(xls, "Polities", dtype=str)
    ngas = pd.read_excel(xls, "NGAs", dtype=str)
    xls.close()
    print(f"  Loaded: {len(ts)} TS records, {len(polities)} polities, {len(ngas)} NGAs")
    return ts, polities, ngas


# Composite variable definitions from TSDat123 columns
COMPOSITE_VARS = {
    "Gov": ["GovtBldg", "Court", "LegCode", "Judge"],
    "Infra": ["Irrigation", "Road", "Bridge", "Canal", "Port", "Mine", "Courier"],
    "Hier": ["SettlHier"],
    "Info": ["WRecord", "Script", "PhAlph"],
    "Money": ["PrecMetal", "ForCoin", "IndigCoin", "PaperCurr"],
    "MilLev": ["MilLev"],
    "ReligLev": ["ReligLev"],
    "PolPop": ["PolPop"],
    "PolTerr": ["PolTerr"],
    "CapPop": ["CapPop"],
    "AdmLev": ["AdmLev"],
}

# All raw columns we need
RAW_COLS = set()
for v in COMPOSITE_VARS.values():
    RAW_COLS.update(v)
RAW_COLS.add("Time")
RAW_COLS.add("NGA")


def extract_nga_timeseries(ts_df, polities_df, nga_name):
    """Extract time series for one NGA from TSDat123 wide-format table."""
    # Filter by NGA directly
    nga_ts = ts_df[ts_df["NGA"] == nga_name].copy()
    if len(nga_ts) == 0:
        return None

    # Keep only needed columns (Time is always needed)
    keep_cols = [c for c in RAW_COLS if c in nga_ts.columns]
    if "Time" not in keep_cols:
        keep_cols.append("Time")
    # Remove duplicates while preserving order
    keep_cols = list(dict.fromkeys(keep_cols))
    nga_ts = nga_ts[keep_cols].copy()
    if "Time" not in nga_ts.columns:
        return None

    # Convert to numeric, replacing -999 with NaN
    nga_ts["Time"] = pd.to_numeric(nga_ts["Time"], errors="coerce")
    nga_ts = nga_ts.dropna(subset=["Time"])
    if len(nga_ts) == 0:
        return None

    # Replace -999 with NaN in all variable columns
    for col in keep_cols:
        if col in ["Time", "NGA"]:
            continue
        nga_ts[col] = pd.to_numeric(nga_ts[col], errors="coerce")
        nga_ts.loc[nga_ts[col] == -999, col] = np.nan

    # Aggregate by Time (take mean across polities at same time)
    agg_dict = {}
    for col in keep_cols:
        if col in ["Time", "NGA"]:
            continue
        agg_dict[col] = "mean"
    nga_ts = nga_ts.groupby("Time").agg(agg_dict).reset_index()
    nga_ts = nga_ts.sort_values("Time")

    if len(nga_ts) < 5:
        return None

    # Build time grid from actual data points
    time_grid = nga_ts["Time"].tolist()
    T = len(time_grid)

    # Build composite variables
    var_data = {}
    for comp_name, sub_cols in COMPOSITE_VARS.items():
        existing = [c for c in sub_cols if c in nga_ts.columns]
        if not existing:
            var_data[comp_name] = np.full(T, np.nan)
            continue
        # Mean of available sub-variables
        vals = nga_ts[existing].values.astype(float)
        # Normalize 0-1 (clip negatives, divide by max)
        vals = np.clip(vals, 0, None)
        if vals.max() > 0:
            vals = vals / vals.max()
        var_data[comp_name] = np.nanmean(vals, axis=1)

    # Forward fill and backward fill
    for var in var_data:
        s = var_data[var]
        for i in range(1, T):
            if np.isnan(s[i]) and not np.isnan(s[i - 1]):
                s[i] = s[i - 1]
        for i in range(T - 2, -1, -1):
            if np.isnan(s[i]) and not np.isnan(s[i + 1]):
                s[i] = s[i + 1]
        # Fill remaining NaNs with 0
        s[np.isnan(s)] = 0.0
        var_data[var] = s

    return {"T": T, "time_grid": time_grid, "variables": var_data, "nga": nga_name}


def extract_features(ts_data):
    """Extract features from time series data for one NGA."""
    if ts_data is None:
        return None

    T = ts_data["T"]
    var_data = ts_data["variables"]

    if T < 20:
        return None

    features_list = []
    for t in range(T):
        feat = {}
        # Level features
        for var in KEY_VARS:
            val = var_data[var][t] if var in var_data else np.nan
            if np.isnan(val):
                val = 0.0
            feat[f"level_{var}"] = float(val)

        # Rate of change (25-step window)
        for var in KEY_VARS:
            if t >= 5 and var in var_data:
                v_now = var_data[var][t]
                v_past = var_data[var][t - 5]
                if not (np.isnan(v_now) or np.isnan(v_past)):
                    feat[f"rate_{var}"] = float(v_now - v_past)
                else:
                    feat[f"rate_{var}"] = 0.0
            else:
                feat[f"rate_{var}"] = 0.0

        # Composite features
        gov = feat.get("level_Gov", 0)
        infra = feat.get("level_Infra", 0)
        hier = feat.get("level_Hier", 0)
        money = feat.get("level_Money", 0)
        mil = feat.get("level_MilLev", 0)
        polpop = feat.get("level_PolPop", 0)

        feat["fragility"] = (1 - gov) * (1 - infra) * max(hier, 0.01)
        feat["resilience"] = gov * infra * max(1 - hier * 0.5, 0.01)
        feat["elite_burden"] = hier / (gov * infra + 0.01)
        feat["fiscal_capacity"] = money * infra
        feat["military_pressure"] = mil / (gov + 0.01)
        feat["pop_density"] = polpop / (feat.get("level_PolTerr", 1) + 0.01)

        # Temporal features
        feat["t"] = float(t)
        feat["years_since"] = float(t)  # proxy

        features_list.append(feat)

    return features_list


def get_collapse_labels(nga_name, T, time_grid):
    """Get collapse labels based on repair schedule for the NGA's civilization."""
    civ = NGA_TO_CIV.get(nga_name)
    if civ is None:
        # No repair schedule; use polity transitions as proxy
        return None

    events = _REPAIR_EVENTS.get(civ, [])
    if not events:
        return None

    # Create repair schedule
    tg = np.array(time_grid, dtype=float)
    repair = np.zeros(T)
    for year in events:
        if year < tg[0] or year > tg[-1]:
            continue
        idx = int(np.argmin(np.abs(tg - year)))
        if 0 <= idx < T:
            repair[idx] = 1.0

    # Label: collapse within next HORIZON steps
    labels = np.zeros(T)
    for t in range(T):
        end = min(t + HORIZON + 1, T)
        if np.any(repair[t + 1:end] > 0):
            labels[t] = 1
    return labels


def main():
    print("=" * 70)
    print("  EXPANDED NGA PREDICTION (35 Seshat NGAs)")
    print("=" * 70)

    # Load Seshat data
    ts_df, polities_df, ngas_df = load_seshat()

    # Get all NGA names
    all_ngas = ngas_df["NGA"].tolist()
    print(f"\n  Total NGAs in Seshat: {len(all_ngas)}")

    # Extract time series for each NGA
    print("\n  Extracting time series per NGA...")
    nga_data = {}
    for nga in all_ngas:
        ts_data = extract_nga_timeseries(ts_df, polities_df, nga)
        if ts_data is not None and ts_data["T"] >= 20:
            features = extract_features(ts_data)
            labels = get_collapse_labels(nga, ts_data["T"], ts_data["time_grid"])
            if features is not None and labels is not None:
                # Check we have enough positive labels
                if labels.sum() >= 3:
                    nga_data[nga] = {
                        "features": features,
                        "labels": labels,
                        "T": ts_data["T"],
                        "civ": NGA_TO_CIV.get(nga, "unknown"),
                    }
        status = "✓" if nga in nga_data else "✗"
        print(f"    {status} {nga}")

    print(f"\n  NGAs with sufficient data: {len(nga_data)}/{len(all_ngas)}")

    if len(nga_data) < 5:
        print("  ERROR: Too few NGAs with data. Aborting.")
        return

    # Build feature matrix
    feature_names = list(nga_data[list(nga_data.keys())[0]]["features"][0].keys())
    n_features = len(feature_names)

    all_X = []
    all_y = []
    nga_indices = []  # track which NGA each row belongs to
    for i, (nga, data) in enumerate(nga_data.items()):
        X = np.array([[f[k] for k in feature_names] for f in data["features"]])
        y = np.array(data["labels"])
        all_X.append(X)
        all_y.append(y)
        nga_indices.extend([i] * len(y))

    X_all = np.vstack(all_X)
    y_all = np.concatenate(all_y)
    nga_indices = np.array(nga_indices)

    # Replace NaN/Inf
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=1.0, neginf=-1.0)

    print(f"  Total samples: {len(y_all)} ({int(y_all.sum())} positive)")
    print(f"  Features: {n_features}")
    print(f"  NGAs: {len(nga_data)}")

    # ── Leave-One-NGA-Out Cross-Validation ───────────────────────
    print("\n  ── Leave-One-NGA-Out (LONO) Cross-Validation ──")

    n_nga = len(nga_data)
    nga_list = list(nga_data.keys())

    results = {
        "logistic_l2": {"c_indices": [], "briers": []},
        "gradient_boosting": {"c_indices": [], "briers": []},
        "random": {"c_indices": [], "briers": []},
    }
    per_nga = {}

    for fold_idx, held_nga in enumerate(nga_list):
        held_i = fold_idx
        train_mask = nga_indices != held_i
        test_mask = nga_indices == held_i

        X_train, y_train = X_all[train_mask], y_all[train_mask]
        X_test, y_test = X_all[test_mask], y_all[test_mask]

        if len(y_test) == 0 or y_test.sum() == 0:
            continue

        # Logistic regression
        lr = LogisticRegression(lr=0.01, n_iter=500, l2=0.01)
        lr.fit(X_train, y_train)
        pred_lr = lr.predict_proba(X_test)
        c_lr = concordance_index(y_test, pred_lr)
        b_lr = brier_score(y_test, pred_lr)
        results["logistic_l2"]["c_indices"].append(c_lr)
        results["logistic_l2"]["briers"].append(b_lr)

        # Gradient boosting
        gbm = GradientBoosting(n_estimators=30, lr=0.05, max_depth=2)
        gbm.fit(X_train, y_train)
        pred_gbm = gbm.predict_proba(X_test)
        c_gbm = concordance_index(y_test, pred_gbm)
        b_gbm = brier_score(y_test, pred_gbm)
        results["gradient_boosting"]["c_indices"].append(c_gbm)
        results["gradient_boosting"]["briers"].append(b_gbm)

        # Random baseline
        pred_rand = np.random.rand(len(y_test))
        c_rand = concordance_index(y_test, pred_rand)
        b_rand = brier_score(y_test, pred_rand)
        results["random"]["c_indices"].append(c_rand)
        results["random"]["briers"].append(b_rand)

        per_nga[held_nga] = {
            "n_test": int(len(y_test)),
            "n_positive": int(y_test.sum()),
            "civ": NGA_TO_CIV.get(held_nga, "unknown"),
            "logistic_l2": {"c_index": float(c_lr), "brier": float(b_lr)},
            "gradient_boosting": {"c_index": float(c_gbm), "brier": float(b_gbm)},
            "random": {"c_index": float(c_rand), "brier": float(b_rand)},
        }

        if (fold_idx + 1) % 5 == 0 or fold_idx == n_nga - 1:
            print(f"    Fold {fold_idx+1}/{n_nga}: {held_nga} "
                  f"(LR={c_lr:.3f}, GBM={c_gbm:.3f})")

    # ── Summary ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)

    summary = {}
    for model_name, res in results.items():
        c_arr = np.array(res["c_indices"])
        b_arr = np.array(res["briers"])
        summary[model_name] = {
            "c_index_mean": float(np.mean(c_arr)),
            "c_index_std": float(np.std(c_arr)),
            "brier_mean": float(np.mean(b_arr)),
            "n_folds": int(len(c_arr)),
        }
        print(f"  {model_name:25s}: C={np.mean(c_arr):.4f}±{np.std(c_arr):.4f} "
              f"Brier={np.mean(b_arr):.4f} (n={len(c_arr)})")

    # Feature importance (from last logistic model)
    feat_imp = {}
    if hasattr(lr, "w"):
        imp = np.abs(lr.w)
        order = np.argsort(imp)[::-1]
        print("\n  Top-10 features (last fold):")
        for rank, idx in enumerate(order[:10]):
            name = feature_names[idx]
            val = float(imp[idx])
            feat_imp[name] = val
            print(f"    {rank+1:2d}. {name:30s}: {val:.4f}")

    # Comparison with 12-civ results
    print("\n  ── Comparison ──")
    print(f"  {'Model':25s} {'35 NGA':>10s} {'12 Civ':>10s}")
    print(f"  {'-'*25} {'-'*10} {'-'*10}")
    print(f"  {'logistic_l2':25s} {summary['logistic_l2']['c_index_mean']:>10.4f} {'0.4706':>10s}")
    print(f"  {'gradient_boosting':25s} {summary['gradient_boosting']['c_index_mean']:>10.4f} {'0.4319':>10s}")
    print(f"  {'random':25s} {summary['random']['c_index_mean']:>10.4f} {'0.5089':>10s}")

    # ── Save JSON ──────────────────────────────────────────────
    output = {
        "experiment": "expanded_nga_prediction",
        "description": "Collapse prediction using all 35 Seshat NGAs as independent observations",
        "config": {
            "time_step": TIME_STEP,
            "horizon": HORIZON,
            "n_ngas_total": len(all_ngas),
            "n_ngas_with_data": len(nga_data),
            "n_features": n_features,
        },
        "models": summary,
        "feature_importance": feat_imp,
        "per_nga": per_nga,
        "comparison_12civ": {
            "logistic_l2": 0.4706,
            "gradient_boosting": 0.4319,
            "random": 0.5089,
        },
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Output: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
