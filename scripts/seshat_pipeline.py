"""
Seshat → SSM Pipeline
======================
Extract Seshat Global History Databank time series for multiple civilizations,
map to SSM observation channels, fit generic 2D SSM.

Civilizations:
  - Rome (Latium → Roman Kingdom → Republic → Empire → Byzantine)
  - China (multiple polities)
  - Islamic Caliphates
  - Mesoamerica (comparison)

Variable mapping:
  Integration(I) proxy: PolPop, PolTerr, AdmLev, Gov, Infra
  Disorg Force(D) proxy: MilTech, SPC, Warfare intensity
  Channel obs: multiple scaled variables → SSM observation vector

Usage:
  python scripts/seshat_pipeline.py
  python scripts/seshat_pipeline.py --quick
"""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness

# ──────────────────────────────────────────────
# 1. Load Seshat Data
# ──────────────────────────────────────────────

def load_seshat(data_dir="data/seshat/equinox_git"):
    """Load key sheets from Equinox2020 Excel."""
    import openpyxl
    
    xl_path = Path(data_dir) / "Equinox_on_GitHub_June9_2022.xlsx"
    if not xl_path.exists():
        print(f"File not found: {xl_path}")
        return None
    
    wb = openpyxl.load_workbook(xl_path, read_only=True, data_only=True)
    
    # Load key sheets into dict of DataFrames
    sheets = {}
    for name in ["TSDat123", "AggrSCWarAgriRelig", "ImpSCDat", 
                  "SPC_MilTech", "Polities", "Variables"]:
        if name in wb.sheetnames:
            ws = wb[name]
            rows = []
            headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
            for row in ws.iter_rows(min_row=2, values_only=True):
                rows.append(row)
            sheets[name] = pd.DataFrame(rows, columns=headers)
            print(f"  {name}: {len(sheets[name])} rows, {len(headers)} cols")
    
    return sheets


# ──────────────────────────────────────────────
# 2. Extract Civilization Time Series
# ──────────────────────────────────────────────

CIVILIZATIONS = {
    "Rome": {
        "ngas": ["Latium"],
        "start": -753,
        "end": 1453,
        "desc": "Rome: Kingdom → Republic → Empire → Byzantine"
    },
    "China (Yellow River)": {
        "ngas": ["Middle Yellow River Valley"],
        "start": -2000,
        "end": 1911,
        "desc": "China: Shang → Zhou → Qin → Han → Tang → Song → Ming → Qing"
    },
    "China (South)": {
        "ngas": ["Southern China Hills"],
        "start": -500,
        "end": 1911,
        "desc": "Southern China"
    },
    "Mesopotamia/Islam": {
        "ngas": ["Southern Mesopotamia", "Susiana"],
        "start": -3000,
        "end": 1900,
        "desc": "Mesopotamia: Sumer → Babylon → Abbasid → Ottoman"
    },
    "India (Deccan)": {
        "ngas": ["Deccan"],
        "start": -500,
        "end": 1800,
        "desc": "South Indian polities"
    },
    "Central Asia (Steppe)": {
        "ngas": ["Orkhon Valley", "Sogdiana"],
        "start": -500,
        "end": 1500,
        "desc": "Steppe: Xiongnu → Turk → Mongol"
    },
    "Japan": {
        "ngas": ["Kansai"],
        "start": -500,
        "end": 1868,
        "desc": "Japan: Yamato → Heian → Shogunate"
    },
    "Mesoamerica": {
        "ngas": ["Basin of Mexico", "Valley of Oaxaca"],
        "start": -2000,
        "end": 1521,
        "desc": "Olmec → Teotihuacan → Aztec"
    },
}


def extract_ts(sheets, civ_name, civ_config):
    """Extract time series for one civilization."""
    ts = sheets.get("TSDat123")
    polities = sheets.get("Polities")
    
    if ts is None or polities is None:
        return None
    
    # Get polities matching NGAs
    ngas = civ_config["ngas"]
    civ_polities = polities[polities["NGA"].isin(ngas)]
    
    print(f"\n  {civ_name}: {len(civ_polities)} polities in {len(ngas)} NGAs")
    
    # Filter time series to these polities
    civ_ts = ts[ts["PolID"].isin(civ_polities["PolID"])]
    print(f"  Time series records: {len(civ_ts)}")
    
    if len(civ_ts) == 0:
        return None
    
    # Key variables for our SSM
    key_vars = ["PolPop", "PolTerr", "CapPop", "AdmLev", "Hier",
                 "Gov", "Infra", "Info", "Money", "MilLev", "ReligLev"]
    available = [v for v in key_vars if v in civ_ts.columns]
    print(f"  Available variables: {available}")
    
    return {
        "polities": civ_polities,
        "ts": civ_ts,
        "available_vars": available,
    }


# ──────────────────────────────────────────────
# 3. Build Multi-Channel Observation Matrix
# ──────────────────────────────────────────────

def build_observation_matrix(civ_data, time_grid, smooth=True):
    """Build K×T observation matrix from Seshat variables.
    
    Channels (K):
      0: Integration → PolPop, PolTerr, AdmLev, Gov (averaged)
      1: Social Complexity → Hier, Infra, Info, Money (averaged)
      2: Military/Conflict → MilLev, MilTech (if available)
      3: Scale → CapPop (capital population)
    
    Returns (K, T) numpy array, years array, channel names.
    """
    ts = civ_data["ts"]
    avail = civ_data["available_vars"]
    
    T = len(time_grid)
    K = 4
    Y = np.full((K, T), np.nan)
    years = np.array(time_grid, dtype=float)
    
    # For each channel, average available variables
    channel_vars = [
        [v for v in ["PolPop", "PolTerr", "AdmLev", "Gov"] if v in avail],
        [v for v in ["Hier", "Infra", "Info", "Money"] if v in avail],
        [v for v in ["MilLev", "MilTech"] if v in avail],
        [v for v in ["CapPop"] if v in avail],
    ]
    channel_names = ["Integration", "Complexity", "Military", "Capital"]
    
    for k, vars_k in enumerate(channel_vars):
        if not vars_k:
            continue
        values = np.zeros(T)
        count = np.zeros(T)
        
        for var in vars_k:
            if var not in ts.columns:
                continue
            # Get all records for this variable
            var_data = ts[ts[var].notna() & (ts[var] != -999)]
            if len(var_data) == 0:
                continue
            
            for _, row in var_data.iterrows():
                t_from = float(row.get("Time", 0))
                val = float(row[var])
                # Find nearest time grid point
                t_idx = np.argmin(np.abs(years - t_from))
                if 0 <= t_idx < T:
                    if not np.isnan(val) and val != -999:
                        values[t_idx] += val
                        count[t_idx] += 1
        
        # Average
        mask = count > 0
        values[mask] /= count[mask]
        
        # Interpolate gaps
        valid = np.where(mask)[0]
        if len(valid) > 1:
            values = np.interp(np.arange(T), valid, values[valid])
        
        # Normalize
        if np.nanstd(values) > 1e-8:
            values = (values - np.nanmean(values)) / np.nanstd(values)
        
        Y[k] = values
    
    return Y, years, channel_names


# ──────────────────────────────────────────────
# 4. Generic SSM Fitting
# ──────────────────────────────────────────────

def simulate_jin(g, r, T):
    """Jin dynamics."""
    I, D = np.array([0.9]), np.array([0.1])
    for t in range(1, T):
        repair = 1.0 if t == T // 2 else 0.0
        I = np.append(I, I[-1] * (1.0 - g * D[-1]))
        D = np.append(D, D[-1] + 0.01 * (1.0 - I[-2]) - r * repair * D[-1])
    return np.stack([I, D])  # (2, T)


def fit_ssm(Y_obs, n_g=50, n_r=50):
    """Fit generic 2D SSM with learned W matrix.
    
    Returns best-fit parameters and fit quality.
    """
    K, T = Y_obs.shape
    
    # Check for too much missing data
    valid_cols = ~np.isnan(Y_obs).all(axis=0)
    if valid_cols.sum() < 10:
        return None
    
    # Interpolate NaN
    Y = Y_obs.copy()
    for k in range(K):
        valid = ~np.isnan(Y[k])
        if valid.sum() > 2:
            Y[k] = np.interp(np.arange(T), np.where(valid)[0], Y[k, valid])
        else:
            Y[k] = np.nan_to_num(Y[k], nan=0.0)
    
    best_mse = float('inf')
    best = {}
    
    g_grid = np.linspace(0.0002, 0.012, n_g)
    r_grid = np.linspace(0.05, 0.95, n_r)
    
    for g in g_grid:
        for r in r_grid:
            Z = simulate_jin(g, r, T)
            ZZT = Z @ Z.T
            if np.linalg.cond(ZZT) > 1e8:
                continue
            W_hat = Y @ Z.T @ np.linalg.inv(ZZT)
            Y_pred = W_hat @ Z
            mse = np.nanmean((Y - Y_pred) ** 2)
            if mse < best_mse:
                best_mse = mse
                best = {"gamma": g, "rho": r, "mse": mse}
    
    if not best:
        return None
    
    return best


# ──────────────────────────────────────────────
# 5. Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    
    print("Seshat → SSM Pipeline")
    print("=" * 60)
    
    # Load data
    print("\nLoading Seshat data...")
    sheets = load_seshat()
    if sheets is None:
        print("❌ Seshat data not found")
        return
    
    # Extract each civilization
    civs = [*CIVILIZATIONS.keys()] \
           if not args.quick else ["Rome", "China (Yellow River)"]
    
    all_results = {}
    for civ_name in civs:
        print(f"\n{'='*60}")
        print(f"Processing {civ_name}")
        print(f"{'='*60}")
        
        civ_data = extract_ts(sheets, civ_name, CIVILIZATIONS[civ_name])
        if civ_data is None or len(civ_data.get("ts", [])) == 0:
            print(f"  ❌ No data for {civ_name}")
            continue
        
        # Build time grid (100-year intervals)
        cfg = CIVILIZATIONS[civ_name]
        time_grid = list(range(cfg["start"], cfg["end"] + 1, 
                               50 if args.quick else 25))
        
        # Build observation matrix
        Y, years, ch_names = build_observation_matrix(civ_data, time_grid)
        n_valid = (~np.isnan(Y)).sum()
        print(f"  Observation matrix: {Y.shape} ({n_valid} non-NaN values)")
        
        if n_valid < 10:
            print(f"  ❌ Too little data")
            continue
        
        # Fit SSM
        n_g, n_r = (20, 20) if args.quick else (40, 40)
        result = fit_ssm(Y, n_g=n_g, n_r=n_r)
        
        if result:
            print(f"  γ={result['gamma']:.5f} ρ={result['rho']:.3f} MSE={result['mse']:.4f}")
            all_results[civ_name] = result
        else:
            print(f"  ❌ SSM fit failed")
    
    # Summary
    print(f"\n{'='*60}")
    print(f"  CROSS-CIVILIZATION SSM RESULTS")
    print(f"{'='*60}")
    print(f"  {'Civilization':<20} {'γ (decay)':>10} {'ρ (repair)':>10} {'MSE':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for civ, r in all_results.items():
        print(f"  {civ:<20} {r['gamma']:>10.5f} {r['rho']:>10.3f} {r['mse']:>10.4f}")
    
    if len(all_results) >= 2:
        # Compare civilizations
        print(f"\n  γ range: {min(r['gamma'] for r in all_results.values()):.5f} - "
              f"{max(r['gamma'] for r in all_results.values()):.5f}")
        print(f"  ρ range: {min(r['rho'] for r in all_results.values()):.3f} - "
              f"{max(r['rho'] for r in all_results.values()):.3f}")
        print(f"  MSE range: {min(r['mse'] for r in all_results.values()):.4f} - "
              f"{max(r['mse'] for r in all_results.values()):.4f}")
        
        # Interpretation
        print(f"\n  {'='*60}")
        print(f"  INTERPRETATION")
        print(f"{'='*60}")
        print(f"  Higher γ = faster decay = more 'brittle' society")
        print(f"  Higher ρ = stronger repair = more resilient")
        print(f"  Lower MSE = generic SSM fits better = more 'Jin-like'")
    
    # Save
    out = args.output or str(Path(__file__).parent.parent / "results" / "seshat_ssm_results.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  → {out}")


if __name__ == "__main__":
    main()
