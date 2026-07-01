"""
Civilization SSM — Full Cross-Cultural Analysis (Both Models)
===============================================================
Two models on 8 civilizations:
  A: Generic Jin SSM (2D: I, D + learned W)
  B: Turchin Cliodynamics SSM (2D: F=EliteOverproduction, P=FiscalHealth)

Data: Equinox2020 Seshat Global History Databank

Usage:
  ssh to server -> python3 civilization_ssm_full.py
"""

import json, time
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness

# ──────────────────────────────────────────────
# 1. Load Seshat Data
# ──────────────────────────────────────────────

CIVS = {
    "Rome":                    {"ngas": ["Latium"],                   "start": -753,  "end": 1453},
    "China_YellowRiver":       {"ngas": ["Middle Yellow River Valley"],"start": -2000, "end": 1911},
    "China_South":             {"ngas": ["Southern China Hills"],     "start": -500,  "end": 1911},
    "Mesopotamia":             {"ngas": ["Southern Mesopotamia"],     "start": -3000, "end": 1900},
    "India_Deccan":            {"ngas": ["Deccan"],                   "start": -500,  "end": 1800},
    "CentralAsia_Steppe":      {"ngas": ["Orkhon Valley", "Sogdiana"],"start": -500,  "end": 1500},
    "Japan":                   {"ngas": ["Kansai"],                   "start": -500,  "end": 1868},
    "Mesoamerica":             {"ngas": ["Basin of Mexico", "Valley of Oaxaca"], "start": -2000, "end": 1521},
}

def load_data(path="Equinox_on_GitHub_June9_2022.xlsx"):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    # Polities
    ws_p = wb["Polities"]
    h_p = [c.value for c in next(ws_p.iter_rows(min_row=1, max_row=1))]
    polities = {d["PolID"]: d for d in (dict(zip(h_p, r)) for r in ws_p.iter_rows(min_row=2, values_only=True) if r[0])}
    # Time Series
    ws_t = wb["TSDat123"]
    h_t = [c.value for c in next(ws_t.iter_rows(min_row=1, max_row=1))]
    ts_list = [dict(zip(h_t, r)) for r in ws_t.iter_rows(min_row=2, values_only=True)]
    return polities, ts_list

def build_ts_for_civ(civ_name, polities, ts_list):
    cfg = CIVS[civ_name]
    # Get polity IDs for this civilization's NGAs
    civ_polids = set()
    for pid, p in polities.items():
        if p and p.get("NGA") in cfg["ngas"]:
            civ_polids.add(pid)
    # Filter TS records
    polpop, polterr, admlev = [], [], []
    for rec in ts_list:
        if rec.get("PolID") not in civ_polids: continue
        t = rec.get("Time")
        if t is None: continue
        t = float(t)
        if t < cfg["start"] or t > cfg["end"]: continue
        for v in ["PolPop", "PolTerr", "AdmLev"]:
            val = rec.get(v)
            if val is not None and float(val) != -999:
                if v == "PolPop": polpop.append((t, float(val)))
                elif v == "PolTerr": polterr.append((t, float(val)))
                elif v == "AdmLev": admlev.append((t, float(val)))
    return {"polpop": polpop, "polterr": polterr, "admlev": admlev}

def build_obs(civ_ts, time_grid):
    """Build K-channel observation from available variables."""
    T = len(time_grid)
    years = np.array(time_grid)
    # Channel 0: PolPop (log scale)
    # Channel 1: PolTerr (log scale) 
    # Channel 2: AdmLev (hierarchy depth)
    ch_data = {k: np.full(T, np.nan) for k in ["pop", "terr", "hier"]}
    
    for (t_list, var, ch) in [(civ_ts["polpop"], "PolPop", "pop"),
                               (civ_ts["polterr"], "PolTerr", "terr"),
                               (civ_ts["admlev"], "AdmLev", "hier")]:
        for t, val in t_list:
            idx = np.argmin(np.abs(years - t))
            if 0 <= idx < T:
                if ch == "pop" or ch == "terr":
                    ch_data[ch][idx] = np.log(val + 1) if val > 0 else 0
                else:
                    ch_data[ch][idx] = val
    
    # Interpolate
    Y = np.zeros((3, T))
    for i, ch in enumerate(["pop", "terr", "hier"]):
        vals = ch_data[ch]
        valid = ~np.isnan(vals)
        if valid.sum() < 3:
            Y[i] = 0
        else:
            Y[i] = np.interp(np.arange(T), np.where(valid)[0], vals[valid])
            # Normalize
            if np.std(Y[i]) > 1e-8:
                Y[i] = (Y[i] - np.mean(Y[i])) / np.std(Y[i])
    return Y, years


# ──────────────────────────────────────────────
# 2. Model A: Generic Jin SSM
# ──────────────────────────────────────────────

def sim_jin(g, r, T):
    I, D = [0.9], [0.1]
    for t in range(1, T):
        rep = 1.0 if t == T//2 else 0.0
        I.append(I[-1]*(1.0-g*D[-1]))
        D.append(D[-1]+0.01*(1.0-I[-2])-r*rep*D[-1])
    return np.stack([np.array(I), np.array(D)])

def fit_jin(Y):
    K, T = Y.shape
    best_mse = float('inf')
    best = {}
    for g in np.linspace(0.0002, 0.015, 50):
        for r in np.linspace(0.02, 0.98, 50):
            Z = sim_jin(g, r, T)
            ZZT = Z @ Z.T
            if np.linalg.cond(ZZT) > 1e8: continue
            W = Y @ Z.T @ np.linalg.inv(ZZT)
            mse = np.mean((Y - W @ Z)**2)
            if mse < best_mse:
                best_mse, best["g"], best["r"] = mse, g, r
    best["mse"] = best_mse
    return best


# ──────────────────────────────────────────────
# 3. Model B: Turchin Cliodynamics SSM
# ──────────────────────────────────────────────
# EliteOverproduction(E) accumulates when population↑ exceeds elite positions↑
# FiscalHealth(F) declines when elite competition↑ exceeds tax base
# Observable: conflict intensity, state breakdown probability

def sim_turchin(alpha, beta, T):
    """Turchin secular cycle model.
    E: elite overproduction (normalized)
    F: fiscal health (normalized)
    alpha: elite accumulation rate
    beta: fiscal decay rate
    """
    E, F = [0.1], [0.9]
    for t in range(1, T):
        crisis = 1.0 if t == T//2 else 0.0
        # Elite overproduction increases when fiscal health is good
        E.append(E[-1] + alpha * (1.0 - E[-1]) - crisis * E[-1])
        # Fiscal health declines with elite overproduction
        F.append(F[-1] - beta * E[-1] * F[-1] + crisis * (1.0 - F[-1]))
    return np.stack([np.array(E), np.array(F)])

def fit_turchin(Y):
    K, T = Y.shape
    best_mse = float('inf')
    best = {}
    for a in np.linspace(0.001, 0.05, 40):
        for b in np.linspace(0.001, 0.05, 40):
            Z = sim_turchin(a, b, T)
            ZZT = Z @ Z.T
            if np.linalg.cond(ZZT) > 1e8: continue
            W = Y @ Z.T @ np.linalg.inv(ZZT)
            mse = np.mean((Y - W @ Z)**2)
            if mse < best_mse:
                best_mse, best["a"], best["b"] = mse, a, b
    best["mse"] = best_mse
    return best


# ──────────────────────────────────────────────
# 4. Main
# ──────────────────────────────────────────────

def main():
    print("Civilization SSM — Full Cross-Cultural Analysis")
    print("=" * 60)
    print(f"Models: Jin (ultrastable) vs Turchin (cliodynamics)")
    print(f"Data:   Seshat Equinox2020")
    print(f"Time:   {time.strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)
    
    t0 = time.monotonic()
    
    # Load
    print("\nLoading Seshat data...")
    polities, ts_list = load_data()
    print(f"  {len(polities)} polities, {len(ts_list)} TS records")
    
    results = {}
    for civ_name in CIVS:
        cfg = CIVS[civ_name]
        print(f"\n{'='*60}")
        print(f"{civ_name} ({cfg['start']}–{cfg['end']})")
        print(f"{'='*60}")
        
        # Build time series
        civ_ts = build_ts_for_civ(civ_name, polities, ts_list)
        n_records = sum(len(v) for v in civ_ts.values())
        print(f"  Records: {n_records}")
        
        if n_records < 10:
            print("  ❌ Too few records, skipping")
            continue
        
        # Build observation
        time_grid = list(range(cfg["start"], cfg["end"] + 1, 25))
        Y, years = build_obs(civ_ts, time_grid)
        print(f"  Obs matrix: {Y.shape} ({np.sum(~np.isnan(Y))} values)")
        
        # Model A: Jin
        t1 = time.monotonic()
        r_jin = fit_jin(Y)
        dt_jin = time.monotonic() - t1
        print(f"  Jin:   γ={r_jin['g']:.5f} ρ={r_jin['r']:.3f} MSE={r_jin['mse']:.4f} [{dt_jin:.0f}s]")
        
        # Model B: Turchin
        t1 = time.monotonic()
        r_tur = fit_turchin(Y)
        dt_tur = time.monotonic() - t1
        print(f"  Turchin α={r_tur['a']:.5f} β={r_tur['b']:.3f} MSE={r_tur['mse']:.4f} [{dt_tur:.0f}s]")
        
        # Model comparison
        delta = r_tur["mse"] - r_jin["mse"]
        winner = "Jin" if delta > 0 else "Turchin" if delta < 0 else "tie"
        print(f"  ΔMSE: {delta:.4f} → Winner: {winner}")
        
        results[civ_name] = {
            "timespan": [cfg["start"], cfg["end"]],
            "n_records": n_records,
            "n_ngas": len(cfg["ngas"]),
            "jin": {"gamma": r_jin["g"], "rho": r_jin["r"], "mse": r_jin["mse"]},
            "turchin": {"alpha": r_tur["a"], "beta": r_tur["b"], "mse": r_tur["mse"]},
            "winner": winner,
            "delta_mse": round(delta, 4),
        }
    
    # Summary
    dt = time.monotonic() - t0
    print(f"\n{'='*70}")
    print(f"  CROSS-CIVILIZATION MODEL COMPARISON")
    print(f"{'='*70}")
    print(f"  {'Civilization':<25} {'Jin γ':>8} {'Jin ρ':>7} {'Jin MSE':>9} "
          f"{'Tur MSE':>9} {'ΔMSE':>8} {'Winner':>10}")
    print(f"  {'-'*25} {'-'*8} {'-'*7} {'-'*9} {'-'*9} {'-'*8} {'-'*10}")
    for civ, r in sorted(results.items(), key=lambda x: x[1].get("jin", {}).get("mse", 99)):
        jin = r.get("jin", {})
        tur = r.get("turchin", {})
        jm = jin.get("mse", 0)
        tm = tur.get("mse", 0)
        print(f"  {civ:<25} {jin.get('gamma',0):>8.5f} {jin.get('rho',0):>7.3f} "
              f"{jm:>9.4f} {tm:>9.4f} {r.get('delta_mse',0):>+8.4f} {r.get('winner','?'):>10}")
    
    print(f"\n  Total time: {dt:.0f}s")
    
    # Save
    out = Path("/root/fch_results/civilization_ssm_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"results": results, "time_s": round(dt, 1)}, f, indent=2)
    print(f"\n  → {out}")

if __name__ == "__main__":
    main()
