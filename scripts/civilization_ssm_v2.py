"""
Civilization SSM v2 — High-Res Grid + Full Variable Set
==========================================================
8 observation channels, two-stage grid refinement.
Jin vs Turchin on all Seshat civilizations.

Channels:
  0: Scale (PolPop, PolTerr, CapPop) — state size
  1: Hierarchy (AdmLev, SettlHier, MilLev, ReligLev) — complexity
  2: Bureaucracy (ProfOfficer, ProfSoldier, ProfPriest, FullTBur, ExamSyst, MeritProm) — admin
  3: Infrastructure (Road, Bridge, Port, Canal, Irrigation, WaterSuppl) — public goods
  4: Writing/Culture (Script, WRecord, History, Philosophy, SciLit, ReligLit) — literate culture
  5: Military Tech (Iron, Steel, CompBow, Sword, Chainmail, StandArmy) — military capacity
  6: Economy (Market, FoodStor, ForCoin, IndigCoin, PaperCurr) — economic complexity
  7: Conflict (ExternalW, InternalW, PopUprising, MilRevolt, SepRebellion) — instability

Usage:
  python3 civilization_ssm_v2.py
"""

import json, time, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness

# ── Civilization configs ──
CIVS = {
    "Rome":              {"ngas": ["Latium"],                          "start": -753, "end": 1453},
    "China_YellowRiver": {"ngas": ["Middle Yellow River Valley"],       "start": -2000,"end": 1911},
    "Mesopotamia":       {"ngas": ["Southern Mesopotamia"],            "start": -3000,"end": 1900},
    "India_Deccan":      {"ngas": ["Deccan"],                          "start": -500, "end": 1800},
    "CentralAsia":       {"ngas": ["Orkhon Valley", "Sogdiana"],       "start": -500, "end": 1500},
    "Japan":             {"ngas": ["Kansai"],                          "start": -500, "end": 1868},
    "Mesoamerica":       {"ngas": ["Basin of Mexico", "Valley of Oaxaca"], "start": -2000,"end": 1521},
}

# ── 8 channel definitions ──
CHANNELS = [
    ("Scale",        ["PolPop","PolTerr","CapPop"]),
    ("Hierarchy",    ["AdmLev","SettlHier","MilLev","ReligLev"]),
    ("Bureaucracy",  ["ProfOfficer","ProfSoldier","ProfPriest","FullTBur","ExamSyst","MeritProm"]),
    ("Infrastructure",["Road","Bridge","Port","Canal","Irrigation","WaterSuppl"]),
    ("Culture",      ["Script","WRecord","History","Philosophy","SciLit","ReligLit"]),
    ("MilTech",      ["Iron","Steel","CompBow","Sword","Chainmail","StandArmy"]),
    ("Economy",      ["Market","FoodStor","ForCoin","IndigCoin","PaperCurr"]),
    ("Conflict",     ["ExternalW","InternalW","PopUprising","MilRevolt","SepRebellion"]),
]

# ── Dynamics ──
def sim_jin(g, r, T):
    I = np.zeros(T); D = np.zeros(T)
    I[0]=0.9; D[0]=0.1
    for t in range(1,T):
        rep = 1.0 if t==T//2 else 0.0
        I[t]=I[t-1]*(1.0-g*D[t-1])
        D[t]=D[t-1]+0.01*(1.0-I[t-1])-r*rep*D[t-1]
    return np.stack([I,D])

def sim_turchin(a, b, T):
    E = np.zeros(T); F = np.zeros(T)
    E[0]=0.1; F[0]=0.9
    for t in range(1,T):
        crisis = 1.0 if t==T//2 else 0.0
        E[t]=E[t-1]+a*(1.0-E[t-1])-crisis*E[t-1]
        F[t]=F[t-1]-b*E[t-1]*F[t-1]+crisis*(1.0-F[t-1])
    return np.stack([E,F])

def fit_two_stage(Y, sim_fn, param_grids, T):
    """Two-stage grid refinement.
    
    Args:
        param_grids: list of [name, (min, max, n_coarse), (min, max, n_fine)]
        T: time steps
    """
    K = Y.shape[0]
    best = {}
    
    # Stage 1: coarse grid
    for cfg in param_grids:
        name, (cmin, cmax, cn), (fmin, fmax, fn) = cfg
        best_val = None
        best_mse = float('inf')
        
        for v in np.linspace(cmin, cmax, cn):
            params = {c[0]: (v if c[0]==name else best.get(c[0], (c[1][0]+c[1][1])/2)) 
                     for c in param_grids}
            Z = sim_fn(*[params[c[0]] for c in param_grids])
            ZZT = Z@Z.T
            if np.linalg.cond(ZZT) > 1e8: continue
            W = Y@Z.T@np.linalg.inv(ZZT)
            mse = np.mean((Y-W@Z)**2)
            if mse < best_mse:
                best_mse = mse
                best_val = v
        
        best[name] = best_val
    
    # Stage 2: fine grid around best
    for cfg in param_grids:
        name, (cmin, cmax, cn), (fmin, fmax, fn) = cfg
        best_val = best[name]
        span = max(abs(fmax-fmin), 0.001)
        lo = max(cmin, best_val - span/2)
        hi = min(cmax, best_val + span/2)
        best_mse = float('inf')
        
        for v in np.linspace(lo, hi, fn):
            params = {c[0]: (v if c[0]==name else best.get(c[0], (c[1][0]+c[1][1])/2))
                     for c in param_grids}
            Z = sim_fn(*[params[c[0]] for c in param_grids])
            ZZT = Z@Z.T
            if np.linalg.cond(ZZT) > 1e8: continue
            W = Y@Z.T@np.linalg.inv(ZZT)
            mse = np.mean((Y-W@Z)**2)
            if mse < best_mse:
                best_mse = mse
                best_val = v
        
        best[name] = best_val
    
    # Final MSE at best params
    params = [best[c[0]] for c in param_grids]
    Z = sim_fn(*params, T)
    W = Y@Z.T@np.linalg.inv(Z@Z.T+np.eye(2)*1e-8)
    mse = float(np.mean((Y-W@Z)**2))
    best["mse"] = mse
    
    return best

# ── Data loading ──
def load_data(path="Equinox_on_GitHub_June9_2022.xlsx"):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws_p = wb["Polities"]
    h_p = [c.value for c in next(ws_p.iter_rows(min_row=1, max_row=1))]
    polities = {}
    for row in ws_p.iter_rows(min_row=2, values_only=True):
        d = dict(zip(h_p, row))
        if d.get("PolID"): polities[d["PolID"]] = d
    
    ws_t = wb["TSDat123"]
    h_t = [c.value for c in next(ws_t.iter_rows(min_row=1, max_row=1))]
    ts_list = [dict(zip(h_t, r)) for r in ws_t.iter_rows(min_row=2, values_only=True)]
    return polities, ts_list, h_t

def build_obs_multi(civ_name, polities, ts_list, h_t, time_step=25):
    """Build K-channel observation (K=8) with improved variable aggregation."""
    cfg = CIVS[civ_name]
    civ_polids = {pid for pid,p in polities.items() if p.get("NGA") in cfg["ngas"]}
    
    time_grid = list(range(cfg["start"], cfg["end"]+1, time_step))
    T = len(time_grid)
    years = np.array(time_grid, dtype=float)
    K = len(CHANNELS)
    Y = np.full((K, T), np.nan)
    
    # Collect raw data
    raw = {ch_name: [[] for _ in range(T)] for ch_name, _ in CHANNELS}
    
    for rec in ts_list:
        if rec.get("PolID") not in civ_polids: continue
        t_raw = rec.get("Time")
        if t_raw is None: continue
        t = float(t_raw)
        if t < cfg["start"] or t > cfg["end"]: continue
        idx = np.argmin(np.abs(years - t))
        if not (0 <= idx < T): continue
        
        for ch_name, vars in CHANNELS:
            vals = []
            for var in vars:
                if var not in rec: continue
                v = rec[var]
                if v is not None:
                    try:
                        fv = float(v)
                        if fv != -999 and not np.isnan(fv):
                            vals.append(fv)
                    except: pass
            if vals:
                raw[ch_name][idx].extend(vals)
    
    # Aggregate per channel
    for k, (ch_name, vars) in enumerate(CHANNELS):
        vals = np.full(T, np.nan)
        for t in range(T):
            if raw[ch_name][t]:
                vals[t] = np.mean(raw[ch_name][t])
        
        # Interpolate
        valid = ~np.isnan(vals)
        if valid.sum() >= 3:
            vals = np.interp(np.arange(T), np.where(valid)[0], vals[valid])
            # Log scale for count variables
            if ch_name in ["Scale","Economy"]:
                vals = np.log(np.maximum(vals, 1))
            # Normalize
            if np.std(vals) > 1e-8:
                vals = (vals - np.mean(vals)) / np.std(vals)
        else:
            vals = np.zeros(T)
        
        Y[k] = vals
    
    return Y, years

# ── Main ──
def main():
    print("Civilization SSM v2 — 8 Channels + Two-Stage Grid")
    print("=" * 70)
    
    t0 = time.monotonic()
    
    # Load
    polities, ts_list, h_t = load_data()
    print(f"Data: {len(polities)} polities, {len(ts_list)} records")
    
    # Jin params: (γ, ρ)
    jin_grids = [
        ["g", (1e-6, 0.025, 50), (1e-6, 0.025, 100)],
        ["r", (0.001, 0.999, 50), (0.001, 0.999, 100)],
    ]
    
    # Turchin params: (α, β)
    tur_grids = [
        ["a", (1e-6, 0.08, 40), (1e-6, 0.08, 80)],
        ["b", (1e-6, 0.08, 40), (1e-6, 0.08, 80)],
    ]
    
    results = {}
    for civ_name in CIVS:
        cfg = CIVS[civ_name]
        print(f"\n{'='*70}")
        print(f"{civ_name} ({cfg['start']}–{cfg['end']}) — 8 channels")
        print(f"{'='*70}")
        
        Y, years = build_obs_multi(civ_name, polities, ts_list, h_t)
        n_valid = np.sum(~np.isnan(Y))
        print(f"  Obs: {Y.shape} ({n_valid} values)")
        
        if n_valid < 20:
            print("  ❌ Too little data"); continue
        
        T = Y.shape[1]
        # Jin
        t1 = time.monotonic()
        rj = fit_two_stage(Y, sim_jin, jin_grids, T)
        dt = time.monotonic() - t1
        print(f"  Jin:   γ={rj['g']:.6f} ρ={rj['r']:.4f} MSE={rj['mse']:.4f} [{dt:.0f}s]")
        
        # Turchin
        t1 = time.monotonic()
        rt = fit_two_stage(Y, sim_turchin, tur_grids, T)
        dt = time.monotonic() - t1
        print(f"  Turchin α={rt['a']:.6f} β={rt['b']:.4f} MSE={rt['mse']:.4f} [{dt:.0f}s]")
        
        delta = rt["mse"] - rj["mse"]
        winner = "Jin" if delta > 0 else "Turchin"
        print(f"  ΔMSE: {delta:.4f} → {winner}")
        
        results[civ_name] = {
            "jin": {"gamma": rj["g"], "rho": rj["r"], "mse": rj["mse"]},
            "turchin": {"alpha": rt["a"], "beta": rt["b"], "mse": rt["mse"]},
            "winner": winner, "delta_mse": round(delta, 4),
            "n_channels": 8, "n_valid": int(n_valid),
        }
    
    # Summary
    dt = time.monotonic() - t0
    print(f"\n{'='*70}")
    print(f"  CROSS-CIVILIZATION — 8-Channel, Two-Stage Grid")
    print(f"{'='*70}")
    print(f"  {'Civilization':<20} {'γ':>10} {'ρ':>8} {'Jin MSE':>9} "
          f"{'Tur MSE':>9} {'Δ':>8} {'Winner':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*9} {'-'*9} {'-'*8} {'-'*10}")
    for civ, r in sorted(results.items(), key=lambda x: x[1]["jin"]["mse"]):
        j, t = r["jin"], r["turchin"]
        print(f"  {civ:<20} {j['gamma']:>10.6f} {j['rho']:>8.4f} "
              f"{j['mse']:>9.4f} {t['mse']:>9.4f} {r['delta_mse']:>+8.4f} {r['winner']:>10}")
    print(f"\n  Time: {dt:.0f}s")
    
    out = Path("/root/fch_results/civilization_ssm_v2.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"results": results, "channels": [c[0] for c in CHANNELS], "time_s": round(dt,1)}, f, indent=2)
    print(f"\n  → {out}")

if __name__ == "__main__":
    main()
