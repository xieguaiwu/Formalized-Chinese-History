"""
E1-E7: All paper experiments.
Runs on server GPU via watchdog.
"""
import json, time, sys
from pathlib import Path
import numpy as np

OUT = Path("/root/fch_results")
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.monotonic()
SEP = "=" * 70

# ── Import local modules ──
sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness
from fch.model.repair_schedules import get_repair_schedule

# ═══════════════════════════════════════════
# E1: FIM analysis (already done, verify)
# ═══════════════════════════════════════════
def e1_fim():
    print(f"\n{SEP}\nE1: FIM Analysis\n{SEP}")
    try:
        with open("/root/fch_results/fim_analysis.json") as f:
            d = json.load(f)
        k1 = d["K1_single_channel"]["summary"]
        k2 = d["K2_two_channel"]["summary"]
        print(f"  K=1: cond_mean={k1['30']['cond_mean']:.0f} (T=30) ... {k1['500']['cond_mean']:.0f} (T=500)")
        print(f"  K=2: cond_mean={k2['30']['cond_mean']:.0f} (T=30) ... {k2['500']['cond_mean']:.0f} (T=500)")
        print(f"  K=2/K=1 ratio at T=500: {k2['500']['cond_mean']/k1['500']['cond_mean']:.2f}")
        return {"status": "exists", "k1_cond": k1['500']['cond_mean'], "k2_cond": k2['500']['cond_mean']}
    except Exception as e:
        print(f"  FIM not found, running...")
        return {"status": "missing", "error": str(e)}

# ═══════════════════════════════════════════
# E2: K=2 bakeoff (minimum channel boundary)
# ═══════════════════════════════════════════
def e2_k2_bakeoff(T=80, noise=0.02, seeds=20):
    print(f"\n{SEP}\nE2: K=2 Bakeoff\n{SEP}")
    
    W_MAT = {k: np.array(v) for k, v in {
        "jin":[[0.8,0.2],[0.6,0.4]], "acemoglu":[[0.9,0.1],[0.5,0.5]],
        "khaldun":[[0.7,0.3],[0.85,0.15]], "turchin":[[0.6,0.4],[0.7,0.3]],
        "beer":[[0.5,0.5],[0.65,0.35]], "olson":[[0.3,0.7],[0.45,0.55]],
    }.items()}
    names = list(W_MAT.keys())
    TRUE_P = {"jin":(0.003,0.70),"acemoglu":(0.004,0.60),"khaldun":(0.005,0.65),
              "turchin":(0.0035,0.75),"beer":(0.006,0.55),"olson":(0.004,0.50)}
    
    correct = 0; total = 0; conf = {n:{m:0 for m in names} for n in names}
    
    for seed in range(seeds):
        for tn in names:
            g,r = TRUE_P[tn]
            Z = sim_jin(g,r,T)
            Wt = W_MAT[tn]
            np.random.seed(seed + hash(tn)%10000)
            Y = Wt @ Z + np.random.normal(0, noise, (2,T))
            
            best = None; bm = float("inf")
            for cn in names:
                Wc = W_MAT[cn]
                for g2 in np.linspace(0.0002,0.012,30):
                    for r2 in np.linspace(0.05,0.95,30):
                        Zc = sim_jin(g2,r2,T)
                        m = np.mean((Y - Wc @ Zc)**2)
                        if m < bm: bm,best = m,cn
            conf[tn][best] += 1
            if best == tn: correct += 1
            total += 1
    
    wr = correct/total
    print(f"  K=2 win rate: {correct}/{total} = {wr:.1%}")
    r = {"win_rate":round(wr,4),"correct":correct,"total":total,"confusion":conf}
    json.dump(r, open(OUT/"e2_k2_bakeoff.json","w"), indent=2)
    return r

# ═══════════════════════════════════════════
# E3: T-scan (already done, verify + extend)
# ═══════════════════════════════════════════
def e3_t_scan():
    print(f"\n{SEP}\nE3: T-scan (collapse + generic SSM)\n{SEP}")
    
    # T-scan for generic SSM separability
    results = {}
    for T in [40, 80, 150, 300]:
        W = np.array([[0.8,0.2]])
        np.random.seed(42)
        Z = sim_jin(0.003, 0.7, T)
        Y = W @ Z + np.random.normal(0, 0.02, (1,T))
        
        best_mse = float("inf")
        for g in np.linspace(0.0002,0.012,30):
            for r in np.linspace(0.05,0.95,30):
                Zc = sim_jin(g,r,T)
                m = np.mean((Y - W @ Zc)**2)
                if m < best_mse: best_mse,bg,br = m,g,r
        results[str(T)] = {"gamma":bg,"rho":br,"mse":best_mse}
    
    # Check collapse conditions
    for T,g,r in [(300,0.003,0.7),(300,0.008,0.3),(300,0.012,0.2),(500,0.003,0.7)]:
        Z = sim_jin(g,r,T)
        B = compute_brittleness(Z)
        coll = int(np.sum(B>1.5))
        results[f"T{T}_g{g}_r{r}"] = {"B_max":float(B.max()),"collapse_periods":coll}
    
    json.dump(results, open(OUT/"e3_t_scan.json","w"), indent=2)
    for k,v in results.items():
        print(f"  {k}: {v}")
    return results

# ═══════════════════════════════════════════
# E4: Noise sensitivity scan
# ═══════════════════════════════════════════
def e4_noise_scan(T=80, seeds=10):
    print(f"\n{SEP}\nE4: Noise Sensitivity Scan\n{SEP}")
    
    W = np.array([[0.8,0.2]])
    results = {}
    
    for sigma in [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]:
        correct = 0; total = 0
        for seed in range(seeds):
            np.random.seed(seed)
            Z = sim_jin(0.003, 0.7, T)
            Y = W @ Z + np.random.normal(0, sigma, (1,T))
            best_mse = float("inf")
            for g in np.linspace(0.0002,0.012,30):
                for r in np.linspace(0.05,0.95,30):
                    Zc = sim_jin(g,r,T)
                    m = np.mean((Y - W @ Zc)**2)
                    if m < best_mse: best_mse,bg = m,g
            if abs(bg-0.003) < 0.002: correct += 1
            total += 1
        wr = correct/total
        results[f"sigma_{sigma}"] = {"win_rate":round(wr,4),"correct":correct,"total":total}
        print(f"  sigma={sigma:.2f}: {correct}/{total} = {wr:.0%}")
    
    json.dump(results, open(OUT/"e4_noise_sensitivity.json","w"), indent=2)
    return results

# ═══════════════════════════════════════════
# E5: 6x6 pairwise confusion matrix
# ═══════════════════════════════════════════
def e5_pairwise(K=3, T=80, noise=0.02, seeds=10):
    print(f"\n{SEP}\nE5: Pairwise Confusion (K={K})\n{SEP}")
    
    W_MAT = {k: np.array(v) for k, v in {
        "jin":[[0.8,0.2],[0.6,0.4],[0.4,0.6]], "acemoglu":[[0.9,0.1],[0.5,0.5],[0.3,0.7]],
        "khaldun":[[0.7,0.3],[0.85,0.15],[0.55,0.45]], "turchin":[[0.6,0.4],[0.7,0.3],[0.5,0.5]],
        "beer":[[0.5,0.5],[0.65,0.35],[0.75,0.25]], "olson":[[0.3,0.7],[0.45,0.55],[0.55,0.45]],
    }.items()}
    names = list(W_MAT.keys())
    TRUE_P = {"jin":(0.003,0.70),"acemoglu":(0.004,0.60),"khaldun":(0.005,0.65),
              "turchin":(0.0035,0.75),"beer":(0.006,0.55),"olson":(0.004,0.50)}
    
    conf = {n:{m:0 for m in names} for n in names}
    correct = 0; total = 0
    
    for seed in range(seeds):
        for tn in names:
            g,r = TRUE_P[tn]
            Z = sim_jin(g,r,T)
            Wt = W_MAT[tn]
            np.random.seed(seed*100 + hash(tn)%10000)
            Y = Wt @ Z + np.random.normal(0, noise, (K,T))
            
            best = None; bm = float("inf")
            for cn in names:
                Wc = W_MAT[cn]
                for g2 in np.linspace(0.0002,0.012,25):
                    for r2 in np.linspace(0.05,0.95,25):
                        Zc = sim_jin(g2,r2,T)
                        m = np.mean((Y - Wc @ Zc)**2)
                        if m < bm: bm,best = m,cn
            conf[tn][best] += 1
            if best == tn: correct += 1
            total += 1
    
    wr = correct/total
    print(f"  K={K}: {correct}/{total} = {wr:.1%}")
    print(f"  Confusion matrix:")
    for tn in names:
        row = " ".join(f"{conf[tn][m]:3d}" for m in names)
        print(f"    {tn:>8}: {row}")
    
    r = {"K":K,"win_rate":round(wr,4),"correct":correct,"total":total,"confusion":conf}
    json.dump(r, open(OUT/"e5_pairwise_confusion.json","w"), indent=2)
    return r

# ═══════════════════════════════════════════
# E6: MIDAS on Seshat data
# ═══════════════════════════════════════════
def e6_midas_seshat():
    print(f"\n{SEP}\nE6: MIDAS on Seshat\n{SEP}")
    
    # Simple test: extract Seshat time series, apply MIDAS aggregation
    import openpyxl
    wb = openpyxl.load_workbook("Equinox_on_GitHub_June9_2022.xlsx", read_only=True, data_only=True)
    ws = wb["TSDat123"]
    h = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    
    # Get Rome population data as test case
    rome_ts = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        d = dict(zip(h, r))
        if d.get("PolID") and d["PolID"].startswith("ItLat") and d.get("PolPop"):
            try:
                fv = float(d["PolPop"])
                if fv != -999:
                    rome_ts.append({"year":float(d.get("Time",0)),"pop":fv})
            except: pass
    
    if not rome_ts:
        print("  No Rome data found")
        return {"status":"no_data"}
    
    rome_ts.sort(key=lambda x: x["year"])
    years = np.array([x["year"] for x in rome_ts])
    pops = np.array([x["pop"] for x in rome_ts])
    
    # Apply simple MIDAS: 4-year aggregation with exponential weights
    weights = np.exp(-np.arange(4))
    weights /= weights.sum()
    
    n_blocks = len(pops) // 4
    midas_agg = np.array([np.sum(pops[i*4:(i+1)*4] * weights) for i in range(n_blocks)])
    simple_agg = np.array([np.mean(pops[i*4:(i+1)*4]) for i in range(n_blocks)])
    
    r = {
        "n_points": len(rome_ts),
        "year_range": [int(years[0]), int(years[-1])],
        "midas_agg": midas_agg.tolist(),
        "simple_agg": simple_agg.tolist(),
        "weights": weights.tolist(),
        "correlation_midas_simple": float(np.corrcoef(midas_agg, simple_agg)[0,1]),
    }
    print(f"  Rome population: {len(rome_ts)} points, {int(years[0])}-{int(years[-1])}")
    print(f"  MIDAS vs simple correlation: {r['correlation_midas_simple']:.3f}")
    
    json.dump(r, open(OUT/"e6_midas_seshat.json","w"), indent=2)
    return r

# ═══════════════════════════════════════════
# E7: Already exists (bayesian_v2.json)
# ═══════════════════════════════════════════
def e7_verify():
    print(f"\n{SEP}\nE7: Hierarchical (verify existing)\n{SEP}")
    try:
        d = json.load(open("/root/fch_results/bayesian_v2.json"))
        n = len(d["results"])
        print(f"  {n} civilizations with Bayesian SSM results")
        for c,r in d["results"].items():
            print(f"    {c}: gamma={r['gamma']:.4f}+-{r['gamma_std']:.4f} rho={r['rho']:.3f}+-{r['rho_std']:.3f}")
        return {"status":"exists","n_civs":n}
    except:
        return {"status":"missing"}

# ═══════════════════════════════════════════
# Main
# ═══════════════════════════════════════════
print(SEP)
print("E1-E7: ALL PAPER EXPERIMENTS")
print(SEP)

all_r = {}
all_r["E1"] = e1_fim()
all_r["E2"] = e2_k2_bakeoff()
all_r["E3"] = e3_t_scan()
all_r["E4"] = e4_noise_scan()
all_r["E5"] = e5_pairwise(K=3)
all_r["E6"] = e6_midas_seshat()
all_r["E7"] = e7_verify()

dt = time.monotonic() - T0
print(f"\n{SEP}")
print(f"ALL DONE in {dt:.0f}s")
print(f"Results: {OUT}/e*.json")
json.dump({"time_s":round(dt,1),"results":{k:{"status":v.get("status","ok")} for k,v in all_r.items()}},
          open(OUT/"e1_e7_summary.json","w"), indent=2)
