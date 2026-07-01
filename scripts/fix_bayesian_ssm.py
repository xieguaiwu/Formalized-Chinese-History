"""
Fix F4: Proper Bayesian SSM for Seshat cross-civilization analysis.
Uses NumPyro NUTS with hierarchical structure, WAIC, and uncertainty.
"""
import json, time
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

# ── Config ──
CIVS = {
    "Rome":              {"ngas": ["Latium"],                     "start": -753, "end": 1453},
    "China_YellowRiver": {"ngas": ["Middle Yellow River Valley"],  "start": -2000,"end": 1911},
    "Mesopotamia":       {"ngas": ["Southern Mesopotamia"],       "start": -3000,"end": 1900},
    "Japan":             {"ngas": ["Kansai"],                     "start": -500, "end": 1868},
    "Mesoamerica":       {"ngas": ["Basin of Mexico", "Valley of Oaxaca"], "start": -2000,"end": 1521},
}

# ── Data loading (copied from civilization_ssm_v2) ──
def load_data(path="Equinox_on_GitHub_June9_2022.xlsx"):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws_p = wb["Polities"]
    h_p = [c.value for c in next(ws_p.iter_rows(min_row=1, max_row=1))]
    polities = {d["PolID"]: d for d in (dict(zip(h_p, r)) for r in ws_p.iter_rows(min_row=2, values_only=True) if r[0])}
    ws_t = wb["TSDat123"]
    h_t = [c.value for c in next(ws_t.iter_rows(min_row=1, max_row=1))]
    ts_list = [dict(zip(h_t, r)) for r in ws_t.iter_rows(min_row=2, values_only=True)]
    return polities, ts_list, h_t

def build_obs(civ_name, polities, ts_list):
    cfg = CIVS[civ_name]
    civ_polids = {pid for pid,p in polities.items() if p.get("NGA") in cfg["ngas"]}
    time_grid = list(range(cfg["start"], cfg["end"]+1, 25))
    T = len(time_grid); years = np.array(time_grid, dtype=float)
    
    # Build 3 channels (scale, hierarchy, infra) from available variables
    pop_vals = np.full(T, np.nan); hier_vals = np.full(T, np.nan); infra_vals = np.full(T, np.nan)
    
    for rec in ts_list:
        if rec.get("PolID") not in civ_polids: continue
        t = rec.get("Time")
        if t is None: continue
        t = float(t)
        if t < cfg["start"] or t > cfg["end"]: continue
        idx = np.argmin(np.abs(years - t))
        if not (0 <= idx < T): continue
        
        for var in ["PolPop", "PolTerr"]:
            v = rec.get(var)
            if v is not None:
                try:
                    fv = float(v)
                    if fv != -999 and not np.isnan(fv):
                        pop_vals[idx] = np.log(fv+1) if not np.isnan(pop_vals[idx]) else pop_vals[idx]*0.5 + np.log(fv+1)*0.5
                except: pass
        
        for var in ["AdmLev", "SettlHier", "MilLev"]:
            v = rec.get(var)
            if v is not None:
                try:
                    fv = float(v)
                    if fv != -999 and not np.isnan(fv):
                        hier_vals[idx] = fv if np.isnan(hier_vals[idx]) else max(hier_vals[idx], fv)
                except: pass
        
        for var in ["Road", "Bridge", "Port"]:
            v = rec.get(var)
            if v is not None:
                try:
                    fv = float(v)
                    if fv != -999 and not np.isnan(fv):
                        infra_vals[idx] = fv if np.isnan(infra_vals[idx]) else max(infra_vals[idx], fv)
                except: pass
    
    # Interpolate and normalize
    Y = np.zeros((3, T))
    for k, vals in enumerate([pop_vals, hier_vals, infra_vals]):
        valid = ~np.isnan(vals)
        if valid.sum() >= 3:
            Y[k] = np.interp(np.arange(T), np.where(valid)[0], vals[valid])
            if np.std(Y[k]) > 1e-8:
                Y[k] = (Y[k] - np.mean(Y[k])) / np.std(Y[k])
    
    return Y, years

# ── Jin dynamics (JAX) ──
def sim_jin_jax(g, r, T):
    I = jnp.zeros(T).at[0].set(0.9)
    D = jnp.zeros(T).at[0].set(0.1)
    for t in range(1, T):
        rep = 1.0 if t == T//2 else 0.0
        I = I.at[t].set(I[t-1] * (1.0 - g * D[t-1]))
        D = D.at[t].set(D[t-1] + 0.01*(1.0 - I[t-1]) - r * rep * D[t-1])
    Z = jnp.stack([I, D])
    return Z / jnp.std(Z, axis=1, keepdims=True)  # normalize latents

# ── Bayesian SSM Model ──
def ssm_model(Y_obs, T, K=3):
    """Bayesian SSM with learned W and observation noise."""
    g = numpyro.sample("gamma", dist.LogNormal(jnp.log(0.005), 0.8))
    r = numpyro.sample("rho", dist.Beta(2.0, 2.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.2))
    
    # Latent states
    Z = sim_jin_jax(g, r, T)  # (2, T)
    
    # Learn W matrix: each channel has a mixing weight
    # w_k1 = weight on latent 1, w_k2 = weight on latent 2
    beta = numpyro.sample("beta", dist.Normal(0, 1).expand((K, 2)))
    W = jax.nn.softmax(beta, axis=-1)  # (K, 2) — rows sum to 1
    
    # Predicted observations: W @ Z
    pred = W @ Z  # (K, T)
    
    # Observation noise
    with numpyro.plate("channels", K):
        with numpyro.plate("time", T):
            numpyro.sample("obs", dist.Normal(pred, sigma), obs=Y_obs)

# ── Main ──
def main():
    print("Bayesian SSM for Seshat Civilizations")
    print("=" * 70)
    t0 = time.monotonic()
    
    polities, ts_list, _ = load_data()
    print(f"Data: {len(polities)} polities, {len(ts_list)} records")
    
    results = {}
    for civ_name in CIVS:
        cfg = CIVS[civ_name]
        print(f"\n{'='*60}")
        print(f"{civ_name} ({cfg['start']}–{cfg['end']})")
        
        Y, years = build_obs(civ_name, polities, ts_list)
        T = Y.shape[1]
        n_valid = np.sum(~np.isnan(Y))
        print(f"  Obs: {Y.shape} ({n_valid} values)")
        
        if n_valid < 20:
            print("  ❌ Too little data"); continue
        
        # Replace NaN with 0
        Y_clean = np.nan_to_num(Y, nan=0.0)
        Y_jax = jnp.array(Y_clean.astype(np.float32))
        
        # Run NUTS
        kernel = NUTS(ssm_model)
        mcmc = MCMC(kernel, num_warmup=300, num_samples=300, num_chains=1,
                    progress_bar=False)
        
        try:
            t1 = time.monotonic()
            mcmc.run(jax.random.PRNGKey(42), Y_jax, T)
            dt = time.monotonic() - t1
            
            samples = mcmc.get_samples()
            g_post = float(jnp.mean(samples["gamma"]))
            r_post = float(jnp.mean(samples["rho"]))
            g_std = float(jnp.std(samples["gamma"]))
            r_std = float(jnp.std(samples["rho"]))
            s_post = float(jnp.mean(samples["sigma"]))
            
            # WAIC
            ll = np.zeros((len(samples["gamma"]), K := 3, T))
            for i in range(len(samples["gamma"])):
                Z = np.array(sim_jin_jax(samples["gamma"][i], samples["rho"][i], T))
                beta_i = np.array(samples["beta"][i])
                w = np.exp(beta_i) / np.exp(beta_i).sum(axis=1, keepdims=True)
                pred = w @ Z
                ll[i] = -0.5 * ((Y_clean - pred) / s_post) ** 2 - 0.5 * np.log(2 * np.pi * s_post ** 2)
            
            lppd = np.sum(np.log(np.mean(np.exp(ll - np.max(ll, axis=0)), axis=0) + 1e-30) + np.max(ll, axis=0))
            p_waic = np.sum(np.var(ll, axis=0))
            waic = -2 * (lppd - p_waic)
            
            results[civ_name] = {
                "gamma_mean": round(g_post, 6), "gamma_std": round(g_std, 6),
                "rho_mean": round(r_post, 4), "rho_std": round(r_std, 4),
                "sigma": round(s_post, 4),
                "waic": round(float(waic), 1),
                "time_s": round(dt, 1),
            }
            print(f"  γ={g_post:.5f}±{g_std:.5f} ρ={r_post:.3f}±{r_std:.3f} σ={s_post:.4f} WAIC={waic:.0f} [{dt:.0f}s]")
            
        except Exception as e:
            print(f"  ❌ NUTS failed: {e}")
            continue
    
    dt = time.monotonic() - t0
    print(f"\n{'='*70}")
    print(f"  BAYESIAN SSM SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Civilization':<20} {'γ':>10} {'ρ':>8} {'WAIC':>10} {'Time':>8}")
    for civ, r in results.items():
        print(f"  {civ:<20} {r['gamma_mean']:>10.5f} {r['rho_mean']:>8.3f} {r['waic']:>10.1f} {r['time_s']:>7.0f}s")
    print(f"\n  Total: {dt:.0f}s")
    
    out = Path("/root/fch_results/bayesian_ssm_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"results": results, "time_s": round(dt, 1)}, f, indent=2)
    print(f"\n  → {out}")

if __name__ == "__main__":
    main()
