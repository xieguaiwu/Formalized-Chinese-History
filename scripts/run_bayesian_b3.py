"""
Bayesian SSM v3 — NumPyro NUTS with multi-event repair schedules (B3 fix).

Replaces the single T/2 repair event with real historical crisis/unification
events mapped onto each civilization's 25-year time grid.

Mirrors: fch/model/repair_schedules.py
"""
import json, time
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness

import jax, jax.numpy as jnp
import numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

CIVS = {
    "Rome":              {"ngas": ["Latium"],                     "start": -753, "end": 1453},
    "China_YellowRiver": {"ngas": ["Middle Yellow River Valley"],  "start": -2000,"end": 1911},
    "Mesopotamia":       {"ngas": ["Southern Mesopotamia"],       "start": -3000,"end": 1900},
    "Japan":             {"ngas": ["Kansai"],                     "start": -500, "end": 1868},
    "Mesoamerica":       {"ngas": ["Basin of Mexico", "Valley of Oaxaca"], "start": -2000,"end": 1521},
}

# ── Multi-event repair schedules (B3) ──
# Historical events: dynastic transitions, crises, unifications, collapses.
# Falls back to T//2 if civilization unknown or no events in time-grid range.
_REPAIR_EVENTS = {
    "China_YellowRiver": [-221, -202, 9, 25, 589, 618, 960, 1271, 1368, 1644],
    "Rome":              [-509, -27, 235, 330, 476],
    "Mesopotamia":       [-2334, -2112, -1792, -1365, -626, 750],
    "Japan":             [250, 858, 1185, 1333, 1603, 1868],
    "Mesoamerica":       [100, 800, 1325, 1428, 1521],
}

def get_repair_schedule(civ_name, T, time_grid):
    """Return binary array (T,) with 1.0 at repair/crisis time points."""
    events = _REPAIR_EVENTS.get(civ_name)
    schedule = np.zeros(T, dtype=np.float64)
    if events is None:
        schedule[T // 2] = 1.0
        return schedule
    tg = np.array(time_grid, dtype=np.float64)
    for year in events:
        if year < tg[0] or year > tg[-1]:
            continue
        idx = int(np.argmin(np.abs(tg - year)))
        if 0 <= idx < T:
            schedule[idx] = 1.0
    if schedule.sum() == 0.0:
        schedule[T // 2] = 1.0
    return schedule

def load(path="Equinox_on_GitHub_June9_2022.xlsx"):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Polities"]
    h = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    polities = {d["PolID"]: d for d in
                (dict(zip(h, r)) for r in ws.iter_rows(min_row=2, values_only=True) if r[0])}
    ws = wb["TSDat123"]
    h = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    ts_list = [dict(zip(h, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
    return polities, ts_list

def build_obs(civ_name, polities, ts_list):
    cfg = CIVS[civ_name]
    civ_pids = {p for p,d in polities.items() if d.get("NGA") in cfg["ngas"]}
    tg = list(range(cfg["start"], cfg["end"]+1, 25))
    T = len(tg)
    pv = np.full(T, np.nan)
    hv = np.full(T, np.nan)

    for r in ts_list:
        if r.get("PolID") not in civ_pids:
            continue
        t = r.get("Time")
        if t is None: continue
        t = float(t)
        if t < cfg["start"] or t > cfg["end"]: continue
        idx = np.argmin(np.abs(np.array(tg) - t))
        if not (0 <= idx < T): continue

        for var in ["PolPop", "PolTerr"]:
            x = r.get(var)
            if x is not None:
                try:
                    f = float(x)
                    if f != -999 and not np.isnan(f):
                        pv[idx] = np.log(f+1) if np.isnan(pv[idx]) else np.nanmean([pv[idx], np.log(f+1)])
                except: pass

        for var in ["AdmLev", "SettlHier"]:
            x = r.get(var)
            if x is not None:
                try:
                    f = float(x)
                    if f != -999 and not np.isnan(f):
                        hv[idx] = f if np.isnan(hv[idx]) else max(hv[idx], f)
                except: pass

    Y = np.zeros((2, T))
    for k, vals in enumerate([pv, hv]):
        ok = ~np.isnan(vals)
        if ok.sum() >= 3:
            Y[k] = np.interp(np.arange(T), np.where(ok)[0], vals[ok])
            if np.std(Y[k]) > 1e-8:
                Y[k] = (Y[k] - np.mean(Y[k])) / np.std(Y[k])
    return Y, T, tg

def make_model(T, repair_jnp):
    """Create model with T and repair_schedule as static args for JIT.

    Args:
        T: Number of time steps.
        repair_jnp: jnp.array of shape (T,) with 1.0 at repair events.
    """
    def model(obs):
        g = numpyro.sample("g", dist.LogNormal(jnp.log(0.005), 0.8))
        r = numpyro.sample("r", dist.Beta(2.0, 2.0))
        sigma = numpyro.sample("sigma", dist.HalfNormal(0.2))
        beta = numpyro.sample("beta", dist.Normal(0, 1).expand((2, 2)))
        W = jax.nn.softmax(beta, axis=-1)

        I = jnp.zeros(T).at[0].set(0.9)
        D = jnp.zeros(T).at[0].set(0.1)
        for t in range(1, T):
            rep = repair_jnp[t]  # B3: real historical events instead of T//2
            I = I.at[t].set(I[t-1] * (1.0 - g * D[t-1]))
            D = D.at[t].set(D[t-1] + 0.01*(1.0 - I[t-1]) - r * rep * D[t-1])
        Z = jnp.stack([I, D])

        pred = (W @ Z).reshape(-1)
        with numpyro.plate("n", 2*T):
            numpyro.sample("y", dist.Normal(pred, sigma), obs=obs)
    return model

def main():
    print("Bayesian SSM v3 -- NumPyro NUTS with multi-event repair (B3)")
    print(60*"=")
    t0 = time.monotonic()

    polities, ts_list = load()
    print(f"Data: {len(polities)} polities, {len(ts_list)} records")

    results = {}
    for civ_name in CIVS:
        cfg = CIVS[civ_name]
        n_ngas = len(cfg["ngas"])
        print(f"\n--- {civ_name} ({cfg['start']}-{cfg['end']}, {n_ngas} NGAs) ---")

        Y, T, tg = build_obs(civ_name, polities, ts_list)
        valid_pct = np.mean(~np.isnan(Y)) * 100
        print(f"  Obs: 2x{T} ({valid_pct:.0f}% non-missing)")

        # B3: compute repair schedule from historical events
        repair_np = get_repair_schedule(civ_name, T, tg)
        repair_jnp = jnp.array(repair_np)
        n_repair = int(repair_np.sum())
        repair_years = [tg[i] for i in np.where(repair_np > 0)[0]]
        print(f"  Repair events: {n_repair} at years {repair_years}")

        if valid_pct < 10:
            print("  SKIP: too sparse")
            continue

        Y_flat = jnp.array(np.nan_to_num(Y, nan=0.0).astype(np.float32)).reshape(-1)

        # Warmup JIT
        print("  Compiling NUTS...", end=" ", flush=True)
        model = make_model(T, repair_jnp)
        kernel = NUTS(model)
        mcmc = MCMC(kernel, num_warmup=200, num_samples=200, num_chains=1,
                    progress_bar=False)

        try:
            t1 = time.monotonic()
            mcmc.run(jax.random.PRNGKey(42), Y_flat)
            dt = time.monotonic() - t1

            samples = mcmc.get_samples()
            g_m = float(jnp.mean(samples["g"]))
            g_s = float(jnp.std(samples["g"]))
            r_m = float(jnp.mean(samples["r"]))
            r_s = float(jnp.std(samples["r"]))

            print(f" gamma={g_m:.5f} +/- {g_s:.5f}  rho={r_m:.3f} +/- {r_s:.3f}  [{dt:.0f}s]")

            results[civ_name] = {
                "gamma": round(g_m, 6), "gamma_std": round(g_s, 6),
                "rho": round(r_m, 4), "rho_std": round(r_s, 4),
                "time": round(dt, 1), "T": T,
                "valid_pct": round(valid_pct, 1),
                "n_repair_events": n_repair,
                "repair_years": repair_years,
            }
        except Exception as e:
            print(f"FAILED: {e}")

    dt = time.monotonic() - t0
    print(f"\n{60*'='}")
    print("BAYESIAN SSM RESULTS (B3 multi-event repair)")
    print(60*"=")
    header = f"{'Civilization':<22} {'gamma':>10} {'+/-':>6} {'rho':>8} {'+/-':>6} {'T':>4} {'events':>7} {'time':>6}"
    print(header)
    print(60*"-")
    for cn, r in results.items():
        print(f"  {cn:<20} {r['gamma']:>8.5f} +/-{r['gamma_std']:>.5f}  {r['rho']:>6.3f} +/-{r['rho_std']:>.3f}  {r['T']:>3d}  {r.get('n_repair_events',0):>5d}  {r['time']:>5.0f}s")

    print(f"\n  Total time: {dt:.0f}s")

    import os
    out_dir = os.environ.get("FCH_RESULTS_DIR", "/root/fch_results")
    out = os.path.join(out_dir, "bayesian_v3_b3.json")
    os.makedirs(out_dir, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"results": results, "time": round(dt, 1), "version": "v3-b3"}, f, indent=2)
    print(f"  -> {out}")

if __name__ == "__main__":
    main()
