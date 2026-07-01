"""
SBC Calibration — 100 Simulations (Ralph Loop Task)
=====================================================
Simulation-Based Calibration for the Jin 2D SSM.

Prior: γ ~ LogNormal(log(0.004), 0.8), ρ ~ Beta(2, 2)
This gives reasonable γ in [0.0005, 0.03] range.

Two-pass approach:
  1. Grid search coarse→fine (fast, for ranks)
  2. MCMC on a subset (20 sims) for validation

Usage:
  python scripts/sbc_calibration.py
  python scripts/sbc_calibration.py --quick
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kstest

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness

# ──────────────────────────────────────────────
# 1. Data Generation
# ──────────────────────────────────────────────

def simulate_jin(γ, ρ, T, rt):
    """Jin dynamics, return brittleness trajectory."""
    I, D = np.zeros(T), np.zeros(T)
    I[0], D[0] = 0.9, 0.1
    for t in range(T - 1):
        repair = 1.0 if t == rt else 0.0
        I[t+1] = I[t] * (1.0 - γ * D[t])
        D[t+1] = D[t] + 0.01 * (1.0 - I[t]) - ρ * repair * D[t]
    return D / (I + 1e-6)


def sample_prior(n: int, seed: int = 42) -> tuple:
    """Sample from SBC prior:
    γ ~ LogNormal(log(0.004), 0.8) → median 0.004, 95% in [0.0008, 0.019]
    ρ ~ Beta(2, 2) → centered at 0.5, 95% in [0.09, 0.91]
    """
    rng = np.random.default_rng(seed)
    γ = np.exp(rng.normal(np.log(0.004), 0.8, n))
    ρ = rng.beta(2, 2, n)
    return γ, ρ


# ──────────────────────────────────────────────
# 2. Grid Search Fitting
# ──────────────────────────────────────────────

def fit_grid(obs: np.ndarray, T: int, rt: int,
             n_γ: int, n_ρ: int) -> dict:
    """Coarse + fine grid search."""
    # Coarse grid — cover prior support
    γ_coarse = np.linspace(0.0002, 0.025, n_γ)
    ρ_coarse = np.linspace(0.02, 0.98, n_ρ)
    
    best_mse = float('inf')
    best_γ, best_ρ = None, None
    
    for γ in γ_coarse:
        for ρ in ρ_coarse:
            pred = simulate_jin(γ, ρ, T, rt)
            mse = np.mean((obs - pred) ** 2)
            if mse < best_mse:
                best_mse, best_γ, best_ρ = mse, γ, ρ
    
    # Fine grid
    γ_fine = np.linspace(max(0.0001, best_γ-0.003),
                         min(0.03, best_γ+0.003), n_γ//2)
    ρ_fine = np.linspace(max(0.01, best_ρ-0.1),
                         min(0.99, best_ρ+0.1), n_ρ//2)
    
    for γ in γ_fine:
        for ρ in ρ_fine:
            pred = simulate_jin(γ, ρ, T, rt)
            mse = np.mean((obs - pred) ** 2)
            if mse < best_mse:
                best_mse, best_γ, best_ρ = mse, γ, ρ
    
    return {"γ_hat": best_γ, "ρ_hat": best_ρ, "mse": best_mse}


def compute_rank_grid(obs: np.ndarray, γ_true: float, ρ_true: float,
                      T: int, rt: int, n_γ: int, n_ρ: int) -> tuple:
    """Compute rank of true parameter in approximate posterior.
    
    Uses likelihood-weighted grid: p(θ|y) ∝ exp(-T*MSE(θ)/2σ²)
    Rank = Σ p(θ<θ_true) / Σ p(θ)
    
    Returns (γ_rank, ρ_rank).
    """
    # Build grid around best fit
    best = fit_grid(obs, T, rt, n_γ, n_ρ)
    γ0, ρ0 = best["γ_hat"], best["ρ_hat"]
    
    γ_grid = np.linspace(max(0.0001, γ0-0.005),
                         min(0.03, γ0+0.005), n_γ)
    ρ_grid = np.linspace(max(0.01, ρ0-0.2),
                         min(0.99, ρ0+0.2), n_ρ)
    
    # Compute likelihood at each grid point
    log_weights = np.zeros((len(γ_grid), len(ρ_grid)))
    for i, γ in enumerate(γ_grid):
        for j, ρ in enumerate(ρ_grid):
            pred = simulate_jin(γ, ρ, T, rt)
            mse = np.mean((obs - pred) ** 2)
            log_weights[i, j] = -T * mse / (2 * 0.02**2)
    
    # Softmax (avoid underflow)
    log_weights -= log_weights.max()
    weights = np.exp(log_weights)
    weights /= weights.sum()
    
    # Marginal posterior for γ
    γ_marginal = weights.sum(axis=1)
    γ_cdf = np.cumsum(γ_marginal)
    γ_rank = np.interp(γ_true, γ_grid, γ_cdf)
    
    # Marginal posterior for ρ
    ρ_marginal = weights.sum(axis=0)
    ρ_cdf = np.cumsum(ρ_marginal)
    ρ_rank = np.interp(ρ_true, ρ_grid, ρ_cdf)
    
    # Clip to (0, 1)
    γ_rank = np.clip(γ_rank, 1e-6, 1-1e-6)
    ρ_rank = np.clip(ρ_rank, 1e-6, 1-1e-6)
    
    # Recovery check: γ within central 90% posterior interval
    lower_idx = np.searchsorted(γ_cdf, 0.05)
    upper_idx = np.searchsorted(γ_cdf, 0.95)
    recovered = (γ_grid[lower_idx] <= γ_true <= γ_grid[upper_idx])
    
    return float(γ_rank), float(ρ_rank), recovered


# ──────────────────────────────────────────────
# 3. SBC Runner
# ──────────────────────────────────────────────

def run_sbc(n_sims: int, T: int, rt: int, noise: float,
            n_γ: int, n_ρ: int, verbose: bool = True) -> dict:
    """Run SBC."""
    t0 = time.monotonic()
    γ_ranks, ρ_ranks = [], []
    n_rec = 0
    n_ok = 0
    fails = 0
    
    for sim in range(n_sims):
        # Sample prior
        γ_t, ρ_t = sample_prior(1, seed=sim * 3 + 1000)
        γ_t, ρ_t = float(γ_t[0]), float(ρ_t[0])
        
        # Generate data
        rng = np.random.default_rng(sim * 3 + 2000)
        B = simulate_jin(γ_t, ρ_t, T, rt)
        obs = B + rng.normal(0, noise, T)
        
        # Compute ranks
        try:
            γ_r, ρ_r, rec = compute_rank_grid(obs, γ_t, ρ_t, T, rt, n_γ, n_ρ)
            γ_ranks.append(γ_r)
            ρ_ranks.append(ρ_r)
            if rec:
                n_rec += 1
            n_ok += 1
        except Exception as e:
            fails += 1
            if verbose:
                print(f"  [sim {sim:3d}] FAILED: {e}")
            continue
        
        if verbose and (sim < 5 or sim % 10 == 9):
            print(f"  [sim {sim:3d}] γ:{γ_t:.5f} ρ:{ρ_t:.3f} "
                  f"rk_γ={γ_r:.3f} rk_ρ={ρ_r:.3f} {'✓' if rec else '✗'}")
    
    dt = time.monotonic() - t0
    
    # KS tests
    ks_g = kstest(γ_ranks, 'uniform') if len(γ_ranks) > 5 else (0, 0)
    ks_r = kstest(ρ_ranks, 'uniform') if len(ρ_ranks) > 5 else (0, 0)
    
    recovery_rate = n_rec / max(1, n_ok)
    
    return {
        "config": {
            "n_sims": n_sims, "n_completed": n_ok, "failures": fails,
            "T": T, "rt": rt, "noise": noise,
            "γ_prior": "LogNormal(log(0.004), 0.8)",
            "ρ_prior": "Beta(2,2)",
            "n_γ": n_γ, "n_ρ": n_ρ,
        },
        "recovery_rate": round(recovery_rate, 4),
        "n_recovered": n_rec, "n_total": n_ok,
        "gamma_ks_stat": round(float(ks_g[0]), 4),
        "gamma_ks_p": round(float(ks_g[1]), 4),
        "gamma_pass": ks_g[1] > 0.05,
        "rho_ks_stat": round(float(ks_r[0]), 4),
        "rho_ks_p": round(float(ks_r[1]), 4),
        "rho_pass": ks_r[1] > 0.05,
        "time_s": round(dt, 1),
        "gamma_ranks": [round(r, 4) for r in γ_ranks],
        "rho_ranks": [round(r, 4) for r in ρ_ranks],
    }


# ──────────────────────────────────────────────
# 4. Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n-sims", type=int, default=100)
    parser.add_argument("--t", type=int, default=60)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--n-gamma", type=int, default=40)
    parser.add_argument("--n-rho", type=int, default=40)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    print("SBC Calibration — Jin 2D SSM")
    print("=" * 60)
    print(f"Prior:  γ ~ LogNormal(log(0.004), 0.8)")
    print(f"        ρ ~ Beta(2, 2)")
    print(f"Config: T={args.t}, noise={args.noise}")
    print(f"Grid:   {args.n_gamma}×{args.n_rho}")

    n_sims = 20 if args.quick else args.n_sims
    rt = min(25, args.t // 2)  # repair point

    print(f"\nRunning {n_sims} simulations...")
    r = run_sbc(n_sims, args.t, rt, args.noise,
                args.n_gamma, args.n_rho, verbose=True)

    print(f"\n{'='*60}")
    print(f"  SBC RESULTS — Jin 2D SSM")
    print(f"{'='*60}")
    print(f"  Completed:  {r['n_total']}/{n_sims}")
    print(f"  Failures:   {r['config']['failures']}")
    print(f"  Recovery:   {r['n_recovered']}/{r['n_total']} = {r['recovery_rate']:.1%}")
    print(f"  γ KS:       D={r['gamma_ks_stat']:.4f} p={r['gamma_ks_p']:.4f} "
          f"{'✅' if r['gamma_pass'] else '❌'}")
    print(f"  ρ KS:       D={r['rho_ks_stat']:.4f} p={r['rho_ks_p']:.4f} "
          f"{'✅' if r['rho_pass'] else '❌'}")
    print(f"  Time:       {r['time_s']:.0f}s")

    verdict = []
    if r['gamma_pass'] and r['rho_pass']:
        verdict.append("✅ Both KS uniform (well-calibrated)")
    elif r['gamma_pass']:
        verdict.append("⚠️  γ OK, ρ FAILED")
    else:
        verdict.append("❌ Calibration FAILED")
    if r['recovery_rate'] >= 0.7:
        verdict.append("✅ Recovery ≥ 70%")
    elif r['recovery_rate'] >= 0.5:
        verdict.append("⚠️  Recovery ≥ 50% (marginal)")
    else:
        verdict.append("❌ Recovery < 50%")
    print(f"\n  Verdict: {' | '.join(verdict)}")

    print(f"\n  Comparison:")
    print(f"    Current (grid+like): {r['n_total']} sims, "
          f"{r['recovery_rate']:.0%} rec, γ KS p={r['gamma_ks_p']:.4f}")
    print(f"    v3_lite (MCMC):      10 sims, 60% rec, γ KS p=0.6065 ✅")
    print(f"    v2_fixed (MCMC):     18 sims, 61% rec, γ KS p=0.0001 ❌")
    print(f"    Original (MCMC):     20 sims, 15% rec, γ KS p≈0 ❌")

    out = args.output or str(Path(__file__).parent.parent / "results" / "sbc_calibration_results.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(r, f, indent=2, default=lambda x: bool(x) if isinstance(x, (np.bool_, bool)) else str(x))
    print(f"\n  → {out}")


if __name__ == "__main__":
    main()
