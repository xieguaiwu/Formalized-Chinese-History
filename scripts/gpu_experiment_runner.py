"""
GPU-Accelerated Experiment Runner
==================================
JAX vmap + JIT accelerated versions of all key experiments.
To be run on the GPU server via watchdog.

Usage (on server):
  python3 scripts/gpu_experiment_runner.py --multi-channel
  python3 scripts/gpu_experiment_runner.py --sbc
  python3 scripts/gpu_experiment_runner.py --all
  
Usage (via watchdog):
  watchdog adds this to its queue
"""

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness


# ──────────────────────────────────────────────
# 1. JIT-compiled Jin dynamics
# ──────────────────────────────────────────────

def sim_jin(g, r, T):
    """JIT: Jin dynamics using for-loop (T is static)."""
    I = jnp.zeros(T).at[0].set(0.9)
    D = jnp.zeros(T).at[0].set(0.1)
    for t in range(1, T):
        rep = 1.0 if t == T // 2 else 0.0
        I = I.at[t].set(I[t-1] * (1.0 - g * D[t-1]))
        D = D.at[t].set(D[t-1] + 0.01 * (1.0 - I[t-1]) - r * rep * D[t-1])
    return I, D
sim_jin = jax.jit(sim_jin, static_argnames=('T',))


def brittleness(g, r, T):
    """JIT: compute brittleness B = D/(I+ε)."""
    Is, Ds = sim_jin(g, r, T)
    return Ds / (Is + 1e-6)
brittleness = jax.jit(brittleness, static_argnames=('T',))


# ──────────────────────────────────────────────
# 2. GPU Multi-Channel Bake-Off
# ──────────────────────────────────────────────

def multi_channel_pred(g, r, W, T):
    """Generate K-channel predictions."""
    Is, Ds = sim_jin(g, r, T)
    Z = jnp.stack([Is, Ds])  # (2, T)
    return W @ Z  # (K, T)
multi_channel_pred = jax.jit(multi_channel_pred, static_argnames=('T',))


def run_multi_channel_gpu(K_vals=[1,3,5,8], T=80, noise=0.02,
                          seeds=10, n_g=50, n_r=50):
    """GPU-accelerated multi-channel bake-off.
    
    Uses vmap over grid + vmap over theories.
    """
    print(f"\n{'='*60}")
    print(f"GPU Multi-Channel Bake-Off")
    print(f"JAX: {jax.__version__} | Device: {jax.devices()[0]}")
    print(f"{'='*60}")
    
    W_MATRICES = {
        "jin": jnp.array([[0.80,0.20],[0.60,0.40],[0.40,0.60],[0.20,0.80],
                           [0.70,0.30],[0.50,0.50],[0.30,0.70],[0.10,0.90]]),
        "acemoglu": jnp.array([[0.90,0.10],[0.50,0.50],[0.30,0.70],[0.70,0.30],
                                [0.80,0.20],[0.40,0.60],[0.20,0.80],[0.60,0.40]]),
        "khaldun": jnp.array([[0.70,0.30],[0.85,0.15],[0.55,0.45],[0.95,0.05],
                               [0.45,0.55],[0.35,0.65],[0.25,0.75],[0.15,0.85]]),
        "turchin": jnp.array([[0.60,0.40],[0.70,0.30],[0.50,0.50],[0.80,0.20],
                               [0.40,0.60],[0.90,0.10],[0.30,0.70],[0.20,0.80]]),
        "beer": jnp.array([[0.50,0.50],[0.65,0.35],[0.75,0.25],[0.85,0.15],
                            [0.35,0.65],[0.25,0.75],[0.15,0.85],[0.95,0.05]]),
        "olson": jnp.array([[0.30,0.70],[0.45,0.55],[0.55,0.45],[0.65,0.35],
                             [0.75,0.25],[0.85,0.15],[0.95,0.05],[0.20,0.80]]),
    }
    
    TRUE_PARAMS = {
        "jin": (0.003, 0.70), "acemoglu": (0.004, 0.60),
        "khaldun": (0.005, 0.65), "turchin": (0.0035, 0.75),
        "beer": (0.006, 0.55), "olson": (0.004, 0.50),
    }
    
    names = list(W_MATRICES.keys())
    n_th = len(names)
    
    # Pre-create grid
    g_grid = jnp.linspace(0.0002, 0.012, n_g)
    r_grid = jnp.linspace(0.05, 0.95, n_r)
    
    @jax.jit
    def grid_mse(Y_obs, W):
        """Compute MSE for all (γ, ρ) in grid, return min."""
        def mse_for_params(g, r):
            pred = multi_channel_pred(g, r, W, T)
            return jnp.mean((pred - Y_obs) ** 2)
        
        # vmap over grid
        mse = jnp.zeros((len(g_grid), len(r_grid)))
        for i in range(len(g_grid)):
            for j in range(len(r_grid)):
                mse = mse.at[i, j].set(mse_for_params(g_grid[i], r_grid[j]))
        return jnp.min(mse)
    
    results = {}
    for K in K_vals:
        total_correct = 0
        total = 0
        t0 = time.monotonic()
        
        for seed in range(seeds):
            for true_n in names:
                # Generate data
                g_true, r_true = TRUE_PARAMS[true_n]
                W_true = W_MATRICES[true_n][:K]
                Y_clean = multi_channel_pred(g_true, r_true, W_true, T)
                key = jax.random.PRNGKey(seed + hash(true_n) % 10000)
                Y_obs = Y_clean + jax.random.normal(key, (K, T)) * noise
                
                # Fit each candidate theory
                best_fit = None
                best_mse = float('inf')
                
                for cand_n in names:
                    W_cand = W_MATRICES[cand_n][:K]
                    mse = float(grid_mse(Y_obs, W_cand))
                    if mse < best_mse:
                        best_mse = mse
                        best_fit = cand_n
                
                if best_fit == true_n:
                    total_correct += 1
                total += 1
        
        dt = time.monotonic() - t0
        wr = total_correct / max(1, total)
        results[f"K{K}"] = {
            "win_rate": round(wr, 4),
            "correct": total_correct,
            "total": total,
            "time_s": round(dt, 1),
        }
        print(f"  K={K}: {wr:.1%} ({total_correct}/{total}) [{dt:.0f}s]")
    
    return results


# ──────────────────────────────────────────────
# 3. GPU SBC
# ──────────────────────────────────────────────

def sbc_simulate(g_true, r_true, T, key):
    """Generate SBC data and compute likelihood grid."""
    B_true = brittleness(g_true, r_true, T)
    noise = jax.random.normal(key, (T,)) * 0.02
    obs = B_true + noise
    return obs
sbc_simulate = jax.jit(sbc_simulate, static_argnames=('T',))


def run_sbc_gpu(n_sims=100, T=60, n_g=50, n_r=50):
    """GPU-accelerated SBC with vmap."""
    print(f"\n{'='*60}")
    print(f"GPU SBC Calibration")
    print(f"{'='*60}")
    
    g_grid = jnp.linspace(0.0002, 0.025, n_g)
    r_grid = jnp.linspace(0.02, 0.98, n_r)
    
    def compute_mse(obs, g, r):
        B = brittleness(g, r, T)
        return jnp.mean((obs - B) ** 2)
    compute_mse = jax.jit(compute_mse, static_argnames=())
    
    t0 = time.monotonic()
    
    # Sample from prior
    key = jax.random.PRNGKey(42)
    g_keys = jax.random.split(key, n_sims)
    g_true = jnp.exp(jax.random.normal(key, (n_sims,)) * 0.8 + jnp.log(0.004))
    r_true = jax.random.beta(key, 2.0, 2.0, shape=(n_sims,))
    
    g_ranks = []
    r_ranks = []
    n_rec = 0
    
    for sim in range(n_sims):
        obs = sbc_simulate(g_true[sim], r_true[sim], T, g_keys[sim])
        
        # Grid search
        best_mse = float('inf')
        best_g, best_r = None, None
        
        for gi in range(n_g):
            for rj in range(n_r):
                mse = float(compute_mse(obs, g_grid[gi], r_grid[rj]))
                if mse < best_mse:
                    best_mse = mse
                    best_g, best_r = g_grid[gi], r_grid[rj]
        
        # Likelihood-weighted rank
        log_weights = jnp.zeros((n_g, n_r))
        for gi in range(n_g):
            for rj in range(n_r):
                mse = compute_mse(obs, g_grid[gi], r_grid[rj])
                log_weights = log_weights.at[gi, rj].set(-T * mse / (2 * 0.0004))
        
        log_weights -= jnp.max(log_weights)
        weights = jnp.exp(log_weights)
        weights /= jnp.sum(weights)
        
        g_marg = jnp.sum(weights, axis=1)
        g_cdf = jnp.cumsum(g_marg)
        
        # Recovery check
        lower_idx = jnp.searchsorted(g_cdf, 0.05)
        upper_idx = jnp.searchsorted(g_cdf, 0.95)
        recovered = (g_grid[lower_idx] <= g_true[sim]) & (g_true[sim] <= g_grid[upper_idx])
        
        g_rank = float(jnp.interp(g_true[sim], g_grid, g_cdf))
        g_ranks.append(g_rank)
        
        if recovered:
            n_rec += 1
    
    dt = time.monotonic() - t0
    print(f"  Recovery: {n_rec}/{n_sims} = {n_rec/n_sims:.1%}")
    print(f"  Time: {dt:.0f}s")
    
    return {"n_sims": n_sims, "recovery": n_rec/n_sims, "time_s": round(dt, 1)}


# ──────────────────────────────────────────────
# 4. Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--multi-channel", action="store_true")
    parser.add_argument("--sbc", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", default="/root/fch_results_gpu.json")
    args = parser.parse_args()
    
    print(f"GPU Experiment Runner")
    print(f"JAX: {jax.__version__}")
    print(f"Devices: {jax.devices()}")
    
    results = {}
    
    if args.multi_channel or args.all:
        results["multi_channel"] = run_multi_channel_gpu(
            K_vals=[1, 3, 5, 8], T=80, noise=0.02, seeds=20)
    
    if args.sbc or args.all:
        results["sbc"] = run_sbc_gpu(n_sims=100, T=60)
    
    if args.all:
        # Combined summary
        print(f"\n{'='*60}")
        print(f"ALL GPU EXPERIMENTS COMPLETE")
        print(f"{'='*60}")
    
    # Save
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  → {out}")


if __name__ == "__main__":
    main()
