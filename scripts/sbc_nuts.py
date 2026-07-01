"""
SBC NUTS Calibration — NumPyro HMC for Jin 2D SSM
==================================================
Simulation-Based Calibration using NumPyro NUTS (not grid search).

Prior: γ ~ LogNormal(log(0.004), 0.8), ρ ~ Beta(2, 2)

For each simulation:
  a. Sample γ, ρ from prior
  b. Generate T=60 Jin model synthetic data, σ=0.02
  c. Fit posterior with NUTS (200 warmup, 200 samples, 1 chain)
  d. Compute rank (quantile) of γ_true in posterior samples

Run 30 simulations, compute recovery rate and KS uniformity test.

Usage (on server):
  python3 /root/fch_scripts/sbc_nuts.py
"""

import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness

import jax
import jax.numpy as jnp
import numpy as np

import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

# ──────────────────────────────────────────────
# 0. Setup
# ──────────────────────────────────────────────

# Use GPU
numpyro.set_platform('gpu')
numpyro.set_host_device_count(1)

print(f"JAX version: {jax.__version__}")
print(f"NumPyro version: {numpyro.__version__}")
print(f"Devices: {jax.devices()}")
print(f"Platform: gpu")  # numpyro.set_platform('gpu') called above

# ──────────────────────────────────────────────
# 1. Priors + Data Generation (NumPy, not JAX)
# ──────────────────────────────────────────────

def sample_prior_np(rng: np.random.Generator):
    """Sample from SBC priors (numpy version, for truth generation).
    γ ~ LogNormal(log(0.004), 0.8) → median 0.004, 95% in [0.0008, 0.019]
    ρ ~ Beta(2, 2) → centered at 0.5, 95% in [0.09, 0.91]
    """
    gamma = float(np.exp(rng.normal(np.log(0.004), 0.8)))
    rho = float(rng.beta(2, 2))
    return gamma, rho


def simulate_jin_np(gamma, rho, T, rt):
    """Jin dynamics (numpy version, for truth generation). Returns brittleness B."""
    I, D = np.zeros(T), np.zeros(T)
    I[0], D[0] = 0.9, 0.1
    for t in range(T - 1):
        repair = 1.0 if t == rt else 0.0
        I[t + 1] = I[t] * (1.0 - gamma * D[t])
        D[t + 1] = D[t] + 0.01 * (1.0 - I[t]) - rho * repair * D[t]
    return D / (I + 1e-6)


# ──────────────────────────────────────────────
# 2. NumPyro Model (JAX-traced)
# ──────────────────────────────────────────────

def jin_model_nuts(obs=None, T=60, rt=30, sigma=0.02):
    """NumPyro probabilistic model for Jin SSM with NUTS."""
    # Priors
    gamma = numpyro.sample('gamma', dist.LogNormal(jnp.log(0.004), 0.8))
    rho = numpyro.sample('rho', dist.Beta(2.0, 2.0))

    # Jin dynamics via jax.lax.scan
    def step(carry, t):
        I_t, D_t = carry
        repair = jnp.where(t == rt, 1.0, 0.0)
        I_next = I_t * (1.0 - gamma * D_t)
        D_next = D_t + 0.01 * (1.0 - I_t) - rho * repair * D_t
        B_t = D_t / (I_t + 1e-6)
        return (I_next, D_next), B_t

    init = (jnp.array(0.9), jnp.array(0.1))
    _, B = jax.lax.scan(step, init, jnp.arange(T))

    # Observation likelihood
    with numpyro.plate("n", T):
        numpyro.sample('obs', dist.Normal(B, sigma), obs=obs)


# ──────────────────────────────────────────────
# 3. NUTS Fitting (single simulation)
# ──────────────────────────────────────────────

def fit_nuts(obs, rng_key, T=60, rt=30, sigma=0.02,
             warmup=200, samples=200):
    """Fit Jin model with NUTS, return posterior samples dict."""
    kernel = NUTS(jin_model_nuts)
    mcmc = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=1,
        progress_bar=False,
        chain_method='sequential',
    )
    mcmc.run(rng_key, obs=obs, T=T, rt=rt, sigma=sigma)
    # Get samples as dict
    posterior = mcmc.get_samples()
    return {
        'gamma': np.array(posterior['gamma']),
        'rho': np.array(posterior['rho']),
    }


def compute_rank(samples, true_val):
    """Compute empirical CDF of true_val in posterior samples.
    Returns fraction of samples less than true_val → should be Uniform(0,1) under correct inference.
    """
    n_less = np.sum(samples < true_val)
    rank = n_less / len(samples)
    return float(np.clip(rank, 1e-6, 1 - 1e-6))


def check_recovery(rank, alpha=0.05):
    """Check if 90% posterior interval contains true value.
    Equivalent to: alpha/2 < rank < 1 - alpha/2
    """
    return float(alpha / 2) < rank < float(1.0 - alpha / 2)


# ──────────────────────────────────────────────
# 4. SBC Runner
# ──────────────────────────────────────────────

def run_sbc(n_sims: int = 30, T: int = 60, noise: float = 0.02,
            warmup: int = 200, samples: int = 200) -> dict:
    """Run full SBC with NUTS."""
    from scipy.stats import kstest

    t0 = time.monotonic()
    rt = T // 2  # repair point

    gamma_ranks = []
    rho_ranks = []
    n_recovered = 0
    n_ok = 0
    fails = 0
    sim_details = []

    for sim in range(n_sims):
        sim_start = time.monotonic()

        # Sample truth from prior (numpy)
        rng = np.random.default_rng(sim * 2000 + 1000)
        gamma_true, rho_true = sample_prior_np(rng)

        # Generate synthetic data (numpy)
        B_true = simulate_jin_np(gamma_true, rho_true, T, rt)
        rng2 = np.random.default_rng(sim * 2000 + 3000)
        obs = B_true + rng2.normal(0, noise, T)

        # Fit with NUTS
        try:
            rng_key = jax.random.PRNGKey(sim * 2 + 1000)
            post = fit_nuts(obs, rng_key, T=T, rt=rt, sigma=noise,
                           warmup=warmup, samples=samples)

            # Compute ranks
            g_rank = compute_rank(post['gamma'], gamma_true)
            r_rank = compute_rank(post['rho'], rho_true)
            gamma_ranks.append(g_rank)
            rho_ranks.append(r_rank)

            recovered = check_recovery(g_rank)
            if recovered:
                n_recovered += 1
            n_ok += 1

            dt_sim = time.monotonic() - sim_start
            sim_details.append({
                "sim": sim,
                "gamma_true": round(gamma_true, 6),
                "rho_true": round(rho_true, 4),
                "gamma_rank": round(g_rank, 4),
                "rho_rank": round(r_rank, 4),
                "recovered": bool(recovered),
                "time_s": round(dt_sim, 1),
                "gamma_post_mean": round(float(np.mean(post['gamma'])), 6),
                "rho_post_mean": round(float(np.mean(post['rho'])), 4),
            })

            print(f"  [sim {sim:3d}] γ_t={gamma_true:.5f} ρ_t={rho_true:.3f} "
                  f"rk_γ={g_rank:.3f} rk_ρ={r_rank:.3f} "
                  f"{'✓' if recovered else '✗'} "
                  f"γ̂={np.mean(post['gamma']):.5f} [{dt_sim:.0f}s]")

        except Exception as e:
            fails += 1
            print(f"  [sim {sim:3d}] FAILED: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            continue

    dt = time.monotonic() - t0

    # KS tests for uniformity
    if len(gamma_ranks) > 5:
        ks_g = kstest(gamma_ranks, 'uniform')
        ks_r = kstest(rho_ranks, 'uniform')
    else:
        ks_g = (np.nan, np.nan)
        ks_r = (np.nan, np.nan)

    recovery_rate = n_recovered / max(1, n_ok)

    result = {
        "method": "NumPyro NUTS",
        "config": {
            "n_sims_planned": n_sims,
            "n_completed": n_ok,
            "failures": fails,
            "T": T,
            "rt": rt,
            "noise": noise,
            "warmup": warmup,
            "samples": samples,
            "gamma_prior": "LogNormal(log(0.004), 0.8)",
            "rho_prior": "Beta(2,2)",
        },
        "recovery_rate": round(recovery_rate, 4),
        "n_recovered": n_recovered,
        "n_total": n_ok,
        "gamma_ks_stat": round(float(ks_g[0]), 4) if not np.isnan(ks_g[0]) else None,
        "gamma_ks_p": round(float(ks_g[1]), 4) if not np.isnan(ks_g[1]) else None,
        "gamma_pass": bool(ks_g[1] > 0.05) if not np.isnan(ks_g[1]) else None,
        "rho_ks_stat": round(float(ks_r[0]), 4) if not np.isnan(ks_r[0]) else None,
        "rho_ks_p": round(float(ks_r[1]), 4) if not np.isnan(ks_r[1]) else None,
        "rho_pass": bool(ks_r[1] > 0.05) if not np.isnan(ks_r[1]) else None,
        "time_s": round(dt, 1),
        "gamma_ranks": [round(r, 4) for r in gamma_ranks],
        "rho_ranks": [round(r, 4) for r in rho_ranks],
        "sim_details": sim_details,
    }

    return result


# ──────────────────────────────────────────────
# 5. Main
# ──────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-sims", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--output", type=str,
                        default="/root/fch_results/sbc_nuts.json")
    args = parser.parse_args()

    print("=" * 60)
    print("  SBC NUTS Calibration — Jin 2D SSM")
    print("  Method: NumPyro NUTS (HMC)")
    print("=" * 60)
    print(f"  Prior:  γ ~ LogNormal(log(0.004), 0.8)")
    print(f"          ρ ~ Beta(2, 2)")
    print(f"  Config: T=60, σ=0.02, warmup={args.warmup}, samples={args.samples}")
    print(f"  Sims:   {args.n_sims}")
    print()

    result = run_sbc(
        n_sims=args.n_sims,
        T=60,
        noise=0.02,
        warmup=args.warmup,
        samples=args.samples,
    )

    print()
    print("=" * 60)
    print("  SBC RESULTS — NumPyro NUTS")
    print("=" * 60)
    print(f"  Completed:    {result['n_total']}/{result['config']['n_sims_planned']}")
    print(f"  Failures:     {result['config']['failures']}")
    print(f"  Recovery:     {result['n_recovered']}/{result['n_total']} = {result['recovery_rate']:.1%}")
    print(f"  γ KS (NUTS):  D={result['gamma_ks_stat']}, p={result['gamma_ks_p']} "
          f"{'✅' if result['gamma_pass'] else '❌' if result['gamma_pass'] is False else '?'}")
    print(f"  ρ KS (NUTS):  D={result['rho_ks_stat']}, p={result['rho_ks_p']} "
          f"{'✅' if result['rho_pass'] else '❌' if result['rho_pass'] is False else '?'}")
    print(f"  Time:         {result['time_s']:.0f}s")

    # Compare with grid results
    print(f"\n  Comparison (from grid search):")
    print(f"    Grid search:   100 sims, 91% rec, γ KS p=0.0221 ❌")
    print(f"    This (NUTS):   {result['n_total']} sims, {result['recovery_rate']:.0%} rec, "
          f"γ KS p={result['gamma_ks_p']}")

    # Save
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n  → {out_path}")

    return result


if __name__ == "__main__":
    main()
