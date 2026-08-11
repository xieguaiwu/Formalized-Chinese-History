"""
Kaldor (1955/56) growth-distribution SSM.

Key structural edge (INVERTED vs marginal-productivity theory):
investment demand determines the profit share:
    (P/Y)_t = (I/Y)_t / (s_P - s_W) - s_W / (s_P - s_W)

Falsifiable hypothesis (spec §2.2 Theory 5): in synthetic Kaldor data the
posterior of alpha_1 (investment responding to past profitability) covers
its true value and the implied share equation recovers the savings rates.
"""

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from fch.model.macro_dynamics import sim_kaldor
from macro.models.common import compute_waic, posterior_summary, run_mcmc

# ═══════════════════════════════════════════════════════════════════
# Data generation
# ═══════════════════════════════════════════════════════════════════

def generate_kaldor_data(T=80, noise_py=0.01, noise_iy=0.01, seed=0):
    """Synthetic observations from the Kaldor dynamics."""
    rng = np.random.default_rng(seed)
    latent = sim_kaldor(T)
    PY, IY, KY, g = latent
    obs = {
        "py": PY + rng.normal(0.0, noise_py, size=T),
        "iy": IY + rng.normal(0.0, noise_iy, size=T),
        "g": g + rng.normal(0.0, noise_py, size=T),
    }
    return obs, latent


# ═══════════════════════════════════════════════════════════════════
# SSM
# ═══════════════════════════════════════════════════════════════════

def model_kaldor(obs_py, obs_iy, obs_g):
    """Kaldor growth-distribution SSM.

    Latent state: (P/Y, I/Y, g).
    Structural edge: I/Y -> P/Y (distribution is demand-determined).
    """
    T = obs_py.shape[0]

    # Structural parameters
    s_P = numpyro.sample("s_P", dist.Beta(3.0, 7.0))       # ~0.30
    s_W = numpyro.sample("s_W", dist.Beta(1.0, 15.0))      # ~0.06, near zero
    alpha_0 = numpyro.sample("alpha_0", dist.HalfNormal(0.1))
    alpha_1 = numpyro.sample("alpha_1", dist.Beta(2.0, 6.0))  # ~0.2

    sigma_py = numpyro.sample("sigma_py", dist.HalfNormal(0.02))
    sigma_iy = numpyro.sample("sigma_iy", dist.HalfNormal(0.02))
    sigma_g = numpyro.sample("sigma_g", dist.HalfNormal(0.02))

    py0 = numpyro.sample("py0", dist.Normal(0.25, 0.05))

    py = py0
    numpyro.sample("iy_0", dist.Normal(0.10, 0.02), obs=obs_iy[0])
    numpyro.sample("g_0", dist.Normal(0.02, 0.01), obs=obs_g[0])

    for t in range(1, T):
        # Investment demand responds to past profitability
        iy_t = numpyro.sample(
            f"iy_{t}",
            dist.Normal(alpha_0 + alpha_1 * py, sigma_iy),
            obs=obs_iy[t],
        )
        # Distribution: profit share determined by investment (Kaldor edge)
        py_t = numpyro.sample(
            f"py_{t}",
            dist.Normal((iy_t - s_W) / jnp.maximum(s_P - s_W, 1e-6),
                        sigma_py),
            obs=obs_py[t],
        )
        # Growth (Cambridge equation flavour)
        numpyro.sample(
            f"g_{t}",
            dist.Normal(0.02 + 0.05 * (py_t - 0.25), sigma_g),
            obs=obs_g[t],
        )
        py = py_t


# ═══════════════════════════════════════════════════════════════════
# Recovery test
# ═══════════════════════════════════════════════════════════════════

def run_recovery_test(T=80, warmup=400, samples=400, timeout=600, seed=42,
                      quiet=False):
    """Fit the Kaldor SSM on synthetic data and check parameter recovery."""
    obs, latent = generate_kaldor_data(T=T, seed=seed)
    args = (obs["py"], obs["iy"], obs["g"])
    m, dt = run_mcmc(model_kaldor, args, warmup=warmup, samples=samples,
                     timeout=timeout, seed=seed)
    summ = posterior_summary(m, ["s_P", "s_W", "alpha_0", "alpha_1"])

    true = {"s_P": 0.30, "s_W": 0.0, "alpha_0": 0.10, "alpha_1": 0.20}
    results = {
        "T": T,
        "time_s": round(dt, 1),
        "posterior": summ,
        "true": true,
        "recovered": {
            k: (summ[k]["lo"] <= true[k] + 0.05 and summ[k]["hi"] >= true[k] - 0.05)
            for k in true if k in summ
        },
        "waic": compute_waic(m, model_kaldor, args, obs_names=("obs_iy",)),
    }
    if not quiet:
        for k in true:
            print(f"  {k}: posterior={summ[k]['mean']:.3f} "
                  f"[{summ[k]['lo']:.3f},{summ[k]['hi']:.3f}] true={true[k]} "
                  f"recovered={results['recovered'][k]}")
    return results, m
