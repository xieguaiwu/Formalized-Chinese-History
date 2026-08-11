"""
Pasinetti (1962) Cambridge equation SSM.

Key structural claim: the profit rate is determined SOLELY by the growth
rate and capitalists' savings propensity — no production function needed:
    r_t = g_t / s_K

Falsifiable hypothesis (spec §2.2 Theory 6): in synthetic Pasinetti data
the posterior of s_K recovers its true value under the Cambridge equation,
and the equation fits with tighter intervals than a marginal-productivity
alternative (tested in the E2/E3 bakeoff).
"""

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from fch.model.macro_dynamics import sim_pasinetti
from macro.models.common import compute_waic, posterior_summary, run_mcmc

# ═══════════════════════════════════════════════════════════════════
# Data generation
# ═══════════════════════════════════════════════════════════════════

def generate_pasinetti_data(T=80, s_K=0.25, noise_r=0.005, noise_g=0.002,
                            seed=0):
    """Synthetic observations from the Cambridge equation dynamics."""
    rng = np.random.default_rng(seed)
    latent = sim_pasinetti(T, s_K=s_K)
    r, g, sk, KY = latent
    obs = {
        "r": r + rng.normal(0.0, noise_r, size=T),
        "g": g + rng.normal(0.0, noise_g, size=T),
    }
    return obs, latent


# ═══════════════════════════════════════════════════════════════════
# SSM
# ═══════════════════════════════════════════════════════════════════

def model_pasinetti(obs_r, obs_g):
    """Pasinetti SSM: r = g / s_K with observation noise on both channels.

    Only ONE structural parameter (s_K) is inferred — the theory's
    parsimony is its signature: no production function parameters.
    """
    T = obs_r.shape[0]

    s_K = numpyro.sample("s_K", dist.Beta(3.0, 9.0))     # ~0.25
    sigma_r = numpyro.sample("sigma_r", dist.HalfNormal(0.01))
    sigma_g = numpyro.sample("sigma_g", dist.HalfNormal(0.01))

    # Growth process (observed; the Cambridge equation then pins down r)
    g_prev = numpyro.sample("g_0", dist.Normal(0.02, 0.01), obs=obs_g[0])
    for t in range(T):
        if t > 0:
            g_t = numpyro.sample(
                f"g_{t}",
                dist.Normal(0.9 * g_prev + 0.002, sigma_g),
                obs=obs_g[t],
            )
        else:
            g_t = g_prev
        r_pred = g_t / jnp.maximum(s_K, 1e-6)
        numpyro.sample(f"r_{t}", dist.Normal(r_pred, sigma_r), obs=obs_r[t])
        g_prev = g_t


# ═══════════════════════════════════════════════════════════════════
# Recovery test
# ═══════════════════════════════════════════════════════════════════

def run_recovery_test(T=80, s_K_true=0.25, warmup=400, samples=400,
                      timeout=600, seed=42, quiet=False):
    """Fit the Pasinetti SSM and check s_K recovery."""
    obs, latent = generate_pasinetti_data(T=T, s_K=s_K_true, seed=seed)
    args = (obs["r"], obs["g"])
    m, dt = run_mcmc(model_pasinetti, args, warmup=warmup, samples=samples,
                     timeout=timeout, seed=seed)
    summ = posterior_summary(m, ["s_K"])

    results = {
        "T": T,
        "s_K_true": s_K_true,
        "time_s": round(dt, 1),
        "posterior": summ,
        "recovered": (summ["s_K"]["lo"] <= s_K_true + 0.03
                      and summ["s_K"]["hi"] >= s_K_true - 0.03),
        "waic": compute_waic(m, model_pasinetti, args,
                             obs_names=("obs_r",)),
    }
    if not quiet:
        print(f"  s_K: posterior={summ['s_K']['mean']:.3f} "
              f"[{summ['s_K']['lo']:.3f},{summ['s_K']['hi']:.3f}] "
              f"true={s_K_true} recovered={results['recovered']}")
    return results, m
