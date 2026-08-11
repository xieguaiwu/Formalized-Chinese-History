"""
Sraffa (1960) wage-profit frontier SSM (reduced form).

Key structural claim: NO aggregate production function and NO marginal
product of capital. The profit rate r determines the wage through the
wage-profit frontier:
    w(r) = w_max * (1 - r / R_max)

Falsifiable hypothesis (spec §2.2 Theory 7, nested test E3): a
wage-profit-frontier model should be non-inferior (WAIC) to a
marginal-productivity model when both are fitted to the same data —
the MPK edge is not empirically necessary.
"""

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from fch.model.macro_dynamics import sim_sraffa
from macro.models.common import compute_waic, posterior_summary, run_mcmc

# ═══════════════════════════════════════════════════════════════════
# Data generation
# ═══════════════════════════════════════════════════════════════════

def generate_sraffa_data(T=80, R_max=0.25, w_max=1.0, r_0=0.05,
                         noise_r=0.005, noise_w=0.02, seed=0):
    """Synthetic observations from the wage-profit frontier."""
    rng = np.random.default_rng(seed)
    latent = sim_sraffa(T, R_max=R_max, w_max=w_max, r_0=r_0)
    r, w = latent
    obs = {
        "r": r + rng.normal(0.0, noise_r, size=T),
        "w": w + rng.normal(0.0, noise_w, size=T),
    }
    return obs, latent


# ═══════════════════════════════════════════════════════════════════
# SSM
# ═══════════════════════════════════════════════════════════════════

def model_sraffa(obs_r, obs_w):
    """Sraffian wage-profit frontier SSM (reduced form).

    Latent state: (r, w). r follows a drift; w is pinned by the frontier
    w = w_max * (1 - r / R_max). No production function parameters.
    """
    T = obs_r.shape[0]

    R_max = numpyro.sample("R_max", dist.HalfNormal(0.2))
    w_max = numpyro.sample("w_max", dist.HalfNormal(1.0))
    r_drift = numpyro.sample("r_drift", dist.HalfNormal(0.005))

    sigma_r = numpyro.sample("sigma_r", dist.HalfNormal(0.01))
    sigma_w = numpyro.sample("sigma_w", dist.HalfNormal(0.03))

    r0 = numpyro.sample("r0", dist.Normal(0.05, 0.02))
    r = r0
    for t in range(T):
        if t > 0:
            r_t = numpyro.sample(
                f"r_{t}",
                dist.Normal(jnp.minimum(r + r_drift, R_max * 0.98), sigma_r),
                obs=obs_r[t],
            )
        else:
            r_t = numpyro.sample("r_0", dist.Normal(r0, sigma_r), obs=obs_r[0])
        # Wage-profit frontier: the Sraffian signature edge
        w_pred = w_max * (1.0 - r_t / jnp.maximum(R_max, 1e-6))
        numpyro.sample(f"w_{t}", dist.Normal(w_pred, sigma_w), obs=obs_w[t])
        r = r_t


# ═══════════════════════════════════════════════════════════════════
# Recovery test
# ═══════════════════════════════════════════════════════════════════

def run_recovery_test(T=80, R_max_true=0.25, w_max_true=1.0, warmup=400,
                      samples=400, timeout=600, seed=42, quiet=False):
    """Fit the Sraffian SSM and check frontier parameter recovery."""
    obs, latent = generate_sraffa_data(T=T, R_max=R_max_true, w_max=w_max_true,
                                       seed=seed)
    args = (obs["r"], obs["w"])
    m, dt = run_mcmc(model_sraffa, args, warmup=warmup, samples=samples,
                     timeout=timeout, seed=seed)
    summ = posterior_summary(m, ["R_max", "w_max"])

    results = {
        "T": T,
        "true": {"R_max": R_max_true, "w_max": w_max_true},
        "time_s": round(dt, 1),
        "posterior": summ,
        "recovered": {
            "R_max": (summ["R_max"]["lo"] <= R_max_true + 0.03
                      and summ["R_max"]["hi"] >= R_max_true - 0.03),
            "w_max": (summ["w_max"]["lo"] <= w_max_true + 0.1
                      and summ["w_max"]["hi"] >= w_max_true - 0.1),
        },
        "waic": compute_waic(m, model_sraffa, args, obs_names=("obs_r",)),
    }
    if not quiet:
        for k in ("R_max", "w_max"):
            print(f"  {k}: posterior={summ[k]['mean']:.3f} "
                  f"[{summ[k]['lo']:.3f},{summ[k]['hi']:.3f}] "
                  f"true={results['true'][k]} recovered={results['recovered'][k]}")
    return results, m
