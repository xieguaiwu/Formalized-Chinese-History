"""
Yang Xiaokai inframarginal specialization SSM (Markov-switching).

Key structural claim: division of labour D undergoes DISCONTINUOUS jumps at
transaction-efficiency thresholds tau_1 < tau_2 (softened via sigmoid for
MCMC friendliness):
    autarky  (tau < tau_1):            D = 0
    partial  (tau_1 <= tau < tau_2):   D ramps
    full     (tau >= tau_2):           D = 1
    Y/L = A0 + (A1 - A0) * (1 - exp(-3 D))

Falsifiable hypothesis (spec §2.2 Theory 8): countries below tau_1 exhibit
stagnant productivity (regime-lock), above tau_2 rapid catch-up; the
regime-switching structure beats a smooth linear model (E4).
"""

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from fch.model.macro_dynamics import sim_yang
from macro.models.common import compute_waic, posterior_summary, run_mcmc

# ═══════════════════════════════════════════════════════════════════
# Data generation
# ═══════════════════════════════════════════════════════════════════

def generate_yang_data(T=150, tau_1=0.4, tau_2=0.7, noise_yl=0.05, seed=0):
    """Synthetic observations from the specialization dynamics."""
    rng = np.random.default_rng(seed)
    latent = sim_yang(T, tau_1=tau_1, tau_2=tau_2)
    tau, D, YL = latent
    obs = {
        "tau": tau + rng.normal(0.0, 0.01, size=T),
        "yl": YL + rng.normal(0.0, noise_yl, size=T),
    }
    return obs, latent


# ═══════════════════════════════════════════════════════════════════
# SSM
# ═══════════════════════════════════════════════════════════════════

def _soft_regime(tau, tau_1, tau_2, sharpness):
    """Continuous relaxation of the discrete regime indicators."""
    p1 = 1.0 / (1.0 + jnp.exp(-sharpness * (tau - tau_1)))
    p2 = 1.0 / (1.0 + jnp.exp(-sharpness * (tau - tau_2)))
    d = p2 + (p1 - p2) * (tau - tau_1) / jnp.maximum(tau_2 - tau_1, 1e-6)
    return jnp.clip(d, 0.0, 1.0)


def model_yang(obs_tau, obs_yl):
    """Yang inframarginal SSM with soft regime switching.

    Args:
        obs_tau: transaction efficiency proxy (KOF-like) (T,)
        obs_yl: labour productivity (T,)
    """
    tau_1 = numpyro.sample("tau_1", dist.Uniform(0.15, 0.6))
    tau_2 = numpyro.sample("tau_2", dist.Uniform(0.55, 0.95))
    numpyro.factor("tau_order", -10.0 * jnp.maximum(tau_1 - tau_2, 0.0))
    sharpness = numpyro.sample("sharpness", dist.HalfNormal(30.0))
    beta = numpyro.sample("beta", dist.HalfNormal(2.0))
    A0 = numpyro.sample("A0", dist.HalfNormal(1.5))
    A1 = numpyro.sample("A1", dist.HalfNormal(3.0))

    sigma_yl = numpyro.sample("sigma_yl", dist.HalfNormal(0.1))

    # Regime-switching division of labour from observed tau
    D = _soft_regime(obs_tau, tau_1, tau_2, sharpness)
    YL_pred = A0 + (A1 - A0) * (1.0 - jnp.exp(-3.0 * D)) ** beta

    numpyro.sample("obs_yl", dist.Normal(YL_pred, sigma_yl), obs=obs_yl)


# ═══════════════════════════════════════════════════════════════════
# Recovery test
# ═══════════════════════════════════════════════════════════════════

def run_recovery_test(T=150, tau_1_true=0.4, tau_2_true=0.7, warmup=400,
                      samples=400, timeout=600, seed=42, quiet=False):
    """Fit the Yang SSM and check threshold recovery."""
    obs, latent = generate_yang_data(T=T, tau_1=tau_1_true, tau_2=tau_2_true,
                                     seed=seed)
    args = (obs["tau"], obs["yl"])
    m, dt = run_mcmc(model_yang, args, warmup=warmup, samples=samples,
                     timeout=timeout, seed=seed)
    summ = posterior_summary(m, ["tau_1", "tau_2", "A0", "A1"])

    results = {
        "T": T,
        "true": {"tau_1": tau_1_true, "tau_2": tau_2_true},
        "time_s": round(dt, 1),
        "posterior": summ,
        "recovered": {
            "tau_1": (summ["tau_1"]["lo"] <= tau_1_true + 0.08
                      and summ["tau_1"]["hi"] >= tau_1_true - 0.08),
            "tau_2": (summ["tau_2"]["lo"] <= tau_2_true + 0.08
                      and summ["tau_2"]["hi"] >= tau_2_true - 0.08),
        },
        "waic": compute_waic(m, model_yang, args, obs_names=("obs_yl",)),
    }
    if not quiet:
        for k in ("tau_1", "tau_2", "A0", "A1"):
            print(f"  {k}: posterior={summ[k]['mean']:.3f} "
                  f"[{summ[k]['lo']:.3f},{summ[k]['hi']:.3f}] "
                  f"true={results['true'].get(k, '-')} "
                  f"recovered={results['recovered'].get(k, 'n/a')}")
    return results, m
