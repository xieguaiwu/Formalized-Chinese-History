"""
Marx falling-rate-of-profit SSM with endogenous crisis regime.

Key structural edge (spec §2.2 Theory 9):
    r_t = s'_t / (c/v_t + 1)
    (c/v)_t = (c/v)_{t-1} * (1 + gamma_tech) - rho * r_{t-1}
    crisis: if r_t < r_threshold -> (c/v) *= 0.7 (capital devaluation)

Falsifiable hypothesis: the posterior of gamma_tech (the upward drift of
the organic composition of capital) should be POSITIVE — detectable
independent of cyclical fluctuations (E5).
"""

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from fch.model.macro_dynamics import sim_marx
from macro.models.common import compute_waic, posterior_summary, run_mcmc

# ═══════════════════════════════════════════════════════════════════
# Data generation
# ═══════════════════════════════════════════════════════════════════

def generate_marx_data(T=120, gamma_tech=0.015, noise_r=0.004, noise_cv=0.05,
                       seed=0):
    """Synthetic observations from the falling-rate-of-profit dynamics."""
    rng = np.random.default_rng(seed)
    latent = sim_marx(T, gamma_tech=gamma_tech)
    cv, r, sp, KY = latent
    obs = {
        "r": r + rng.normal(0.0, noise_r, size=T),
        "cv": cv + rng.normal(0.0, noise_cv, size=T),
    }
    return obs, latent


# ═══════════════════════════════════════════════════════════════════
# SSM
# ═══════════════════════════════════════════════════════════════════

def model_marx(obs_r, obs_cv):
    """Marxian SSM: c/v drift -> falling r, with soft crisis reset.

    Args:
        obs_r: profit rate (T,)
        obs_cv: organic composition proxy (K/Y-like) (T,)
    """
    T = obs_r.shape[0]

    gamma_tech = numpyro.sample("gamma_tech", dist.HalfNormal(0.03))
    rho = numpyro.sample("rho", dist.HalfNormal(0.1))
    eta = numpyro.sample("eta", dist.HalfNormal(0.05))
    s0 = numpyro.sample("s0", dist.Beta(6.0, 4.0))       # ~0.6
    r_threshold = numpyro.sample("r_threshold", dist.Uniform(0.02, 0.08))
    crisis_reset = numpyro.sample("crisis_reset", dist.Beta(8.0, 4.0))  # ~0.7

    sigma_r = numpyro.sample("sigma_r", dist.HalfNormal(0.01))
    sigma_cv = numpyro.sample("sigma_cv", dist.HalfNormal(0.1))

    cv = numpyro.sample("cv0", dist.LogNormal(jnp.log(3.0), 0.2))
    sp = s0
    r = numpyro.sample("r0", dist.Normal(sp / (cv + 1.0), 0.01), obs=obs_r[0])

    for t in range(1, T):
        # Organic composition: upward drift minus profit-rate relief
        cv_t_raw = cv * (1.0 + gamma_tech) - rho * r
        # Endogenous crisis: capital devaluation when profit rate too low
        crisis = (r < r_threshold).astype(jnp.float32)
        cv_t = cv_t_raw * (1.0 - (1.0 - crisis_reset) * crisis)
        # Rate of surplus value adjusts toward target
        sp_t = sp + eta * (1.0 - r / 0.10)
        r_t = sp_t / (cv_t + 1.0)

        cv_t_obs = numpyro.sample(f"cv_{t}", dist.Normal(cv_t, sigma_cv),
                                  obs=obs_cv[t])
        r_t_obs = numpyro.sample(f"r_{t}", dist.Normal(r_t, sigma_r),
                                 obs=obs_r[t])
        cv, sp, r = cv_t_obs, sp_t, r_t_obs


# ═══════════════════════════════════════════════════════════════════
# Recovery test
# ═══════════════════════════════════════════════════════════════════

def run_recovery_test(T=120, gamma_true=0.015, warmup=400, samples=400,
                      timeout=600, seed=42, quiet=False):
    """Fit the Marxian SSM; check gamma_tech > 0 and near true value."""
    obs, latent = generate_marx_data(T=T, gamma_tech=gamma_true, seed=seed)
    args = (obs["r"], obs["cv"])
    m, dt = run_mcmc(model_marx, args, warmup=warmup, samples=samples,
                     timeout=timeout, seed=seed)
    summ = posterior_summary(m, ["gamma_tech", "rho", "crisis_reset"])

    results = {
        "T": T,
        "gamma_true": gamma_true,
        "time_s": round(dt, 1),
        "posterior": summ,
        "gamma_positive": summ["gamma_tech"]["lo"] > 0.0,
        "recovered": (summ["gamma_tech"]["lo"] <= gamma_true + 0.01
                      and summ["gamma_tech"]["hi"] >= gamma_true - 0.005),
        "waic": compute_waic(m, model_marx, args, obs_names=("obs_r",)),
    }
    if not quiet:
        print(f"  gamma_tech: posterior={summ['gamma_tech']['mean']:.4f} "
              f"[{summ['gamma_tech']['lo']:.4f},{summ['gamma_tech']['hi']:.4f}] "
              f"true={gamma_true} positive={results['gamma_positive']} "
              f"recovered={results['recovered']}")
        for k in ("rho", "crisis_reset"):
            print(f"  {k}: posterior={summ[k]['mean']:.3f} "
                  f"[{summ[k]['lo']:.3f},{summ[k]['hi']:.3f}]")
    return results, m
