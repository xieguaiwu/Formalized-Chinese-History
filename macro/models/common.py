"""
Shared MCMC / WAIC infrastructure for macro theory SSMs.

Centralises the timeout-protected NUTS runner and proper WAIC computation
used by all macro model files (allen, kaldor, pasinetti, sraffa, yang, marx).
"""

from __future__ import annotations

import signal as _sig
import time

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer import MCMC, NUTS, init_to_median, log_likelihood

_sig.signal(_sig.SIGALRM, lambda s, f: exec("raise TimeoutError('MCMC timeout')"))


def run_mcmc(model_fn, args, kwargs=None, warmup=400, samples=400,
             timeout=900, seed=42, num_chains=1):
    """Run NUTS MCMC with SIGALRM timeout protection.

    Args:
        model_fn: NumPyro model.
        args: positional model args.
        kwargs: keyword model args.
        warmup, samples: MCMC counts.
        timeout: seconds before SIGALRM raises TimeoutError.
        seed: RNG seed.
        num_chains: chains (1 default; >1 for R-hat diagnostics).

    Returns:
        (mcmc, elapsed_seconds)
    """
    kernel = NUTS(model_fn, init_strategy=init_to_median())
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=samples,
                num_chains=num_chains, progress_bar=False)
    t0 = time.monotonic()
    _sig.alarm(timeout)
    try:
        mcmc.run(jax.random.PRNGKey(seed), *args, **(kwargs or {}))
        _sig.alarm(0)
    except BaseException:
        _sig.alarm(0)
        raise
    dt = time.monotonic() - t0
    jax.clear_caches()
    return mcmc, dt


def compute_waic(mcmc, model_fn, args, kwargs=None, obs_names=None):
    """Proper WAIC via per-point log-likelihood (Gelman et al. 2014).

    WAIC = -2 * (lppd - p_waic), where
      lppd   = sum_t log(mean_s p(y_t | theta_s))
      p_waic = sum_t var_s(log p(y_t | theta_s))

    Lower is better. Returns None if no observation sites are found.
    """
    samples = mcmc.get_samples()
    out = log_likelihood(model_fn, samples, *args, **(kwargs or {}))
    if obs_names is None:
        keys = list(out.keys())
    else:
        keys = [k for k in obs_names if k in out]
        if not keys:
            # Models with per-timestep observation sites (iy_0, r_1, ...)
            # have no aggregated obs_* site; fall back to all sites.
            keys = list(out.keys())

    total_lppd = 0.0
    total_p = 0.0
    n_obs = 0
    for name in keys:
        if name not in out:
            continue
        ll = np.asarray(out[name])
        if ll.ndim == 1:
            # Per-timestep observation site: shape (num_samples,)
            ll = ll.reshape(-1, 1)
        if ll.ndim < 2 or ll.shape[1] == 0:
            continue
        log_max = ll.max(axis=0, keepdims=True)
        log_mean = np.log(np.mean(np.exp(ll - log_max), axis=0)) + log_max[0]
        var_s = np.var(ll, axis=0)
        total_lppd += float(log_mean.sum())
        total_p += float(var_s.sum())
        n_obs += ll.shape[1]
    if n_obs == 0:
        return None
    return -2.0 * (total_lppd - total_p)


def posterior_summary(mcmc, params, ci=(5, 95)):
    """Compact posterior summary for a list of parameter names.

    Returns dict: {param: {"mean": ..., "lo": ..., "hi": ...}}.
    """
    samples = mcmc.get_samples()
    out = {}
    for p in params:
        if p not in samples:
            continue
        v = jnp.asarray(samples[p]).reshape(-1)
        out[p] = {
            "mean": float(v.mean()),
            "lo": float(jnp.percentile(v, ci[0])),
            "hi": float(jnp.percentile(v, ci[1])),
        }
    return out
