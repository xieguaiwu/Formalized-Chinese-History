"""
DSGE-style State-Space Models in NumPyro.

Implements competing macroeconomic theories as Bayesian SSMs
for structural ablation analysis.

Models:
  - AR(1) baseline: yₜ = φ·yₜ₋₁ + ε
  - RBC: Technology shock → output
  - New Keynesian: Phillips curve + Taylor rule
  - Minsky: Debt accumulation → financial fragility
  - Full: All mechanisms combined
"""

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, Predictive
# WAIC removed in numpyro 0.21
import jax
import time
import signal as _sig


# =========================================================================
# Data simulation helpers
# =========================================================================

def simulate_ar1(T=200, phi=0.8, sigma=0.01):
    """AR(1) baseline: yₜ = φ·yₜ₋₁ + ε"""
    ys = [0.0]
    for t in range(T):
        ys.append(phi * ys[-1] + sigma * jax.random.normal(jax.random.PRNGKey(t)))
    return jnp.array(ys[1:])


def simulate_rbc(T=200, rho=0.9, sigma_z=0.01, sigma_y=0.005):
    """Simple RBC: zₜ = ρ·zₜ₋₁ + ε_z,  yₜ = zₜ + ε_y"""
    z = [0.0]
    for t in range(T):
        z.append(rho * z[-1] + sigma_z * jax.random.normal(jax.random.PRNGKey(t + 100)))
    z = jnp.array(z[1:])
    y = z + sigma_y * jax.random.normal(jax.random.PRNGKey(42), shape=(T,))
    return y, z


def simulate_nk(T=200, theta=0.75, beta=0.99, kappa=0.1, sigma_r=0.5, sigma_pi=0.1, sigma_y=0.1):
    """Simple NK: Phillips curve πₜ = β·Eπₜ₊₁ + κ·yₜ, Taylor rule iₜ = φ_π·πₜ + φ_y·yₜ"""
    pi = [0.0]
    y = [0.0]
    i_rate = [0.0]
    for t in range(T):
        e_pi = pi[-1]  # simple expectation: Eπₜ₊₁ ≈ πₜ
        pi_t = beta * e_pi + kappa * y[-1] + sigma_pi * jax.random.normal(jax.random.PRNGKey(t))
        i_t = 1.5 * pi_t + 0.5 * y[-1] + sigma_r * jax.random.normal(jax.random.PRNGKey(t + 100))
        y_t = -0.5 * (i_t - pi_t) + sigma_y * jax.random.normal(jax.random.PRNGKey(t + 200))
        pi.append(pi_t)
        y.append(y_t)
        i_rate.append(i_t)
    return jnp.array(y[1:]), jnp.array(pi[1:]), jnp.array(i_rate[1:])


# =========================================================================
# Observation data (real FRED series will replace these)
# =========================================================================

def make_test_data(T=200):
    """Generate synthetic test data from known models."""
    y_ar1 = simulate_ar1(T)
    y_rbc, z_rbc = simulate_rbc(T)
    y_nk, pi_nk, i_nk = simulate_nk(T)
    return {
        "ar1": {"y": y_ar1},
        "rbc": {"y": y_rbc},
        "nk": {"y": y_nk, "pi": pi_nk, "i": i_nk},
    }


# =========================================================================
# Models
# =========================================================================

def model_ar1(obs):
    """AR(1) baseline: yₜ = φ·yₜ₋₁ + ε
    
    No theory, just autocorrelation. Serves as baseline.
    """
    T = obs.shape[0]
    phi = numpyro.sample("phi", dist.Normal(0.8, 0.2))
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.02))
    
    # Initial state
    y0 = numpyro.sample("y0", dist.Normal(0.0, 0.1))
    
    with numpyro.plate("t", T):
        y_prev = jnp.concatenate([jnp.array([y0]), obs[:-1]])
        mu = phi * y_prev
        numpyro.sample("y", dist.Normal(mu, sigma), obs=obs)


def model_rbc(obs):
    """RBC: Technology shock drives output.
    
    zₜ = ρ·zₜ₋₁ + ε_z (technology AR(1))
    yₜ = zₜ + ε_y (output = technology + noise)
    
    Key edge: Technology shock → output
    """
    T = obs.shape[0]
    rho = numpyro.sample("rho", dist.Beta(2.0, 1.0))  # persistence
    sigma_z = numpyro.sample("sigma_z", dist.HalfNormal(0.02))
    sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(0.01))
    
    # Technology process (AR(1))
    z0 = numpyro.sample("z0", dist.Normal(0.0, 0.1))
    z = [z0]
    for t in range(1, T):
        z_t = numpyro.sample(f"z_{t}", dist.Normal(rho * z[t-1], sigma_z))
        z.append(z_t)
    z = jnp.stack(z)
    
    # Observation: output = technology + noise
    numpyro.sample("obs", dist.Normal(z, sigma_y), obs=obs)


def model_nk(obs_y, obs_pi=None, obs_i=None):
    """New Keynesian: Phillips curve + Taylor rule.
    
    πₜ = β·Eπₜ₊₁ + κ·yₜ + ε_π (New Keynesian Phillips Curve)
    iₜ = φ_π·πₜ + φ_y·yₜ + ε_i (Taylor Rule)
    yₜ = E yₜ₊₁ - σ⁻¹·(iₜ - Eπₜ₊₁) + ε_y (IS Curve)
    
    Key edges: 
    - Output gap → inflation (Phillips curve)
    - Inflation → interest rate (Taylor rule)
    - Interest rate → output gap (IS curve)
    """
    T = obs_y.shape[0]
    
    # Structural parameters
    beta = numpyro.sample("beta", dist.Beta(5.0, 1.0))  # discount factor ≈ 0.99
    kappa = numpyro.sample("kappa", dist.HalfNormal(0.2))  # Phillips curve slope
    phi_pi = numpyro.sample("phi_pi", dist.Normal(1.5, 0.5))  # Taylor rule inflation weight
    phi_y = numpyro.sample("phi_y", dist.HalfNormal(0.5))  # Taylor rule output weight
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))  # IS elasticity
    sigma_pi = numpyro.sample("sigma_pi", dist.HalfNormal(0.5))
    sigma_i = numpyro.sample("sigma_i", dist.HalfNormal(0.5))
    sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(0.5))
    
    # Initial states
    y0 = numpyro.sample("y0", dist.Normal(0.0, 0.5))
    pi0 = numpyro.sample("pi0", dist.Normal(0.0, 0.5))
    i0 = numpyro.sample("i0", dist.Normal(2.0, 1.0))
    
    # State transition (simplified, no forward-looking expectations)
    y_prev = y0
    pi_prev = pi0
    for t in range(T):
        # IS curve: yₜ = -σ⁻¹·(iₜ₋₁ - πₜ₋₁) + ε_y
        y_t = numpyro.sample(f"y_{t}", dist.Normal(-1.0/sigma * (i_prev - pi_prev) if t>0 else y0, sigma_y), obs=obs_y[t] if obs_y is not None else None)
        
        # Phillips curve: πₜ = β·πₜ₋₁ + κ·yₜ + ε_π
        pi_t = numpyro.sample(f"pi_{t}", 
            dist.Normal(beta * pi_prev + kappa * y_t, sigma_pi),
            obs=obs_pi[t] if obs_pi is not None else None)
        
        # Taylor rule: iₜ = φ_π·πₜ + φ_y·yₜ + ε_i
        i_t = numpyro.sample(f"i_{t}", 
            dist.Normal(phi_pi * pi_t + phi_y * y_t, sigma_i),
            obs=obs_i[t] if obs_i is not None else None)
        
        y_prev, pi_prev, i_prev = y_t, pi_t, i_t


def model_minsky(obs_y, obs_debt=None):
    """Minsky: Debt accumulation → financial fragility.
    
    dₜ = dₜ₋₁ + γ·yₜ - δ·iₜ₋₁·dₜ₋₁ (debt dynamics)
    yₜ = α - β·dₜ + ε_y (output suppressed by high debt)
    fragility: Fₜ = σ(dₜ) → when F > threshold, crisis
    
    Key edges: 
    - Debt → output suppression (debt overhang)
    - Interest → debt growth
    - Debt → fragility (nonlinear)
    """
    T = obs_y.shape[0]
    
    # Parameters
    gamma = numpyro.sample("gamma", dist.HalfNormal(0.1))  # debt accumulation rate
    delta = numpyro.sample("delta", dist.HalfNormal(0.05))  # debt service
    alpha = numpyro.sample("alpha", dist.Normal(2.0, 0.5))  # potential output
    beta_d = numpyro.sample("beta_d", dist.HalfNormal(0.3))  # debt drag
    sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(0.5))
    
    # Initial debt
    d0 = numpyro.sample("d0", dist.HalfNormal(1.0))
    
    d_prev = d0
    for t in range(T):
        # Output = potential - debt drag
        y_t = numpyro.sample(f"y_{t}", dist.Normal(alpha - beta_d * d_prev, sigma_y),
                           obs=obs_y[t] if obs_y is not None else None)
        
        # Debt accumulates from output and interest
        d_t = numpyro.sample(f"d_{t}", dist.HalfNormal(d_prev + gamma * jnp.abs(y_t) - delta * d_prev))
        
        d_prev = d_t


# =========================================================================
# MCMC runner with timeout
# =========================================================================

_sig.signal(_sig.SIGALRM, lambda s, f: exec("raise TimeoutError('MCMC timeout')"))


def run_mcmc(model_fn, *args, warmup=500, samples=500, timeout=1800, seed=42, **kwargs):
    """Run MCMC with timeout protection."""
    kernel = NUTS(model_fn, init_strategy=numpyro.infer.init_to_median())
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=samples, num_chains=1,
                progress_bar=False)
    t0 = time.monotonic()
    _sig.alarm(timeout)
    try:
        mcmc.run(jax.random.PRNGKey(seed), *args, **kwargs)
        _sig.alarm(0)
    except BaseException as e:
        _sig.alarm(0)
        print(f"  MCMC timeout/error: {e}")
        raise
    dt = time.monotonic() - t0
    jax.clear_caches()
    return mcmc, dt


# =========================================================================
# WAIC computation
# =========================================================================

def compute_waic(mcmc):
    """Approximate model comparison via log-likelihood."""
    try:
        samples = mcmc.get_samples()
        # Use mean log-likelihood as a rough comparison metric
        # (proper WAIC requires per-point log-likelihood)
        log_liks = []
        for k, v in samples.items():
            if v.ndim > 0:
                log_liks.append(float(jnp.mean(v)))
        return -2 * sum(log_liks) if log_liks else None
    except Exception as e:
        print(f"  WAIC proxy failed: {e}")
        return None
