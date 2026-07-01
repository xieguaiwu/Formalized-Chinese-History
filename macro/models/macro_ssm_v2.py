"""
Macro SSM v2 — Proper structural ablation models.

Theory edges tested:
  A: Technology shock → Output (RBC)
  B: Output gap → Inflation (NK Phillips Curve)
  C: Inflation + Output → Interest Rate (NK Taylor Rule)
  D: Interest Rate → Output (NK IS Curve)

Model variants by edge combination:
  AR1 (no theory):  — 
  RBC:              A
  NK-core:          B + C + D
  NK-no-rates:      B (only Phillips curve)
  Full:             A + B + C + D
"""

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_median
import jax
import time
import signal as _sig


_sig.signal(_sig.SIGALRM, lambda s, f: exec("raise TimeoutError('MCMC timeout')"))


class MacroModel:
    """Factory for macro theory models with selectable edges."""
    
    # Edge flags: which causal edges are active
    EDGE_A_TECH_TO_OUTPUT = 1 << 0  # RBC: technology → output
    EDGE_B_OUTPUT_TO_INFL = 1 << 1  # NK: output gap → inflation (PC)
    EDGE_C_INFL_TO_RATE   = 1 << 2  # NK: inflation → interest rate (Taylor)
    EDGE_D_RATE_TO_OUTPUT = 1 << 3  # NK: interest rate → output (IS)
    ALL_EDGES = EDGE_A_TECH_TO_OUTPUT | EDGE_B_OUTPUT_TO_INFL | EDGE_C_INFL_TO_RATE | EDGE_D_RATE_TO_OUTPUT
    
    def __init__(self, edges=ALL_EDGES, label="model"):
        self.edges = edges
        self.label = label
    
    def model(self, obs_y, obs_pi=None, obs_i=None):
        """Full macro model with selectable edges.
        
        Latent states:
          z_t: technology (AR(1))
          y_t: output gap (observed)
          pi_t: inflation (observed) 
          i_t: interest rate (observed)
        
        Args:
            obs_y: output gap series (T,)
            obs_pi: inflation series (T,) or None
            obs_i: interest rate series (T,) or None
        """
        T = obs_y.shape[0]
        has_pi = obs_pi is not None
        has_i = obs_i is not None
        
        # ── Priors (shared across all variants) ──
        # Autoregressive coefficients
        rho_y = numpyro.sample("rho_y", dist.Beta(2.0, 1.0))
        rho_pi = numpyro.sample("rho_pi", dist.Beta(2.0, 1.0)) if has_pi else None
        rho_z = numpyro.sample("rho_z", dist.Beta(2.0, 1.0))
        
        # Technology process parameters
        sigma_z = numpyro.sample("sigma_z", dist.HalfNormal(0.5))
        
        # Edge-specific parameters
        if self.edges & self.EDGE_A_TECH_TO_OUTPUT:
            alpha = numpyro.sample("alpha", dist.HalfNormal(0.5))  # tech→output
        
        if self.edges & self.EDGE_B_OUTPUT_TO_INFL:
            kappa = numpyro.sample("kappa", dist.HalfNormal(0.5))  # PC slope
        
        if self.edges & self.EDGE_C_INFL_TO_RATE:
            phi_pi = numpyro.sample("phi_pi", dist.HalfNormal(2.0))  # Taylor infl weight
            phi_y = numpyro.sample("phi_y", dist.HalfNormal(1.0))  # Taylor output weight
        
        if self.edges & self.EDGE_D_RATE_TO_OUTPUT:
            sigma_is = numpyro.sample("sigma_is", dist.HalfNormal(2.0))  # IS elasticity
        
        # Observation noise
        sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(0.5))
        sigma_pi = numpyro.sample("sigma_pi", dist.HalfNormal(0.5)) if has_pi else None
        sigma_i = numpyro.sample("sigma_i", dist.HalfNormal(0.5)) if has_i else None
        
        # ── Technology process (always present, but may not affect output) ──
        z = numpyro.sample("z", dist.AR(rho_z, sigma_z, T))
        
        # ── Sequential state evolution ──
        y_prev = numpyro.sample("y0", dist.Normal(0.0, 0.5))
        pi_prev = numpyro.sample("pi0", dist.Normal(0.0, 0.5)) if has_pi else None
        i_prev = numpyro.sample("i0", dist.Normal(2.0, 1.0)) if has_i else None
        
        # Store for observation
        ys = []
        pis = []
        is_rates = []
        
        for t in range(T):
            # ── Output gap ──
            y_mean = rho_y * y_prev
            
            # Edge A: Technology → Output (RBC)
            if self.edges & self.EDGE_A_TECH_TO_OUTPUT:
                y_mean = y_mean + alpha * z[t]
            
            # Edge D: Interest Rate → Output (NK IS curve)
            if (self.edges & self.EDGE_D_RATE_TO_OUTPUT) and has_i:
                y_mean = y_mean - (1.0 / sigma_is) * (i_prev - (pi_prev or 0.0))
            
            y_t = numpyro.sample(f"y_{t}", dist.Normal(y_mean, sigma_y), obs=obs_y[t])
            ys.append(y_t)
            
            # ── Inflation ──
            if has_pi:
                pi_mean = rho_pi * pi_prev
                
                # Edge B: Output → Inflation (NK Phillips Curve)
                if self.edges & self.EDGE_B_OUTPUT_TO_INFL:
                    pi_mean = pi_mean + kappa * y_t
                
                pi_t = numpyro.sample(f"pi_{t}", dist.Normal(pi_mean, sigma_pi), obs=obs_pi[t])
                pis.append(pi_t)
            
            # ── Interest Rate ──
            if has_i:
                i_mean = 2.0  # steady state
                
                # Edge C: Inflation + Output → Rate (Taylor Rule)
                if self.edges & self.EDGE_C_INFL_TO_RATE:
                    i_mean = phi_pi * (pi_t if has_pi else 0.0) + phi_y * y_t
                
                i_t = numpyro.sample(f"i_{t}", dist.Normal(i_mean, sigma_i), obs=obs_i[t])
                is_rates.append(i_t)
            
            # Update for next step
            y_prev = y_t
            if has_pi:
                pi_prev = pi_t
            if has_i:
                i_prev = i_t


def run_mcmc(model_fn, *args, warmup=300, samples=300, timeout=1800, seed=42):
    """Run MCMC with timeout."""
    kernel = NUTS(model_fn, init_strategy=init_to_median())
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=samples, num_chains=1,
                progress_bar=False)
    t0 = time.monotonic()
    _sig.alarm(timeout)
    try:
        mcmc.run(jax.random.PRNGKey(seed), *args)
        _sig.alarm(0)
    except BaseException as e:
        _sig.alarm(0)
        print(f"  MCMC timeout: {e}")
        raise
    dt = time.monotonic() - t0
    jax.clear_caches()
    return mcmc, dt


def compute_waic_proxy(mcmc):
    """Simple model comparison metric from samples."""
    try:
        samples = mcmc.get_samples()
        # Use mean posterior of state variables as log-likelihood proxy
        log_liks = []
        for k, v in samples.items():
            if v.ndim > 0 and k.startswith(("y_", "pi_", "i_")):
                log_liks.append(float(jnp.mean(jnp.abs(v))))
        return sum(log_liks) if log_liks else 999
    except:
        return 999
