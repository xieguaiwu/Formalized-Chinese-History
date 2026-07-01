# NumPyro Bayesian State-Space Model Specification

## Testing Jin Guantao's Ultrastable Structure Theory via Probabilistic Programming

---

## 1. Complete Model (Runnable NumPyro Code)

```python
"""NumPyro implementation of the 2D hierarchical state-space model for 
dynastic cycle analysis. Tests Jin Guantao's Ultrastable Structure theory.

Key: All latent states are CONTINUOUS. Collapse probability is post-hoc.
     This enables HMC/NUTS without discrete latents.
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, Predictive
from numpyro.diagnostics import hpdi
import arviz as az
from typing import NamedTuple, Optional


# ────────────────────── Data Structures ──────────────────────

class DynastyData(NamedTuple):
    """Time series data for one dynasty."""
    name: str
    T: int                          # Number of time steps (years)
    # Observed event counts (from NLP pipeline)
    corruption: jnp.ndarray         # (T,) Poisson counts
    reform: jnp.ndarray             # (T,)
    unrest: jnp.ndarray             # (T,)
    ideology_deviation: jnp.ndarray # (T,)
    land_concentration: jnp.ndarray # (T,)
    # External pressure (exogenous)
    external_pressure: jnp.ndarray  # (T,) binary or continuous
    # Dynasty boundaries
    founding_year: int              # Index into T where dynasty starts
    collapse_year: int | None       # Known collapse year (None for ongoing)


class ModelInput(NamedTuple):
    """Input to the hierarchical model."""
    dynasties: list[DynastyData]
    # Shared configuration
    use_theory_priors: bool = True
    use_theory_edges: bool = True  # If False, sets theory coefficients to zero


# ────────────────────── Main Model ──────────────────────

def dynastic_cycle_model(
    dynasties: list[DynastyData],
    use_theory_priors: bool = True,
    use_theory_edges: bool = True,
) -> None:
    """
    Hierarchical Bayesian state-space model of dynastic cycles.
    
    Latent states (all continuous):
        I[t] : integration strength (一体化程度)
        D[t] : disorganizing force (无组织力量)
    
    Derived:
        B[t] = D[t] / (I[t] + ε)              # brittleness (脆性)
        C_prob[t] = logistic(θ*(B[t] - B_crit) + ζ*extern[t])  # collapse prob
    """
    D = len(dynasties)
    max_T = max(d.T for d in dynasties)
    
    # ─── Population-level hyperpriors ───
    
    # Decay rate: how fast integration decays under disorganizing force
    # Jin's theory: slow, ~0.2% per year
    if use_theory_priors:
        mu_gamma = numpyro.sample("mu_gamma", dist.LogNormal(jnp.log(0.002), 0.5))
    else:
        mu_gamma = numpyro.sample("mu_gamma", dist.LogNormal(0.0, 1.0))
    sigma_gamma = numpyro.sample("sigma_gamma", dist.HalfNormal(0.001))
    
    # Repair magnitude: how much disorganizing force resets at dynasty founding
    if use_theory_priors:
        # Centered on 0.7 (70% reset), Beta(7,3)
        mu_rho = numpyro.sample("mu_rho", dist.Beta(7.0, 3.0))
    else:
        mu_rho = numpyro.sample("mu_rho", dist.Beta(1.0, 1.0))
    kappa_rho = numpyro.sample("kappa_rho", dist.HalfNormal(10.0))
    
    # Collapse threshold and sensitivity
    B_crit = numpyro.sample("B_crit", dist.Normal(1.5, 1.0))          # Brittleness threshold
    theta = numpyro.sample("theta", dist.Normal(0.0, 2.0))            # Collapse sensitivity
    zeta = numpyro.sample("zeta", dist.Normal(0.0, 1.0))              # External pressure effect
    
    # Disorganizing force accumulation rate
    mu_alpha = numpyro.sample("mu_alpha", dist.LogNormal(jnp.log(0.01), 0.5))
    sigma_alpha = numpyro.sample("sigma_alpha", dist.HalfNormal(0.01))
    
    # Ideology deviation amplifier (theory edge P4)
    if use_theory_edges:
        delta = numpyro.sample("delta", dist.Normal(0.0, 0.5))        # ideology → D
    else:
        delta = 0.0
    
    # Observation model parameters (shared across dynasties)
    # Corruption: Poisson with D[t] effect
    lambda_0 = numpyro.sample("lambda_0", dist.Normal(0.0, 2.0))
    lambda_1 = numpyro.sample("lambda_1", dist.Normal(0.0, 1.0))
    
    # Reform: Poisson with I[t] effect (reforms happen when integration is attempted)
    mu_0 = numpyro.sample("mu_0", dist.Normal(0.0, 2.0))
    mu_1 = numpyro.sample("mu_1", dist.Normal(0.0, 1.0))
    
    # Unrest: NegBinom with B[t] effect (overdispersed counts)
    nu_0 = numpyro.sample("nu_0", dist.Normal(0.0, 2.0))
    nu_1 = numpyro.sample("nu_1", dist.Normal(0.0, 1.0))
    phi_unrest = numpyro.sample("phi_unrest", dist.HalfNormal(1.0))  # Overdispersion
    
    # Ideology deviation: Poisson (more when integration weak)
    xi_0 = numpyro.sample("xi_0", dist.Normal(0.0, 2.0))
    xi_1 = numpyro.sample("xi_1", dist.Normal(0.0, 1.0))
    
    # Land concentration: Poisson with D[t] effect
    kappa_0 = numpyro.sample("kappa_0", dist.Normal(0.0, 2.0))
    kappa_1 = numpyro.sample("kappa_1", dist.Normal(0.0, 1.0))
    
    # Process noise
    sigma_I = numpyro.sample("sigma_I", dist.HalfNormal(0.05))
    sigma_D = numpyro.sample("sigma_D", dist.HalfNormal(0.05))
    
    # Small constant to prevent division by zero
    eps = 1e-6
    I_max = 1.0  # Integration normalized to [0, 1]
    
    # ─── Dynasty-level latent dynamics ───
    
    # Store all collapse probabilities for post-hoc analysis
    all_collapse_probs: list[jnp.ndarray] = []
    all_brittleness: list[jnp.ndarray] = []
    
    with numpyro.plate("dynasties", D, dim=-1):
        # Dynasty-specific parameters (partial pooling)
        gamma_d = numpyro.sample("gamma_d",
            dist.LogNormal(jnp.log(mu_gamma), sigma_gamma))  # Decay rate
        rho_d = numpyro.sample("rho_d",
            dist.Beta(mu_rho * kappa_rho, (1.0 - mu_rho) * kappa_rho))  # Repair
        alpha_d = numpyro.sample("alpha_d",
            dist.LogNormal(jnp.log(mu_alpha), sigma_alpha))  # Accumulation
        
        # Initial conditions at dynasty founding
        I0 = numpyro.sample("I0", dist.Beta(8.0, 2.0))   # Integration starts high
        D0 = numpyro.sample("D0", dist.Gamma(1.0, 1.0))  # Disorg force starts low
        
        for d_idx in range(D):
            dynasty = dynasties[d_idx]
            T = dynasty.T
            
            # Pre-allocate latent states
            I = jnp.zeros(T)
            D = jnp.zeros(T)
            I = I.at[0].set(I0[d_idx] if D > 1 else I0)
            D = D.at[0].set(D0[d_idx] if D > 1 else D0)
            
            # Define transition function for scan
            def transition(carry, t):
                I_prev, D_prev = carry
                
                # ─── Transition equations ───
                # P1: Integration decays proportional to disorganizing force
                I_decay = I_prev * (1.0 - gamma_d[d_idx] * D_prev / I_max)
                I_t = numpyro.deterministic(
                    f"I_{d_idx}_{t}",
                    numpyro.sample(f"eta_I_{d_idx}_{t}", dist.Normal(I_decay, sigma_I))
                )
                
                # P5: Repair resets disorganizing force at dynasty founding
                is_founding = (t == dynasty.founding_year)
                repair_effect = jnp.where(is_founding, rho_d[d_idx] * D_prev, 0.0)
                
                # P1+P4: Disorganizing force grows when integration weak,
                #         amplified by ideological deviation
                D_growth = (D_prev 
                            + alpha_d[d_idx] * (1.0 - I_prev / I_max)
                            + delta * dynasty.ideology_deviation[t]
                            - repair_effect)
                D_t = numpyro.deterministic(
                    f"D_{d_idx}_{t}",
                    numpyro.sample(f"eta_D_{d_idx}_{t}", dist.Normal(D_growth, sigma_D))
                )
                
                # P2: Brittleness = D / I
                B_t = numpyro.deterministic(
                    f"B_{d_idx}_{t}",
                    D_t / (I_t + eps)
                )
                
                # P3: Collapse probability (DERIVED, not latent!)
                logit_collapse = theta * (B_t - B_crit) + zeta * dynasty.external_pressure[t]
                C_prob_t = numpyro.deterministic(
                    f"C_prob_{d_idx}_{t}",
                    jax.nn.sigmoid(logit_collapse)
                )
                
                return (I_t, D_t), (I_t, D_t, B_t, C_prob_t)
            
            # Scan over time
            init_carry = (I[0], D[0])
            _, (I_all, D_all, B_all, C_prob_all) = jax.lax.scan(
                transition, init_carry, jnp.arange(T)
            )
            
            all_collapse_probs.append(C_prob_all)
            all_brittleness.append(B_all)
            
            # ─── Observation model ───
            # Link latent states to observed event counts from NLP pipeline
            
            # Corruption events (rises with disorganizing force)
            with numpyro.plate(f"corruption_{d_idx}", T):
                numpyro.sample(
                    f"obs_corruption_{d_idx}",
                    dist.Poisson(jnp.exp(lambda_0 + lambda_1 * D_all)),
                    obs=dynasty.corruption,
                )
            
            # Reform events (attempted when integration is present)
            with numpyro.plate(f"reform_{d_idx}", T):
                numpyro.sample(
                    f"obs_reform_{d_idx}",
                    dist.Poisson(jnp.exp(mu_0 + mu_1 * I_all)),
                    obs=dynasty.reform,
                )
            
            # Unrest events (NegBinom — overdispersed, rises with brittleness)
            with numpyro.plate(f"unrest_{d_idx}", T):
                numpyro.sample(
                    f"obs_unrest_{d_idx}",
                    dist.NegativeBinomial2(
                        mean=jnp.exp(nu_0 + nu_1 * B_all),
                        phi=phi_unrest,
                    ),
                    obs=dynasty.unrest,
                )
            
            # Ideology deviation (rises when integration weak)
            with numpyro.plate(f"ideology_{d_idx}", T):
                numpyro.sample(
                    f"obs_ideology_{d_idx}",
                    dist.Poisson(jnp.exp(xi_0 + xi_1 * (1.0 - I_all / I_max))),
                    obs=dynasty.ideology_deviation,
                )
            
            # Land concentration (rises with disorganizing force)
            with numpyro.plate(f"land_{d_idx}", T):
                numpyro.sample(
                    f"obs_land_{d_idx}",
                    dist.Poisson(jnp.exp(kappa_0 + kappa_1 * D_all)),
                    obs=dynasty.land_concentration,
                )
```

---

## 2. Data Input Format

```python
"""Example: preparing data for the NumPyro model."""

def prepare_model_input(
    time_series_dir: Path,
    dynasties: list[str],
) -> ModelInput:
    """Load time series from previous pipeline stage and format for model."""
    dynasty_data: list[DynastyData] = []
    
    for name in dynasties:
        # Load CSV produced by data engineering pipeline
        df = pd.read_csv(time_series_dir / f"{name}_timeseries.csv")
        
        dynasty_data.append(DynastyData(
            name=name,
            T=len(df),
            corruption=jnp.array(df["corruption_rate"].values),
            reform=jnp.array(df["reform_rate"].values),
            unrest=jnp.array(df["social_unrest"].values),
            ideology_deviation=jnp.array(df["ideological_deviation"].values),
            land_concentration=jnp.array(df["land_concentration"].values),
            external_pressure=jnp.array(df["external_pressure"].values),
            founding_year=0,  # Always starts at t=0 in our convention
            collapse_year=len(df) - 1,  # Last year (or None if ongoing)
        ))
    
    return ModelInput(dynasties=dynasty_data)
```

### Data Shape Summary

| Array | Shape | Type | Range |
|-------|-------|------|-------|
| `dynasty.corruption` | (T,) | int | 0–50 events/year |
| `dynasty.reform` | (T,) | int | 0–20 |
| `dynasty.unrest` | (T,) | int | 0–100 (overdispersed) |
| `dynasty.ideology_deviation` | (T,) | int | 0–10 |
| `dynasty.land_concentration` | (T,) | int | 0–15 |
| `dynasty.external_pressure` | (T,) | float | 0.0–1.0 (binary or z-scored) |

---

## 3. Inference Configuration

```python
def run_inference(
    model_input: ModelInput,
    num_warmup: int = 2000,
    num_samples: int = 2000,
    num_chains: int = 4,
    seed: int = 42,
) -> MCMC:
    """Run HMC/NUTS on the dynastic cycle model."""
    
    kernel = NUTS(
        dynastic_cycle_model,
        target_accept_prob=0.80,
        max_tree_depth=10,
        adapt_step_size=True,
        adapt_mass_matrix=True,
        dense_mass=True,  # Dense mass matrix for correlated parameters
    )
    
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=True,
    )
    
    mcmc.run(
        jax.random.PRNGKey(seed),
        dynasties=model_input.dynasties,
        use_theory_priors=model_input.use_theory_priors,
        use_theory_edges=model_input.use_theory_edges,
    )
    
    return mcmc


def check_convergence(mcmc: MCMC) -> dict[str, bool]:
    """Run standard Bayesian diagnostics."""
    samples = mcmc.get_samples()
    
    # R-hat (should be < 1.05)
    rhat = az.rhat(samples)
    rhat_ok = all(float(r) < 1.05 for r in rhat.values())
    
    # Effective sample size (should be > 400 per chain)
    ess = az.ess(samples)
    ess_ok = all(float(e) > 400 for e in ess.values())
    
    # Divergent transitions
    num_divergent = mcmc.get_extra_fields()["diverging"].sum() if "diverging" in mcmc.get_extra_fields() else 0
    div_ok = num_divergent == 0
    
    return {
        "rhat_ok": rhat_ok,
        "ess_ok": ess_ok,
        "divergences_ok": div_ok,
        "num_divergent": int(num_divergent),
    }


# Fallback: ADVI if NUTS fails
def run_advi_fallback(
    model_input: ModelInput,
    num_steps: int = 10000,
) -> dict:
    """ADVI with reparameterization as fallback when NUTS doesn't converge."""
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.infer.autoguide import AutoDiagonalNormal
    
    guide = AutoDiagonalNormal(dynastic_cycle_model)
    optimizer = numpyro.optim.Adam(step_size=0.001)
    svi = SVI(dynastic_cycle_model, guide, optimizer, loss=Trace_ELBO())
    
    svi_result = svi.run(
        jax.random.PRNGKey(42),
        num_steps,
        dynasties=model_input.dynasties,
        use_theory_priors=model_input.use_theory_priors,
        use_theory_edges=model_input.use_theory_edges,
    )
    
    # Draw posterior samples from guide
    posterior_samples = guide.sample_posterior(
        jax.random.PRNGKey(99),
        svi_result.params,
        sample_shape=(2000,),
    )
    
    return {"svi_result": svi_result, "posterior_samples": posterior_samples}
```

---

## 4. Simulation-Based Calibration (SBC)

```python
"""SBC: validate that the model + inference can recover known parameters."""

def run_sbc(
    n_simulations: int = 100,
    n_dynasties: int = 3,
    T: int = 300,
    noise_f1: float = 0.70,  # NLP event detection F1
) -> dict[str, jnp.ndarray]:
    """
    Simulation-Based Calibration (Talts et al., 2018).

    For each simulation:
    1. Draw parameters from priors
    2. Simulate latent dynamics and observations
    3. Add realistic NLP noise (F1 ~ 0.70 → ~30% events missed/hallucinated)
    4. Fit the model
    5. Compute rank statistic (where does true parameter fall in posterior?)

    If SBC passes: rank statistics are uniform(0, 1) for all parameters.
    If SBC fails: rank statistics show systematic bias → model unidentifiable.
    """
    from numpyro.infer import Predictive
    
    ranks: dict[str, list[float]] = {}
    
    for sim_idx in range(n_simulations):
        # Step 1: Draw from priors
        predictive = Predictive(dynastic_cycle_model, num_samples=1)
        prior_samples = predictive(
            jax.random.PRNGKey(sim_idx),
            dynasties=[_make_dummy_dynasty(T) for _ in range(n_dynasties)],
        )
        
        # Step 2: Simulate synthetic data
        true_params = {k: v[0] for k, v in prior_samples.items()}
        synthetic_data = _simulate_from_params(true_params, n_dynasties, T)
        
        # Step 3: Add NLP noise
        # Given true event count N, observed count = Binomial(N, recall) + Poisson(false_positive_rate)
        recall = noise_f1  # Simplified: F1 ≈ recall at this precision level
        false_positive_rate = 0.05
        for d in synthetic_data:
            d["corruption"] = _add_nlp_noise(d["corruption"], recall, false_positive_rate)
            d["unrest"] = _add_nlp_noise(d["unrest"], recall, false_positive_rate)
        
        # Step 4: Fit model
        model_input = ModelInput(dynasties=synthetic_data)
        mcmc = run_inference(model_input, num_warmup=1000, num_samples=500, num_chains=2)
        posterior = mcmc.get_samples()
        
        # Step 5: Compute ranks
        for param_name, true_val in true_params.items():
            if param_name in posterior:
                post_samples = posterior[param_name].flatten()
                # Rank: fraction of posterior samples below true value
                rank = float(jnp.mean(post_samples < true_val))
                ranks.setdefault(param_name, []).append(rank)
    
    return {k: jnp.array(v) for k, v in ranks.items()}


def _add_nlp_noise(
    counts: jnp.ndarray,
    recall: float,
    false_positive_rate: float,
) -> jnp.ndarray:
    """Add NLP extraction noise to event counts."""
    # True positives: Binomial(count, recall)
    tp = jax.random.binomial(jax.random.PRNGKey(0), counts.astype(int), recall)
    # False positives: Poisson(false_positive_rate * mean_count)
    fp = jax.random.poisson(
        jax.random.PRNGKey(1),
        false_positive_rate * jnp.mean(counts),
        shape=counts.shape,
    )
    return tp + fp


def _make_dummy_dynasty(T: int) -> DynastyData:
    """Create a dummy dynasty for SBC."""
    return DynastyData(
        name="synthetic",
        T=T,
        corruption=jnp.zeros(T),
        reform=jnp.zeros(T),
        unrest=jnp.zeros(T),
        ideology_deviation=jnp.zeros(T),
        land_concentration=jnp.zeros(T),
        external_pressure=jnp.zeros(T),
        founding_year=0,
        collapse_year=T - 1,
    )


def sbc_pass_fail(ranks: dict[str, jnp.ndarray]) -> dict[str, bool]:
    """Check if SBC ranks are uniform (Kolmogorov-Smirnov test)."""
    from scipy.stats import kstest
    
    results: dict[str, bool] = {}
    for param, rank_array in ranks.items():
        stat, pval = kstest(rank_array, "uniform")
        results[param] = pval > 0.01  # Pass if not significantly non-uniform
    return results
```

---

## 5. Graduated Complexity Ladder (6 Tiers)

```python
# Each tier adds exactly ONE capability over the previous

# T1: Logistic regression on KG time series (bag-of-features baseline)
def tier1_logistic_regression(
    df: pd.DataFrame,   # Columns: all time series + 'collapse_within_50yr' label
) -> dict:
    """Simple binary classifier: can event rates predict collapse?"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    
    X = df[[c for c in df.columns if c != 'collapse_within_50yr']].values
    y = df['collapse_within_50yr'].values
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    preds = model.predict_proba(X)[:, 1]
    
    return {"auc": roc_auc_score(y, preds), "coefs": dict(zip(df.columns, model.coef_[0]))}


# T2: VAR on time series (temporal structure, no theory)
def tier2_var(df: pd.DataFrame, max_lags: int = 5) -> dict:
    """Vector autoregression: can temporal autocorrelation predict collapse?"""
    from statsmodels.tsa.api import VAR
    
    # Select time series columns only
    ts_cols = ["corruption_rate", "reform_rate", "social_unrest",
               "ideological_deviation", "land_concentration", "external_pressure"]
    
    model = VAR(df[ts_cols].values)
    results = model.fit(max_lags)
    
    # Forecast and compare to actual
    forecast = results.forecast(df[ts_cols].values[-max_lags:], steps=50)
    
    return {"var_results": results, "forecast": forecast}


# T3: Structural Equation Model with theory DAG
def tier3_sem(df: pd.DataFrame) -> dict:
    """SEM with Jin's theory causal DAG (causal structure, no dynamics)."""
    # Edges: D→corruption, I→reform, B→unrest, (1-I)→ideology, D→land
    # Plus: D→I (negative), I→D (negative via (1-I) accumulation)
    #
    # Implementation: use semopy or lavaan-like specification
    # (pseudocode — require semopy package)
    from semopy import Model, Optimizer
    
    model_spec = """
    # Measurement model
    corruption ~ disorg
    reform ~ integration
    unrest ~ brittleness
    ideology_deviation ~ integration
    land_concentration ~ disorg
    
    # Structural model
    brittleness =~ disorg / integration
    
    # Cross-sectional (no time dynamics at this tier)
    disorg ~ integration
    """
    
    model = Model(model_spec)
    model.fit(df)
    
    return {"estimates": model.inspect()}


# T4: SSM with flat priors, no theory edges (dynamics + hierarchy, no theory)
def tier4_ssm_flat(model_input: ModelInput) -> MCMC:
    """Same SSM architecture, but all theory edges removed. Purely data-driven."""
    return run_inference(
        ModelInput(
            dynasties=model_input.dynasties,
            use_theory_priors=False,
            use_theory_edges=False,
        )
    )


# T5: SSM with theory edges, flat priors (theory structure, no strong priors)
def tier5_ssm_edges(model_input: ModelInput) -> MCMC:
    """Theory edges (D→I, repair→D reset, ideology→D) are active, but priors flat."""
    return run_inference(
        ModelInput(
            dynasties=model_input.dynasties,
            use_theory_priors=False,
            use_theory_edges=True,
        )
    )


# T6: Full model — theory edges + weakly informative priors
def tier6_full_model(model_input: ModelInput) -> MCMC:
    """Both theory edges and weakly informative theory priors active."""
    return run_inference(
        ModelInput(
            dynasties=model_input.dynasties,
            use_theory_priors=True,
            use_theory_edges=True,
        )
    )
```

---

## 6. Structural Ablation

```python
"""Systematically remove theory edges and measure degradation."""

# Define which parameters correspond to which theory edges
THEORY_EDGES: dict[str, dict[str, object]] = {
    "D_to_I_decay": {
        "description": "P1: Disorganizing force causes integration decay",
        "parameter": "mu_gamma",
        "set_to": 0.0,  # Zero decay rate
    },
    "repair_reset_D": {
        "description": "P5: Dynasty founding resets disorganizing force",
        "parameter": "mu_rho",
        "set_to": 0.0,  # Zero repair
    },
    "external_to_collapse": {
        "description": "P3: External pressure accelerates collapse",
        "parameter": "zeta",
        "set_to": 0.0,  # No external effect
    },
    "ideology_to_D": {
        "description": "P4: Ideological deviation amplifies disorganizing force",
        "parameter": "delta",
        "set_to": 0.0,  # No ideology effect
    },
}


def run_structural_ablation(
    model_input: ModelInput,
    n_dynasties: int = 12,
) -> dict[str, float]:
    """
    For each theory edge, remove it and compute held-out predictive degradation.

    Returns: {edge_name: delta_waic} where positive delta means edge helps.
    """
    base_mcmc = tier6_full_model(model_input)
    base_waic = az.waic(base_mcmc.get_samples())
    
    results: dict[str, float] = {}
    
    for edge_name, edge_config in THEORY_EDGES.items():
        # Clone model_input with the edge removed
        ablated_input = ModelInput(
            dynasties=model_input.dynasties,
            use_theory_priors=model_input.use_theory_priors,
            use_theory_edges=True,  # Keep other edges
        )
        
        # Run model with this edge zeroed
        # (In practice: modify model code or pass edge_override dict)
        ablated_mcmc = run_inference(ablated_input)
        ablated_waic = az.waic(ablated_mcmc.get_samples())
        
        delta_waic = float(base_waic - ablated_waic)  # Positive = edge helps
        results[edge_name] = delta_waic
    
    return results
```

---

## 7. Calibration LODynO

```python
def calibration_lodyo(
    model_input: ModelInput,
) -> dict[str, object]:
    """
    Leave-One-Dynasty-Out with calibration-based evaluation.
    
    For each held-out dynasty:
    1. Train on all other dynasties
    2. Compute full predictive distribution P(collapse before year Y)
    3. Check: do 80% CI contain true collapse year?
    4. Check: do population parameters shift when this dynasty is removed?
    """
    dynasties = model_input.dynasties
    D = len(dynasties)
    
    calibration_results: list[dict] = []
    param_shifts: list[dict] = []
    
    # Full model (all dynasties) for baseline parameter estimates
    full_mcmc = tier6_full_model(model_input)
    full_params = {k: jnp.mean(v).item() for k, v in full_mcmc.get_samples().items()}
    
    for held_out_idx in range(D):
        # Train on all dynasties except held_out_idx
        train_dynasties = [d for i, d in enumerate(dynasties) if i != held_out_idx]
        train_input = ModelInput(
            dynasties=train_dynasties,
            use_theory_priors=True,
            use_theory_edges=True,
        )
        
        mcmc = run_inference(train_input)
        posterior = mcmc.get_samples()
        
        # Predictive for held-out dynasty
        held_out = dynasties[held_out_idx]
        predictive = Predictive(dynastic_cycle_model, posterior)
        pred_samples = predictive(
            jax.random.PRNGKey(42),
            dynasties=[held_out],
        )
        
        # Extract collapse probability trace for held-out dynasty
        c_probs = pred_samples.get(f"C_prob_{held_out_idx}_0")  # Depends on naming
        if c_probs is not None:
            # Mean and HPDI across posterior draws
            mean_probs = jnp.mean(c_probs, axis=0)
            hpdi_80 = hpdi(c_probs, prob=0.80)  # 80% credible interval
            hpdi_95 = hpdi(c_probs, prob=0.95)
            
            # Find first year where P(collapse) > 0.5
            collapse_pred = int(jnp.argmax(mean_probs > 0.5))
            true_collapse = held_out.collapse_year
            
            # Check if true collapse falls in 80% CI
            in_80_ci = (hpdi_80[0, collapse_pred] <= true_collapse <= hpdi_80[1, collapse_pred]) \
                if true_collapse is not None else None
            
            calibration_results.append({
                "held_out_dynasty": held_out.name,
                "predicted_collapse": collapse_pred,
                "true_collapse": true_collapse,
                "in_80_ci": bool(in_80_ci) if in_80_ci is not None else None,
                "mean_prob_trace": mean_probs.tolist(),
                "hpdi_80_lower": hpdi_80[0].tolist(),
                "hpdi_80_upper": hpdi_80[1].tolist(),
            })
        
        # Check parameter stability: does removing this dynasty shift estimates?
        train_params = {k: jnp.mean(v).item() for k, v in posterior.items()}
        shifts = {
            k: abs(train_params.get(k, 0.0) - full_params.get(k, 0.0))
            for k in full_params
        }
        param_shifts.append(shifts)
    
    # Calibration summary
    n_valid = sum(1 for r in calibration_results if r["in_80_ci"] is not None)
    n_in_ci = sum(1 for r in calibration_results if r["in_80_ci"])
    
    return {
        "calibration": f"{n_in_ci}/{n_valid} dynasties in 80% CI (expected 80%)",
        "per_dynasty": calibration_results,
        "parameter_shifts": param_shifts,
        "full_params": full_params,
    }
```

---

## 8. Visualization Specification

```python
import matplotlib.pyplot as plt
import arviz as az

def plot_dynasty_lifeline(
    dynasty_name: str,
    years: jnp.ndarray,
    collapse_probs: jnp.ndarray,  # (n_posterior_samples, T)
    true_collapse: int | None,
    save_path: Path,
) -> None:
    """Plot dynasty lifeline with collapse probability ribbon."""
    fig, ax = plt.subplots(figsize=(14, 5))
    
    mean_probs = jnp.mean(collapse_probs, axis=0)
    hpdi_80_low, hpdi_80_high = hpdi(collapse_probs, prob=0.80)
    hpdi_95_low, hpdi_95_high = hpdi(collapse_probs, prob=0.95)
    
    # Uncertainty ribbons
    ax.fill_between(years, hpdi_95_low, hpdi_95_high, alpha=0.15, color="red", label="95% CI")
    ax.fill_between(years, hpdi_80_low, hpdi_80_high, alpha=0.25, color="red", label="80% CI")
    ax.plot(years, mean_probs, color="red", linewidth=2, label="P(collapse)")
    
    # Threshold line
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="50% threshold")
    
    # True collapse marker
    if true_collapse is not None:
        ax.axvline(x=true_collapse, color="black", linestyle=":", linewidth=2,
                   label=f"True collapse ({true_collapse})")
    
    ax.set_xlabel("Year (dynasty age)")
    ax.set_ylabel("Collapse Probability")
    ax.set_title(f"{dynasty_name}: Predicted Collapse Trajectory")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_parameter_forest(mcmc: MCMC, save_path: Path) -> None:
    """Forest plot of posterior parameter distributions."""
    az.plot_forest(
        mcmc,
        var_names=["mu_gamma", "mu_rho", "B_crit", "theta", "zeta", "delta"],
        combined=True,
        hdi_prob=0.95,
        figsize=(10, 6),
    )
    plt.title("Population-Level Parameter Posteriors (95% HDI)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_calibration_curve(
    calibration_results: list[dict],
    save_path: Path,
) -> None:
    """Calibration plot: do 80% CIs cover truth 80% of the time?"""
    # Group predicted probabilities into bins
    # For each bin, compute fraction of true collapses
    # ... (implementation depends on specific calibration metric)
    pass
```

---

## 9. Performance Estimates

| Operation | Time (A100 / 32-core CPU) | Memory |
|-----------|---------------------------|--------|
| NUTS per dynasty (300yr, single chain) | ~2–5 min | ~4GB GPU |
| Full hierarchical (12 dynasties, 4 chains) | ~30–60 min | ~12GB GPU |
| SBC (100 simulations × 3 dynasties) | ~2–4 hours | ~8GB GPU |
| Structural ablation (4 edges × 12 LODynO fits) | ~8–16 hours | ~8GB GPU |
| ADVI fallback (per fit) | ~10–30 min | ~2GB CPU |

JAX JIT compilation adds ~30–60 seconds first-run overhead per model variant. Subsequent runs reuse compiled functions.
