# Macro Multi-Model Structural Ablation & Multi-Country Prediction

> **Status:** Design Specification (v1.0)
> **Maintainer:** FCH Macro Team
> **Scope:** Extension of `macro/` module to 10+ competing growth-distribution theories, multi-country panel data, and ensemble forecasting
> **Created:** 2026-07-24
> **Derived from:** Allen (2009) Engels' Pause × FCH structural ablation methodology

---

## 1. Purpose

The existing `macro/` submodule performs Bayesian SSM structural ablation on four macro theories (AR1, RBC, New Keynesian, Minsky) using US FRED data. This document specifies a substantial expansion:

1. **Formalize 6 additional theories** — Allen's modified Solow, Kaldor growth, Pasinetti theorem, Sraffian classical production, Yang Xiaokai's inframarginal framework, and Marx's falling rate of profit — as structurally distinct NumPyro SSMs
2. **Build multi-country panel data pipeline** — Penn World Table, WID, Maddison, WIOD, KOF Globalization Index for 50–130 countries
3. **Design hierarchical cross-country Bayesian models** — partial pooling of structural parameters across nations
4. **Build ensemble prediction system** — Bayesian model averaging over competing theories, rolling-window validation, theory-disagreement early-warning signals

This is not speculative — the underlying methodology (structural ablation via ``compute_waic`` on edge-removed SSMs) is already proven in both the FCH core (C-index 0.682 on NGA collapse prediction) and the `macro/` module (Minsky WAIC −340 vs. RBC −2.2 on US data). We are extending an operational framework to a richer space of theories and data.

---

## 2. Theories to Formalize

### 2.1 Existing (4 theories, operational in `macro/models/dsge_ssm.py`)

| # | Theory | State Variables | Key Causal Edge | Structural Equation |
|---|--------|----------------|-----------------|---------------------|
| 0 | **AR(1)** | `y` | None (baseline) | $y_t = \phi y_{t-1} + \varepsilon$ |
| 1 | **RBC** | `[z, y]` | Technology → Output | $z_t = \rho z_{t-1} + \varepsilon_z$, $y_t = z_t + \varepsilon_y$ |
| 2 | **New Keynesian** | `[y, \pi, i]` | Phillips curve + Taylor rule + IS curve | $\pi_t = \beta E\pi_{t+1} + \kappa y_t$; $i_t = \phi_\pi \pi_t + \phi_y y_t$; $y_t = -\sigma^{-1}(i_t - E\pi_{t+1})$ |
| 3 | **Minsky** | `[y, d]` | Debt → Fragility → Crisis | $d_t = d_{t-1} + \gamma y_t - \delta i_{t-1} d_{t-1}$; $y_t = \alpha - \beta_d d_t + \varepsilon_y$ |

### 2.2 New Theories to Add (6 total)

For each theory, we specify the latent state space, the structural transition equations, the observation model, and the falsifiable hypothesis.

---

#### Theory 4: Allen Modified Solow (Engels' Pause Model)

**Source:** Allen (2009), *Explorations in Economic History*

**Latent state:** $[K, A, \phi_K, \phi_L, \phi_T]$ — capital stock, labor-augmenting technology, factor shares

**Core dynamics:**

$$
\begin{aligned}
Y_t &= \text{Translog}(K_t, A_t L_t, T_t) \\
\phi_{K,t} &= a_K + b_{KK}\ln K_t + b_{KL}\ln(A_t L_t) + b_{KT}\ln T_t \\
\phi_{L,t} &= a_L + b_{LK}\ln K_t + b_{LL}\ln(A_t L_t) + b_{LT}\ln T_t \\
I_t &= (s_K \phi_{K,t} + s_T \phi_{T,t}) \cdot Y_t \\
K_{t+1} &= K_t + I_t - \delta K_t \\
A_{t+1} &= A_t \cdot (1 + g_{A,t})
\end{aligned}
$$

**Observation model:** $w_t^{\text{obs}} = \phi_{L,t} \cdot Y_t / L_t + \varepsilon_w$, $i_t^{\text{obs}} = \phi_{K,t} \cdot Y_t / K_t + \varepsilon_i$, $Y_t^{\text{obs}} = Y_t + \varepsilon_Y$

**Key structural edge:** Kalecki savings (distribution → accumulation). Removing this edge reverts to standard Solow ($I = sY$).

**Falsifiable hypothesis:** In data with $\sigma_{KL} \ll 1$ (estimated posterior of Translog curvature), removing the class-based savings edge significantly degrades WAIC. Specifically, the profit-share-rise precedes the investment-rate-rise in Granger-causal order.

**Parameters to infer:** $s_K, s_T, a_K, a_L, a_T, b_{KK}, b_{KL}, b_{KT}, b_{LL}, b_{LT}, b_{TT}, \delta$ — 12 parameters. Allen calibrated via two data points; we infer all via MCMC.

---

#### Theory 5: Kaldor Growth Model

**Source:** Kaldor (1955–56), *Economic Journal*

**Latent state:** $[P/Y, I/Y, K/Y, g]$ — profit share, investment rate, capital-output ratio, growth rate

**Core dynamics (Kaldor's distribution theory):**

$$
\begin{aligned}
(P/Y)_t &= \frac{1}{s_P - s_W} \cdot (I/Y)_t - \frac{s_W}{s_P - s_W} \\
(I/Y)_t &= \alpha_0 + \alpha_1 (P/Y)_{t-1} + \varepsilon_I \\
K_{t+1} &= K_t \cdot (1 - \delta) + (I/Y)_t \cdot Y_t \\
g_t &= (Y_t - Y_{t-1}) / Y_{t-1}
\end{aligned}
$$

With $s_W = 0$ (workers don't save): $(P/Y)_t = (1/s_P) \cdot (I/Y)_t$ — profit share is **determined by investment demand**, not marginal product.

**Key structural edge:** Investment → Profit share (reverse of marginal productivity theory). The causal arrow is inverted compared to Theory 4.

**Falsifiable hypothesis:** In Granger-causality tests, $I/Y$ Granger-causes $P/Y$ more strongly than technology shocks Granger-cause $P/Y$. The correlation $r \approx g/s_K$ should hold across countries in the long run.

**Crucial difference from Allen:** In Kaldor, distribution is demand-determined and does not require a production function; in Allen, distribution is technology-determined but feeds back through savings. These two mechanisms make **opposite predictions** about the direction of causation between investment and profit share.

**Parameters:** $s_P, s_W$ (with $s_W \approx 0$ as prior), $\alpha_0, \alpha_1, \delta$

---

#### Theory 6: Pasinetti Theorem (Cambridge Equation)

**Source:** Pasinetti (1962), *Review of Economic Studies*

**Latent state:** $[r, g, s_K, K/Y]$

**Core dynamics (long-run equilibrium condition):**

$$r = \frac{g}{s_K}$$

No production function is needed — the profit rate is determined **solely** by the growth rate and capitalists' savings propensity, independent of the form of the production function or the elasticity of substitution.

**Observation model:** $r_t^{\text{obs}} = g_t / s_{K,t} + \varepsilon_r$

**Key structural edge:** $r$ is a function of $g$ and $s_K$, not of $Y/K$ (as in marginal productivity theory).

**Falsifiable hypothesis:** In a hierarchical cross-country model, the Pasinetti equation $r \approx g/s_K$ should hold with a posterior interval that is (a) tighter than the corresponding marginal-productivity equation $r \approx \alpha \cdot Y/K$, and (b) robust to the choice of production function specification.

**Parameters:** $s_K$ (per country, partially pooled)

---

#### Theory 7: Sraffian / Neo-Ricardian Classical Production

**Source:** Sraffa (1960), *Production of Commodities by Means of Commodities*

**Latent state:** $[p, w, r]$ — relative price vector, wage rate, uniform profit rate

**Core structure — a linear production system (not an aggregate production function):**

$$
p = (1 + r) \cdot A p + w \cdot l
$$

where $A$ is the $n \times n$ input-output coefficient matrix and $l$ is the $n \times 1$ labor coefficient vector. For a given $r \in [0, R_{\max}]$, the wage-profit frontier is:

$$w(r) = \frac{1 - (1+r)\lambda_{\max}(A)}{l^T (I - (1+r)A)^{-1} e}$$

where $\lambda_{\max}(A)$ is the Perron-Frobenius root.

**Observation model:** For a reduced-form SSM, we observe the aggregate wage share and profit rate:

$$w_t^{\text{obs}} = w(r_t) \cdot \bar{l} / p_t^{\text{GDP}} + \varepsilon_w$$
$$r_t^{\text{obs}} = r_t + \varepsilon_r$$

**Key structural edge:** There is **no marginal product of capital**. The profit rate is determined by the wage-profit frontier conditioned on the technology matrix $A$, not by $Y_K = \partial Y/\partial K$.

**Falsifiable hypothesis (nested test):** When we fit both a marginal-productivity SSM (theories 4–6) and a wage-profit-frontier SSM (Theory 7) to the same cross-country data, the Sraffian model should produce a **non-inferior WAIC** — meaning the claim that capital earns its marginal product is not empirically necessary to explain observed profit rates.

**Challenge:** Requires input-output tables (WIOD/OECD TiVA) for multiple countries and years. The reduced form can be approximated by treating the wage-profit elasticity as a parameter to infer.

**Parameters:** Technological coefficients from WIOD (treated as data, not parameters for initial experiments), the profit rate $r_t$ as latent state.

---

#### Theory 8: Yang Xiaokai — Inframarginal Economics of Specialization

**Source:** Yang & Ng (1993), *Specialization and Economic Organization*; Yang (2001), *Economics: New Classical versus Neoclassical Frameworks*

**Latent state:** $[\tau, D, Y/L]$ — transaction efficiency, division-of-labor depth, labor productivity

**Core dynamics — supermarginal regime-switching:**

The economy can be in one of three regimes:

| Regime | Condition | $D$ behavior | Productivity |
|--------|-----------|-------------|-------------|
| Autarky | $\tau < \tau_1$ | $D = 0$ (no specialization) | $Y/L = A_0$ |
| Partial specialization | $\tau_1 \leq \tau < \tau_2$ | $D$ grows continuously | $Y/L = A_0 \cdot D^\beta$ |
| Full specialization | $\tau \geq \tau_2$ | $D = 1$ | $Y/L = A_1$ |

The key insight: division of labor depth $D$ undergoes **discontinuous jumps** at threshold transaction efficiencies $\tau_1, \tau_2$. This is not a smooth neoclassical convergence — it is a structural transition.

**SSM formulation (Markov-switching):**

$$
\begin{aligned}
\tau_t &= \text{institution\_quality}_t \cdot \text{trade\_openness}_t \quad (\text{observed proxy}) \\
\text{regime}_t &\sim \text{Categorical}(\theta(\tau_t)) \quad (\text{soft threshold}) \\
D_t &= f_{\text{regime}}(\tau_t) + \varepsilon_D \\
(Y/L)_t &= A_0 \cdot (1 + D_t)^\beta + \varepsilon_Y
\end{aligned}
$$

**Key structural edge:** Transaction efficiency → Division of labor → Productivity. The regime-switching structure is the theory's signature — a smooth Cobb-Douglas model cannot produce this.

**Falsifiable hypothesis:** In countries below the estimated $\tau_1$ threshold, GDP growth should exhibit **bi-modality** (stuck in low equilibrium vs. transition), while above $\tau_2$ it should be unimodal. This is testable with KOF Globalization Index data as $\tau$ proxy.

**Parameters:** $\tau_1, \tau_2, \beta, A_0, A_1$, regime transition sharpness

---

#### Theory 9: Marx — Falling Rate of Profit

**Source:** Marx (1894), *Capital Vol. III*; modern formalizations by Shaikh (2016), Basu (2017)

**Latent state:** $[c/v, r, s', K/Y]$ — organic composition of capital, profit rate, rate of surplus value, capital-output ratio

**Core dynamics:**

$$
\begin{aligned}
r_t &= \frac{s'_t}{c_t/v_t + 1} \quad \text{(Marx's fundamental equation)} \\
(c/v)_t &= (c/v)_{t-1} \cdot (1 + \gamma_{\text{tech}}) - \rho \cdot r_{t-1} + \varepsilon_{cv} \\
s'_t &= s'_{t-1} + \eta \cdot (1 - r_{t-1} / r_{\text{target}}) + \varepsilon_{s'}
\end{aligned}
$$

The **organic composition of capital** $c/v$ has an upward drift ($\gamma_{\text{tech}} > 0$) driven by labor-saving technical change, putting downward pressure on $r$. In crisis periods, capital devaluation resets $c/v$, allowing $r$ to recover.

**SSM formulation (regime-switching crisis):**

- **Normal regime:** $(c/v)_t = (c/v)_{t-1} \cdot (1 + \gamma_{\text{tech}}) + \varepsilon_{cv}$
- **Crisis regime:** $(c/v)_t = (c/v)_{t-1} \cdot 0.7$ (capital destruction) triggered when $r_t < r_{\text{threshold}}$

**Observation model:** $r_t^{\text{obs}} = r_t + \varepsilon_r$, $(K/Y)_t^{\text{obs}} = (c/v)_t^{\text{proxy}} + \varepsilon_{KY}$

**Key structural edge:** $c/v$ rising → $r$ falling (counter-cyclical), with crisis as endogenous nonlinear switch.

**Falsifiable hypothesis:** In long-run cross-country panels (50+ years), the posterior of $\gamma_{\text{tech}}$ should be **positive** — i.e., the organic composition of capital exhibits a detectable upward trend that suppresses the profit rate, independent of cyclical fluctuations.

**Parameters:** $\gamma_{\text{tech}}, \rho, \eta, s'_0, r_{\text{threshold}}$

---

### 2.3 Theory Comparison Matrix

| # | Theory | Distribution Mechanism | Requires Production Function? | Savings Function | Key Edge Direction |
|---|--------|----------------------|------------------------------|-----------------|-------------------|
| 0 | AR(1) | None | No | — | — |
| 1 | RBC | Tech → Output | Implicit | $sY$ | $z \to y$ |
| 2 | NK | Sticky prices | No | Forward-looking IS | $\pi \leftrightarrow y \leftrightarrow i$ |
| 3 | Minsky | Debt fragility | No | Debt-driven | $d \to y$ (suppression) |
| 4 | Allen | **Technology → Distribution → Savings → Accumulation** | **Yes (Translog, $\sigma\approx0.2$)** | **$(s_K\phi_K + s_T\phi_T)Y$** | $\phi_K \to I/Y$ |
| 5 | Kaldor | **Investment → Distribution** | No | **$(s_P - s_W)P/Y + s_W$** | $I/Y \to P/Y$ |
| 6 | Pasinetti | **$r = g/s_K$** | No | $s_K \cdot P$ | $g \to r$ (via $s_K$) |
| 7 | Sraffa | **Wage-profit frontier** | **No** (linear system) | Not specified | $r$ from linear system, not MPK |
| 8 | Yang | **Transaction efficiency → Specialization** | No (network structure) | Endogenous to $\tau$ | $\tau \to D \to Y/L$ (regime switch) |
| 9 | Marx | **$c/v \uparrow$ → $r \downarrow$** | Value-theoretic | Capitalists reinvest | $(c/v) \uparrow \to r \downarrow$ (crisis switch) |

### 2.4 Contradictory Predictions — Where Theories Collide

These conflicting predictions are the source of statistical power for structural ablation:

| Conflicting Pair | Prediction A | Prediction B | Test |
|-----------------|-------------|-------------|------|
| Allen vs. Kaldor | Tech shock → $\phi_K \uparrow$ → $I/Y \uparrow$ | $I/Y \uparrow$ → $\phi_K \uparrow$ (reverse causality) | Granger test: does $I/Y$ lead $\phi_K$ or vice versa? |
| Allen vs. Pasinetti | $\phi_K$ determined by Translog + $K/AL$ ratio | $r = g/s_K$ regardless of production function | WAIC ablation: which equation explains cross-country $r$ better? |
| Neoclassical (4–6) vs. Sraffian (7) | Profit rate = marginal product of capital | Profit rate = wage-profit frontier solution | Nested WAIC: does adding the MPK edge improve fit beyond the frontier model? |
| Solow (standard) vs. Allen | $\sigma_{KL}=1$, $\phi_K$ constant | $\sigma_{KL}\approx0.2$, $\phi_K$ varies | Estimate posterior of $\sigma_{KL}$; if 95% CI excludes 1, Cobb-Douglas is rejected |
| Yang vs. Solow | Growth is regime-switching and non-marginal | Growth is smooth convergence to steady state | Likelihood ratio: Markov-switching vs. linear state-space |

---

## 3. Data Inventory

### 3.1 Existing Data (already integrated)

| Dataset | Coverage | Variables | Used By |
|---------|----------|-----------|---------|
| **FRED** (via `fred_data.py`) | US, 1947–present | GDP growth, inflation, Fed Funds rate, unemployment, industrial production | Theories 0–3 |
| **Seshat** (via `data/seshat/`) | 30+ civilizations, millennial scale | 1,700+ variables (polity, social complexity, warfare) | FCH core (Jin, Turchin, etc.) |

### 3.2 Data to Acquire

| Dataset | Countries | Period | Key Variables | Target Theories | Access |
|---------|-----------|--------|---------------|-----------------|--------|
| **Penn World Table 10.01** | 183 | 1950–2019 | $K/Y$, $Y/L$, $\phi_K$ (labor share via 1 − LABSH), $g$ | 4, 5, 6, 9 | `pwt10` Python package or direct download |
| **World Inequality Database** | ~80 | 1820–present | $\phi_L$, $\phi_K$ (functional distribution of national income) | 4, 5, 6, 7, 9 | `wid` R package or CSV bulk download |
| **Maddison Project Database 2020** | 169 | 1–2018 CE | GDP per capita (2011 PPP) | 4, 8 | Groningen Growth and Development Centre |
| **WIOD / OECD TiVA** | 43 / 66 | 2000–2014 / 1995–2018 | Input-output tables, value added by industry | 7, 8 | Direct download |
| **KOF Globalization Index** | 203 | 1970–present | Trade openness, financial openness, institutional quality sub-indices | 8 ($\tau$ proxy) | KOF Swiss Economic Institute |
| **Global Financial Development DB** | 180+ | 1960–present | Private credit/GDP, bank assets/GDP, NPL ratios | 3 (Minsky) | World Bank |
| **Allen (2009) UK Historical Data** | 1 (UK) | 1760–1913 | $Y, K, L, T, w, i, \phi_K, \phi_L, \phi_T$ | 4 (direct calibration benchmark) | Paper appendix / author replication files |
| **Historical National Accounts (Piketty)** | 40+ | 1820–2020 | $r, g, K/Y, \beta = K/Y$ | 6 (Pasinetti test) | WID sub-database |

### 3.3 Data Pipeline Architecture

```python
# Proposed: macro/data/multinational.py

class MultiCountryPanel:
    """Unified interface for multi-country macro data.
    
    Sources:
        - PWT 10.01 (core growth accounting)
        - WID (functional income distribution)
        - Maddison (long-run GDP pc)
        - KOF (globalization / transaction efficiency proxy)
        - WIOD (input-output for Sraffian model)
        - Allen UK (historical benchmark)
    """
    
    def build_panel(countries: List[str],
                    start_year: int = 1960,
                    end_year: int = 2023) -> PanelData:
        """Returns harmonized panel with unified country codes."""
        ...
    
    def get_theory_variables(theory: str) -> List[str]:
        """Map theory name to required variables.
        
        'allen': ['K', 'L', 'Y', 'phi_K', 'phi_L', 'w', 'i', 'T']
        'kaldor': ['P/Y', 'I/Y', 'K/Y', 'g']
        'pasinetti': ['r', 'g', 's_K']
        'marx': ['c/v_proxy', 'r', 'K/Y']
        'yang': ['tau', 'Y/L', 'sector_diversity']
        """
        ...
```

---

## 4. Model Architecture

### 4.1 SSM Encoding Principles

Each theory is encoded as a NumPyro state-space model following the pattern established in `macro/models/dsge_ssm.py`:

1. **Declare structural parameters** with theory-informed priors (e.g., $\sigma_{KL} \sim \text{HalfNormal}(0.5)$ for Allen)
2. **Define latent state transition** following the theory's dynamic equations
3. **Connect observations to latent states** with appropriate noise models
4. **Return WAIC** via the ``compute_waic`` framework

### 4.2 Example: Allen Model SSM

```python
def model_allen(obs_y, obs_w=None, obs_i=None, obs_phi_k=None,
                L=None, T_land=None, delta=0.024):
    """Allen (2009) modified Solow SSM.
    
    Args:
        obs_y: observed GDP (T,)
        obs_w: observed real wage (T,) or None
        obs_i: observed profit rate (T,) or None
        obs_phi_k: observed capital share (T,) or None
        L: labor force (T,)
        T_land: land area (scalar or T,)
        delta: depreciation rate (default 2.4% as in Allen)
    """
    T = obs_y.shape[0]

    # ── Structural parameters ──
    s_K = numpyro.sample("s_K", dist.Beta(2.0, 8.0))   #资本家储蓄率 ~20%
    s_T = numpyro.sample("s_T", dist.Beta(1.5, 8.5))   #地主储蓄率 ~14%
    
    # Translog coefficients
    a_K = numpyro.sample("a_K", dist.Normal(-6.0, 1.0))
    a_L = numpyro.sample("a_L", dist.Normal(6.0, 1.0))
    a_T = numpyro.sample("a_T", dist.Normal(1.0, 0.5))
    b_KK = numpyro.sample("b_KK", dist.Normal(-2.0, 0.5))
    b_KL = numpyro.sample("b_KL", dist.Normal(1.7, 0.5))
    b_KT = numpyro.sample("b_KT", dist.Normal(0.3, 0.2))
    b_LL = numpyro.sample("b_LL", dist.Normal(-1.4, 0.5))
    b_LT = numpyro.sample("b_LT", dist.Normal(-0.3, 0.2))
    
    # Observation noise
    sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(0.05))
    sigma_w = numpyro.sample("sigma_w", dist.HalfNormal(0.05))
    sigma_i = numpyro.sample("sigma_i", dist.HalfNormal(0.05))
    sigma_phik = numpyro.sample("sigma_phik", dist.HalfNormal(0.05))
    
    # ── Latent states ──
    A = numpyro.sample("A0", dist.LogNormal(0.0, 0.5))
    K = numpyro.sample("K0", dist.LogNormal(jnp.log(obs_y[0] * 2.0), 0.5))
    g_A = numpyro.sample("g_A", dist.HalfNormal(0.02))  # exogenous tech growth
    
    # ── State transition ──
    def transition(carry, t):
        K_prev, A_prev = carry
        
        # Technology growth (exogenous, per Allen)
        A_t = A_prev * (1.0 + g_A)
        
        # Translog output (simplified: log-linear approximation)
        ln_K = jnp.log(jnp.maximum(K_prev, 1e-6))
        ln_AL = jnp.log(jnp.maximum(A_t * L[t], 1e-6))
        ln_T = jnp.log(jnp.maximum(T_land, 1e-6))
        
        lnY = (a_K * ln_K + a_L * ln_AL + a_T * ln_T
               + 0.5 * b_KK * ln_K**2
               + b_KL * ln_K * ln_AL
               + b_KT * ln_K * ln_T
               + 0.5 * b_LL * ln_AL**2
               + b_LT * ln_AL * ln_T)
        Y_t = jnp.exp(lnY)
        
        # Factor shares (from Translog differentiation)
        phi_K = a_K + b_KK * ln_K + b_KL * ln_AL + b_KT * ln_T
        phi_L = a_L + b_KL * ln_K + b_LL * ln_AL + b_LT * ln_T
        phi_T = a_T + b_KT * ln_K + b_LT * ln_AL  # b_TT ≈ 0
        
        # Class-based savings (Kalecki function)
        I_t = (s_K * phi_K + s_T * phi_T) * Y_t
        
        # Capital accumulation
        K_t = K_prev + I_t - delta * K_prev
        
        # Factor prices
        w_t = phi_L * Y_t / L[t]
        i_t = phi_K * Y_t / K_prev
        
        return (K_t, A_t), (Y_t, phi_K, phi_L, w_t, i_t)
    
    # ── Run transition ──
    (K_final, A_final), states = jax.lax.scan(
        transition, (K, A), jnp.arange(T)
    )
    Y_pred, phi_K_pred, phi_L_pred, w_pred, i_pred = states
    
    # ── Observations ──
    numpyro.sample("obs_y", dist.Normal(jnp.log(Y_pred), sigma_y),
                   obs=jnp.log(obs_y))
    if obs_w is not None:
        numpyro.sample("obs_w", dist.Normal(jnp.log(w_pred), sigma_w),
                       obs=jnp.log(obs_w))
    if obs_i is not None:
        numpyro.sample("obs_i", dist.Normal(i_pred, sigma_i), obs=obs_i)
    if obs_phi_k is not None:
        numpyro.sample("obs_phi_k", dist.Normal(phi_K_pred, sigma_phik),
                       obs=obs_phi_k)
```

### 4.3 Hierarchical Multi-Country Extension

The single-country SSMs above are extended to hierarchical (multi-level) models with partial pooling:

```python
def model_allen_hierarchical(countries_data):
    """Hierarchical Allen model for multi-country panels.
    
    Structure:
        Global: σ_KL, μ_sK, σ_sK (shared across countries)
        Country: s_K_c ~ Normal(μ_sK, σ_sK), and similar for other params
        Within-country: same dynamics as model_allen()
    """
    # ── Global hyperparameters ──
    mu_sK = numpyro.sample("mu_sK", dist.Beta(2.0, 8.0))
    sigma_sK = numpyro.sample("sigma_sK", dist.HalfNormal(0.05))
    
    mu_bKK = numpyro.sample("mu_bKK", dist.Normal(-2.0, 0.5))
    sigma_bKK = numpyro.sample("sigma_bKK", dist.HalfNormal(0.3))
    
    # (more hyperparameters...)
    
    # ── Per-country parameters (non-centered parameterization) ──
    for c, data in countries_data.items():
        # Country-level deviations
        z_sK = numpyro.sample(f"z_sK_{c}", dist.Normal(0, 1))
        s_K_c = numpyro.deterministic(f"s_K_{c}",
            mu_sK + sigma_sK * z_sK)  # non-centered
        
        # Country-specific Translog curvature
        z_bKK = numpyro.sample(f"z_bKK_{c}", dist.Normal(0, 1))
        b_KK_c = mu_bKK + sigma_bKK * z_bKK
        
        # Within-country Allen dynamics
        # (same transition as model_allen, using country-specific params)
        ...
```

**Why hierarchical:** Tests whether structural parameters (e.g., $\sigma_{KL}$, $s_K$) are universal or country-specific. If $\sigma_{s_K} \approx 0$ in posterior, capitalists' savings behavior is uniform across countries.

---

## 5. Structural Ablation Experiment Design

### 5.1 Core Methodology (inherited from FCH core)

```
For each theory T:
    1. Fit full SSM → compute WAIC_full
    2. Ablate one causal edge → refit → compute WAIC_ablated
    3. ΔWAIC = WAIC_ablated - WAIC_full
    4. If ΔWAIC ≫ 0 → the ablated edge carries significant explanatory power
```

### 5.2 Experiment Matrix

| Experiment | Data | Theories Compared | Key Metric | Expected Finding |
|------------|------|------------------|------------|-----------------|
| **E1: UK Historical** | Allen UK 1760–1913 | Standard Solow vs. Allen (σ=1 vs. σ≈0.2; sY vs. Kalecki savings) | ΔWAIC (remove class-savings edge) | Allen should dominate; σ_KL posterior should exclude 1 |
| **E2: Cross-Country Distribution** | WID panel, 40 countries, 1950–2020 | Allen vs. Kaldor vs. Pasinetti | WAIC ranking; Granger causality $I/Y$ ↔ $\phi_K$ | Direction of causality will distinguish demand-driven (Kaldor) from supply-driven (Allen) |
| **E3: Profit Rate Determination** | WID + PWT, 50 countries, 1960–2020 | Marginal productivity (Allen/Pasinetti) vs. Sraffian (wage-profit frontier) | Nested WAIC; posterior of "MPK edge" | If Sraffian model has non-inferior WAIC, MPK is not empirically necessary |
| **E4: Specialization Thresholds** | KOF + Maddison, 130 countries, 1970–2018 | Yang (regime-switching) vs. Solow (smooth) | Likelihood ratio; bimodality test in τ < τ̂₁ countries | Should detect threshold effects in institution-poor countries |
| **E5: Falling Rate of Profit** | WID + PWT, 20 OECD, 1960–2020 | Marx vs. AR(1) vs. Minsky | Posterior of $\gamma_{\text{tech}}$; crisis regime detection | If $\gamma_{\text{tech}} > 0$ in posterior, Marxian mechanism is supported |
| **E6: All-Theory Bakeoff** | Full panel, 50+ countries | All 10 theories | WAIC ranking; dynamic model weights via BMA | No single theory dominates all countries/periods; model averaging improves forecasts |

### 5.3 Edge Ablation for the Allen Model (detailed example)

```
Model 4a: Full Allen
    Edges: Translog production + Kalecki savings + capital accumulation + tech growth

Model 4b: Remove Translog (use Cobb-Douglas, σ=1)
    → Tests whether variable shares matter

Model 4c: Remove Kalecki savings (use I = sY)
    → Tests whether distribution-dependent savings matter

Model 4d: Remove both
    → Standard Solow model (Cobb-Douglas + I = sY)
```

The WAIC degradation from 4a→4b measures the importance of variable factor shares; 4a→4c measures the importance of class-based savings.

---

## 6. Multi-Country Prediction System

### 6.1 Architecture

```
┌─────────────────────────────────────────────────────────┐
│              Multi-Theory Ensemble Predictor              │
├─────────────────────────────────────────────────────────┤
│                                                           │
│  Data Layer                                               │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐       │
│  │  PWT    │ │   WID   │ │ Maddison│ │   KOF   │ ...   │
│  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘       │
│       └───────────┴───────────┴───────────┘             │
│                        │                                  │
│  Model Layer (parallel)                                  │
│  ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐           │
│  │ Allen  │ │ Kaldor │ │Sraffian│ │  Yang  │ ...       │
│  │  SSM   │ │  SSM   │ │  SSM   │ │  SSM   │           │
│  └───┬────┘ └───┬────┘ └───┬────┘ └───┬────┘           │
│      └──────────┴──────────┴──────────┘                 │
│                       │                                   │
│  Ensemble Layer                                          │
│  ┌─────────────────────────────────────────────┐        │
│  │  Bayesian Model Averaging (BMA)               │        │
│  │  w_i(t) ∝ exp(-WAIC_i(t) / 2)                │        │
│  │  ŷ(t+h) = Σ w_i · ŷ_i(t+h)                   │        │
│  │                                               │        │
│  │  Uncertainty decomposition:                   │        │
│  │  Var_total = Var_within_model + Var_between    │        │
│  │                                               │        │
│  │  Theory-disagreement signal:                  │        │
│  │  if max(ŷ_i) - min(ŷ_i) > 2σ → alert          │        │
│  └─────────────────────────────────────────────┘        │
│                                                           │
│  Output: per-country forecasts (1Y, 3Y, 5Y)             │
│  ┌─────────────────────────────────────────────┐        │
│  │  Country  | GDP_growth | φ_K    | Crisis_risk│        │
│  │  China    | 4.2±1.1%  | 0.38→0.42 | 15%      │        │
│  │  USA      | 2.1±0.8%  | 0.35→0.33 | 8%       │        │
│  │  India    | 6.5±1.8%  | 0.42→0.45 | 22%      │        │
│  │  ...      | ...        | ...      | ...      │        │
│  └─────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────┘
```

### 6.2 Dynamic Model Weighting

Weights are updated dynamically based on rolling-window predictive performance:

```python
def update_weights(models, data_window):
    """Bayesian model averaging with dynamic weights.
    
    w_i ∝ exp(-WAIC_i / 2) * prior_i
    
    Where WAIC_i is computed on the most recent validation window.
    This allows model weights to shift as economic regimes change.
    """
    waics = {name: compute_waic(m.fit(data_window))
             for name, m in models.items()}
    log_weights = {name: -w / 2 for name, w in waics.items()}
    # Softmax
    max_lw = max(log_weights.values())
    weights = {name: np.exp(lw - max_lw)
               for name, lw in log_weights.items()}
    total = sum(weights.values())
    return {name: w / total for name, w in weights.items()}
```

### 6.3 When Models Disagree — The Value of Theory Diversity

A critical output of the ensemble is **theory disagreement**:

```
if max(predictions) - min(predictions) > 2 * avg_uncertainty:
    → "High theory disagreement: structural uncertainty is large"
    → Which theories disagree?
    → What prior conditions make each theory's prediction more plausible?
```

This is valuable because:
- When all models agree → prediction is robust to theoretical assumptions
- When models disagree → we identify **exactly which theoretical assumptions drive the divergence** — this is actionable intelligence for policymakers

### 6.4 Evaluation Metrics

| Metric | Formula | What It Measures |
|--------|---------|-----------------|
| **Point RMSE** | $\sqrt{\frac{1}{n}\sum (y_t - \hat{y}_t)^2}$ | Absolute forecast accuracy vs. ARIMA baseline |
| **CRPS** | $\int (F(z) - \mathbb{1}_{z \ge y})^2 dz$ | Full distributional forecast quality |
| **Sign accuracy** | $\frac{1}{n}\sum \mathbb{1}[\text{sign}(\hat{y}_t) = \text{sign}(y_t)]$ | Directional prediction |
| **Regime detection** | Confusion matrix: predicted crisis vs. actual crisis | Marx/Minsky early-warning value |
| **WAIC stability** | $\text{std}(\text{WAIC}_i)$ across rolling windows | Model reliability over time |
| **Ensemble CRPS gain** | $\text{CRPS}_{\text{ensemble}} / \text{CRPS}_{\text{best-single}}$ | Value of theory diversity |

---

## 7. Implementation Roadmap

### Phase 1: Theory Encoding + UK Validation (2–3 weeks)

**Goal:** Reproduce Allen (2009) results with Bayesian methods, establish baseline.

| Task | Output | Dependencies |
|------|--------|-------------|
| Encode `model_allen()` in `macro/models/allen_ssm.py` | Working SSM with MCMC inference | None |
| Digitize Allen UK 1760–1913 data from paper appendix | `macro/data/allen_uk.csv` | Allen (2009) PDF |
| Run Allen vs. Standard Solow ablation on UK data | WAIC table, posterior of $\sigma_{KL}$ | model_allen, data |
| Verify: posterior of $\sigma_{KL}$ should exclude 1 at 95% CI | Replication of Allen's key finding | Above |
| Document results in `results/allen_uk_replication.json` | Replication report | Above |

**Exit criteria:** Allen model WAIC < Standard Solow WAIC by ≥ 5 points; 95% CI of $\sigma_{KL}$ below 0.5.

### Phase 2: Multi-Country Data Pipeline (1–2 weeks)

**Goal:** Build harmonized panel data infrastructure.

| Task | Output | Dependencies |
|------|--------|-------------|
| Implement `macro/data/multinational.py` | `MultiCountryPanel` class | PWT, WID, KOF API access |
| Build PWT → theory-variable mapping | `build_panel()` for 80+ countries | PWT 10.01 download |
| Build WID distribution data loader | $\phi_K, \phi_L$ time series per country | WID bulk download |
| KOF $\tau$ proxy construction | Transaction efficiency index per country/year | KOF data |
| Data quality report: coverage, gaps, outliers | `results/data_quality_report.json` | Above |

### Phase 3: Full Theory Suite + Cross-Country Ablation (2–3 weeks)

**Goal:** All 10 theories in hierarchical SSM form, cross-country WAIC ranking.

| Task | Output | Dependencies |
|------|--------|-------------|
| Encode `model_kaldor()`, `model_pasinetti()` | Two new SSM files | Phase 1 patterns |
| Encode `model_sraffa()` (reduced form) | Sraffian SSM | WIOD data (or proxy) |
| Encode `model_yang()` (Markov-switching) | Yang SSM | KOF $\tau$ data |
| Encode `model_marx()` (regime-switching crisis) | Marx SSM | WID $\phi_K$, PWT $K/Y$ |
| Hierarchical versions of all models | `model_*_hierarchical()` for 8 models | Phase 2 data |
| Run Experiment E6: All-Theory Bakeoff | WAIC ranking across 50 countries | All models + data |
| Granger causality analysis (like FCH core did for history theories) | `results/macro_granger_causal.json` | All models |

### Phase 4: Prediction Ensemble (2–3 weeks)

**Goal:** Operational multi-country, multi-horizon forecasting.

| Task | Output | Dependencies |
|------|--------|-------------|
| Implement BMA weight updater | `macro/ensemble/bma.py` | Phase 3 models |
| Rolling-window validation framework | `macro/ensemble/rolling_eval.py` | Phase 2 data |
| Theory-disagreement detector | `macro/ensemble/disagreement.py` | BMA |
| Run 10-year backtest (2014–2023) on 30 countries | `results/ensemble_backtest.json` | All above |
| Compare ensemble CRPS vs. best single model | Quantify value of theory diversity | Backtest |
| Generate per-country forecast dashboard data | `results/forecasts_2024/` | Backtest |

### Phase 5: Documentation & Paper (1–2 weeks)

**Goal:** Produce paper draft + documentation.

| Task | Output |
|------|--------|
| Write paper: "Structural Ablation of Growth-Distribution Theories: A Bayesian State-Space Approach" | Draft in `results/` |
| Update ROADMAP.md with macro module status | Updated roadmap |
| Create visualization notebooks | `notebooks/macro_ablation_viz.ipynb` |
| Publish per-country forecasts | `results/forecasts_2024/` as CSV + interactive HTML |

---

## 8. Alignment with Existing FCH Architecture

The macro module extension fits naturally into the existing project structure:

```
Formalized-Chinese-History/
├── fch/
│   └── model/
│       └── theory_dynamics.py          ← Historical theories (Jin, Turchin, etc.)
│           └── [NEW] macro_dynamics.py  ← Macro-economic theory dynamics
├── macro/                               ← Existing macro SSM module
│   ├── models/
│   │   ├── dsge_ssm.py                 ← Existing: AR1, RBC, NK, Minsky
│   │   ├── macro_ssm_v2.py             ← Existing: edge-ablation framework
│   │   ├── allen_ssm.py                ← [NEW] Theory 4
│   │   ├── kaldor_ssm.py               ← [NEW] Theory 5
│   │   ├── pasinetti_ssm.py            ← [NEW] Theory 6
│   │   ├── sraffa_ssm.py               ← [NEW] Theory 7
│   │   ├── yang_ssm.py                 ← [NEW] Theory 8
│   │   └── marx_ssm.py                 ← [NEW] Theory 9
│   ├── data/
│   │   ├── fred_data.py                ← Existing: US FRED
│   │   ├── allen_uk.py                 ← [NEW] Allen UK historical
│   │   └── multinational.py            ← [NEW] PWT+WID+KOF+Maddison panel
│   ├── ensemble/                        ← [NEW] Prediction system
│   │   ├── bma.py
│   │   ├── rolling_eval.py
│   │   └── disagreement.py
│   └── results/                         ← Existing + new outputs
├── specs/
│   ├── MACRO_MULTI_MODEL_PREDICTION.md  ← This document
│   └── ...
└── ROADMAP.md                           ← Update with macro Phase
```

**Code reuse from FCH core:**
- `run_mcmc()` with timeout protection (already in `dsge_ssm.py`)
- `compute_waic()` for model comparison
- Structural ablation pattern (edge flags, `MacroModel` class from v2)
- Granger causality testing framework (from `results/granger_causal_test.json`)
- NGA-level hierarchical modeling pattern (from `fch/model/theory_dynamics.py`)

---

## 9. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| WID/PWT data access issues | Low | High — blocks Phase 2 | Multiple fallback sources (Maddison, World Bank); synthetic data benchmark |
| Translog SSM unidentifiable with MCMC | Medium | Medium — Phase 1 blocked | Start with Cobb-Douglas (5 params), graduate to Translog only if SBC passes; use Allen's calibrated values as informative priors |
| Sraffa SSM too complex for initial experiments | Medium | Low — Phase 3 has 8 other models | Start with reduced-form (single wage-profit elasticity param); full I-O table version is stretch goal |
| Regime-switching models (Yang, Marx) have poor MCMC mixing | Medium | Medium | Use discrete relaxation (soft threshold), Rao-Blackwellized particle filter as fallback |
| Ensemble doesn't outperform best single model | Low | Low — even negative result is publishable | Document when/why theory diversity doesn't help; identify conditions where it does |
| MCMC runtime too long for 50-country hierarchical models | Medium | Medium | Use MAP initialization, limit chains, country stratification (fit on representative subset first) |

---

## 10. Expected Contributions

1. **Methodological:** First application of Bayesian SSM structural ablation to the full spectrum of growth-distribution theories (neoclassical, Post-Keynesian, Sraffian, inframarginal, Marxian) in a unified statistical framework

2. **Empirical:** Quantified evidence on which causal edges (technology → distribution, distribution → savings, investment → profit share, transaction efficiency → specialization) are "load-bearing" in cross-country macro data

3. **Historical:** Bayesian re-analysis of Allen (2009) UK data using MCMC rather than calibration, producing full posterior distributions for Translog parameters and the capital-labor elasticity of substitution — a direct contribution to the *Explorations in Economic History* literature

4. **Predictive:** An operational multi-model ensemble forecasting system for 50+ countries, with theory-disagreement early-warning signals — valuable for central banks, development agencies, and macro policy analysis

5. **Philosophical:** A systematic test of the "Cambridge capital controversy" in empirical terms — does the marginal productivity theory of distribution survive structural ablation against Sraffian alternatives when fitted to actual data?

---

## Appendix A: Naming Convention

Following FCH project conventions (`sim_jin_3d`, `sim_turchin`, etc.):

```
# Dynamics functions (deterministic simulation, in fch/model/macro_dynamics.py)
sim_allen(T, ...)       → Allen modified Solow
sim_kaldor(T, ...)      → Kaldor growth-distribution
sim_pasinetti(T, ...)   → Pasinetti long-run
sim_sraffa(T, A, l, ...)→ Sraffian linear production
sim_yang(T, ...)        → Yang specialization regime-switching
sim_marx(T, ...)        → Marx falling rate of profit

# SSM functions (Bayesian inference, in macro/models/*.py)
model_allen(obs, ...)      → NumPyro SSM
model_allen_hierarchical(panel, ...) → Hierarchical multi-country
```

## Appendix B: Relationship to Existing Literature

This project extends and integrates:

| Prior Work | Relationship |
|------------|-------------|
| Allen (2009) *Engels' Pause* | Direct Bayesian re-estimation of Translog parameters; previously calibrated, now inferred |
| McAdam & Willman (2006) CES estimation | Our Translog SSM generalizes their approach with time-varying shares |
| Antràs (2004) *Is the US aggregate production function Cobb-Douglas?* | We extend his question to cross-country panels with structural ablation |
| Chirinko (2008) $\sigma$ survey | We provide MCMC-based posterior intervals rather than point estimates |
| Barro & Sala-i-Martin growth regressions | We replace regression with structural SSM; theory edges are tested, not control variables |
| Piketty (2014) *Capital* | We formalize the $r > g$ mechanism as one structural edge among many, testable in ablation |
| Foley & Michl (1999) *Growth and Distribution* | Our Sraffian SSM gives their classical model an empirical Bayesian implementation |
| FCH core (this project) | Shares methodology (NumPyro + structural ablation + hierarchical modeling); extends from historical to contemporary macro |
