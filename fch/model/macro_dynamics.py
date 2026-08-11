"""
Macroeconomic growth-distribution theory dynamics.

Structurally distinct dynamics for 6 macro theories, mirroring
``fch/model/theory_dynamics.py`` but for contemporary macro theories.
Each sim function accepts ``(T, **params)`` and returns an
``np.ndarray`` of shape ``(dim, T)``.

Theories (spec: specs/MACRO_MULTI_MODEL_PREDICTION.md):
  - sim_allen:    Allen (2009) modified Solow — Translog + Kalecki savings
  - sim_kaldor:   Kaldor (1955/56) growth-distribution — investment-driven shares
  - sim_pasinetti:Pasinetti (1962) Cambridge equation — r = g / s_K
  - sim_sraffa:   Sraffa (1960) wage-profit frontier — no marginal product of capital
  - sim_yang:     Yang & Ng (1993) inframarginal specialization — regime switching
  - sim_marx:     Marx (1894) falling rate of profit — c/v drift + crisis reset
"""

from __future__ import annotations

import numpy as np

# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _pos(x: float | np.ndarray) -> np.ndarray:
    """Floor at a small positive epsilon (numerical stability for logs/ratios)."""
    return np.maximum(np.asarray(x, dtype=np.float64), 1e-10)


def _sigmoid(x: float | np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


# ═══════════════════════════════════════════════════════════════════
# 4. Allen Modified Solow (Engels' Pause) — 7D
# ═══════════════════════════════════════════════════════════════════

def sim_allen(
    T: int,
    s_K: float = 0.25,
    s_T: float = 0.25,
    delta: float = 0.03,
    g_A: float = 0.008,
    K0: float = 100.0,
    A0: float = 1.0,
    L_growth: float = 0.008,
    sigma_KL: float = 0.2,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Allen (2009) modified Solow with Translog production + Kalecki savings.

    Latent space: ``[K, A, Y, phi_K, phi_L, w, i]``

    Translog coefficients are derived from ``sigma_KL`` via a calibrated
    construction consistent with Allen's Table 2 magnitudes (b_KL positive,
    b_KK negative -> low substitution). The default ``sigma_KL=0.2``
    reproduces the Engels' pause: a rising profit share and stagnant wage
    during the first half of the 19th century.

    Kalecki savings: ``I_t = (s_K * phi_K + s_T * phi_T) * Y_t`` — investment
    depends on the functional distribution of income (class-based savings).

    Returns array of shape (7, T).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    # ── Translog curvature from sigma_KL (ratio form) ──
    # Allen (2009) Table 2 gives b_KK=-2.067, b_KL=+1.729 for the ABSOLUTE
    # log-level form.  In the portable ratio form, shares are driven by
    # ln(K/AL) and ln(T/AL); coefficients are re-calibrated so that
    # phi_K moves 0.10 -> 0.32 (1770 -> 1860) when ln(K/AL) falls by ~0.36
    # (capital accumulation lagging effective labour, the Engels' pause).
    # sigma_KL = 1 -> scale = 0 -> constant shares (Cobb-Douglas).
    scale = (1.0 - sigma_KL) / 0.8
    b_KK = -0.35 * scale
    b_KL = 0.30 * scale
    b_KT = 0.05 * scale
    b_LL = -0.30 * scale
    b_LT = 0.00 * scale

    # Base-year (1770) factor shares from Allen: phi_L=0.68, phi_K=0.10, phi_T=0.22
    phi_K0, phi_L0 = 0.10, 0.68

    K = np.empty(T)
    A = np.empty(T)
    Y = np.empty(T)
    phi_K = np.empty(T)
    phi_L = np.empty(T)
    w = np.empty(T)
    i = np.empty(T)

    K_prev = K0
    A_prev = A0
    L = 1.0
    T_land = 1.0
    # Capital-output ratio ~2.5 (historical industrial economies)
    Y_prev = K0 * 0.4

    # Intercepts chosen so shares equal the 1770 benchmark at t=0
    lnK0 = np.log(K0)
    lnAL0 = np.log(A0 * L)
    lnT0 = np.log(T_land)
    aK = phi_K0 - b_KK * lnK0 - b_KL * lnAL0 - b_KT * lnT0
    aL = phi_L0 - b_KL * lnK0 - b_LL * lnAL0 - b_LT * lnT0

    lnAL_prev = lnAL0
    lnK_prev = lnK0
    for t in range(T):
        L *= (1.0 + L_growth)
        A_prev = A_prev * (1.0 + g_A)

        lnK = np.log(_pos(K_prev))
        lnAL = np.log(_pos(A_prev * L))
        lnT = np.log(_pos(T_land))

        # Shares as functions of LOG RATIOS: a rise in ln(AL) with K lagging
        # raises phi_K (Engels' pause); sigma_KL = 1 -> b = 0 -> CD shares.
        phi_K_t = aK + b_KK * lnK + b_KL * lnAL + b_KT * lnT
        phi_L_t = aL + b_KL * lnK + b_LL * lnAL + b_LT * lnT
        phi_T_t = 1.0 - phi_K_t - phi_L_t

        # Divisia growth accounting (Tornqvist): share-weighted input growth.
        # Capital enters production with a one-period lag (standard Solow
        # discretisation), so dlnK uses the previous period's capital.
        dlnAL = lnAL - lnAL_prev
        dlnK = 0.0 if t == 0 else lnK - lnK_prev
        Y_t = Y_prev * np.exp(phi_K_t * dlnK + phi_L_t * dlnAL)

        I_t = (s_K * phi_K_t + s_T * phi_T_t) * Y_t
        K_t = K_prev + I_t - delta * K_prev

        K[t], A[t], Y[t] = K_prev, A_prev, Y_t
        phi_K[t], phi_L[t] = phi_K_t, phi_L_t
        w[t] = phi_L_t * Y_t / L
        i[t] = phi_K_t * Y_t / _pos(K_prev)

        lnK_prev = lnK
        lnAL_prev = lnAL
        K_prev = K_t
        Y_prev = Y_t

    return np.stack([K, A, Y, phi_K, phi_L, w, i])


# ═══════════════════════════════════════════════════════════════════
# 5. Kaldor Growth-Distribution — 4D
# ═══════════════════════════════════════════════════════════════════

def sim_kaldor(
    T: int,
    s_P: float = 0.30,
    s_W: float = 0.0,
    alpha_0: float = 0.10,
    alpha_1: float = 0.20,
    delta: float = 0.05,
    g_base: float = 0.02,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Kaldor's growth-distribution model (investment determines profit share).

    Latent space: ``[P/Y, I/Y, K/Y, g]``

    Key structural edge (INVERTED vs marginal-productivity theory):
    ``(P/Y)_t = (I/Y)_t / (s_P - s_W) - s_W / (s_P - s_W)`` — the profit share is
    determined by investment demand, not by the marginal product of capital.

    Returns array of shape (4, T).
    """
    if rng is None:
        rng = np.random.default_rng(1)

    PY = np.empty(T)
    IY = np.empty(T)
    KY = np.empty(T)
    g = np.empty(T)

    PY[0] = 0.25
    IY[0] = 0.10
    KY[0] = 3.0
    g[0] = g_base

    for t in range(1, T):
        # Investment demand responds to past profitability
        IY[t] = alpha_0 + alpha_1 * PY[t - 1]
        # Distribution: profit share determined by investment
        PY[t] = (IY[t] - s_W) / _pos(s_P - s_W)
        # Accumulation
        KY[t] = KY[t - 1] * (1.0 - delta) + IY[t]
        # Growth driven by accumulation (Cambridge: g = s_P * r)
        g[t] = g_base + 0.05 * (PY[t] - 0.25)

    return np.stack([PY, IY, KY, g])


# ═══════════════════════════════════════════════════════════════════
# 6. Pasinetti Cambridge Equation — 4D
# ═══════════════════════════════════════════════════════════════════

def sim_pasinetti(
    T: int,
    s_K: float = 0.25,
    g_mean: float = 0.02,
    g_cycle: float = 0.01,
    period: int = 30,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pasinetti long-run equilibrium: the profit rate equals g / s_K.

    Latent space: ``[r, g, s_K, K/Y]``

    Key structural claim: no production function is needed; ``r`` is
    determined solely by the growth rate and capitalists' savings propensity.
    ``K/Y`` (the Cambridge capital-output ratio) adjusts passively.

    Returns array of shape (4, T).
    """
    if rng is None:
        rng = np.random.default_rng(2)

    r = np.empty(T)
    g = np.empty(T)
    KY = np.empty(T)

    t_arr = np.arange(T)
    g = g_mean + g_cycle * np.sin(2 * np.pi * t_arr / period)
    r = g / _pos(s_K)
    KY = 1.0 / _pos(s_K) * np.ones(T)  # K/Y = s_K^{-1} in the Cambridge steady state

    return np.stack([r, g, np.full(T, s_K), KY])


# ═══════════════════════════════════════════════════════════════════
# 7. Sraffa Wage-Profit Frontier (reduced form) — 2D
# ═══════════════════════════════════════════════════════════════════

def sim_sraffa(
    T: int,
    R_max: float = 0.25,
    w_max: float = 1.0,
    r_0: float = 0.05,
    r_drift: float = 0.002,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sraffian classical production — wage-profit frontier (reduced form).

    Latent space: ``[r, w]``

    The wage rate is determined by the wage-profit frontier
    ``w(r) = w_max * (1 - r / R_max)`` — a linear approximation of
    ``w(r) = [1 - (1+r) * lambda_max(A)] / [l^T (I - (1+r)A)^{-1} e]``
    (spec §2.2 Theory 7). No aggregate production function, no marginal
    product of capital: r evolves independently, w follows the frontier.

    Returns array of shape (2, T).
    """
    if rng is None:
        rng = np.random.default_rng(3)

    r = r_0 + r_drift * np.arange(T)
    r = np.minimum(r, R_max * 0.98)
    w = w_max * (1.0 - r / _pos(R_max))

    return np.stack([r, w])


# ═══════════════════════════════════════════════════════════════════
# 8. Yang Xiaokai Inframarginal Specialization — 3D
# ═══════════════════════════════════════════════════════════════════

def sim_yang(
    T: int,
    tau_1: float = 0.4,
    tau_2: float = 0.7,
    beta: float = 1.0,
    A0: float = 1.0,
    A1: float = 2.5,
    tau_0: float = 0.2,
    tau_growth: float = 0.01,
    regime_sharpness: float = 20.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Yang Xiaokai's inframarginal economics — regime-switching specialization.

    Latent space: ``[tau, D, Y/L]``

    Division of labor depth ``D`` jumps discontinuously at transaction
    efficiency thresholds:
      - autarky:            tau < tau_1        -> D = 0
      - partial:      tau_1 <= tau < tau_2    -> D grows continuously
      - full specialization: tau >= tau_2     -> D = 1

    Soft thresholds via sigmoid (spec §2.2 Theory 8: ``regime_t ~
    Categorical(theta(tau_t))`` relaxed to continuous), so the dynamics
    are differentiable and MCMC-friendly.

    Returns array of shape (3, T).
    """
    if rng is None:
        rng = np.random.default_rng(4)

    tau = tau_0 + tau_growth * np.arange(T)
    tau = np.minimum(tau, 0.95)

    # Soft regime indicators (continuous relaxation of the discrete jumps)
    p1 = _sigmoid(regime_sharpness * (tau - tau_1))   # partial or full
    p2 = _sigmoid(regime_sharpness * (tau - tau_2))   # full specialization
    # D: 0 in autarky, ramps in partial regime, saturates at 1 in full regime
    D = p2 * 1.0 + (p1 - p2) * (tau - tau_1) / _pos(tau_2 - tau_1)
    D = np.clip(D, 0.0, 1.0)

    # Productivity: smooth gain as division of labor deepens
    YL = A0 + (A1 - A0) * (1.0 - np.exp(-3.0 * D))

    return np.stack([tau, D, YL])


# ═══════════════════════════════════════════════════════════════════
# 9. Marx Falling Rate of Profit — 4D
# ═══════════════════════════════════════════════════════════════════

def sim_marx(
    T: int,
    gamma_tech: float = 0.015,
    rho: float = 0.05,
    eta: float = 0.02,
    s0: float = 0.60,
    r_target: float = 0.10,
    r_threshold: float = 0.04,
    cv0: float = 3.0,
    crisis_reset: float = 0.7,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Marx's falling rate of profit with endogenous crisis regime.

    Latent space: ``[c/v, r, s', K/Y]``

    .. math::

        r_t     &= s'_t / (c/v_t + 1)                         (Marx's law)
        (c/v)_t &= (c/v)_{t-1} (1 + \\gamma_{tech}) - \\rho r_{t-1}
        s'_t    &= s'_{t-1} + \\eta (1 - r_{t-1} / r_{target})
        crisis:  if r_t < r_threshold -> (c/v) *= crisis_reset (devaluation)

    The organic composition of capital drifts upward (``gamma_tech > 0``),
    suppressing the profit rate; capital devaluation resets it in crises.

    Returns array of shape (4, T).
    """
    if rng is None:
        rng = np.random.default_rng(5)

    cv = np.empty(T)
    r = np.empty(T)
    sp = np.empty(T)
    KY = np.empty(T)

    cv[0] = cv0
    sp[0] = s0
    r[0] = sp[0] / (cv0 + 1.0)
    KY[0] = cv0 / (cv0 + 1.0)

    for t in range(1, T):
        cv_t = cv[t - 1] * (1.0 + gamma_tech) - rho * r[t - 1]
        sp_t = sp[t - 1] + eta * (1.0 - r[t - 1] / _pos(r_target))
        r_t = sp_t / (cv_t + 1.0)
        # Endogenous crisis: capital devaluation resets c/v
        if r_t < r_threshold:
            cv_t *= crisis_reset
            r_t = sp_t / (cv_t + 1.0)
        cv[t] = cv_t
        sp[t] = sp_t
        r[t] = r_t
        KY[t] = cv_t / (cv_t + 1.0)

    return np.stack([cv, r, sp, KY])


# ═══════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════

MACRO_THEORIES = {
    "allen": sim_allen,
    "kaldor": sim_kaldor,
    "pasinetti": sim_pasinetti,
    "sraffa": sim_sraffa,
    "yang": sim_yang,
    "marx": sim_marx,
}


def simulate_theory(name: str, T: int, **params) -> np.ndarray:
    """Dispatch to a theory's simulator by name.

    Args:
        name: one of ``MACRO_THEORIES`` keys.
        T: horizon.
        **params: theory parameters.

    Returns:
        (dim, T) array of latent trajectories.
    """
    if name not in MACRO_THEORIES:
        raise ValueError(
            f"Unknown macro theory '{name}'. Available: {sorted(MACRO_THEORIES)}"
        )
    return MACRO_THEORIES[name](T, **params)
