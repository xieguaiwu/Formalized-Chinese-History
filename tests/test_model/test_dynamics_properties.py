"""Property-based tests for fch.model.dynamics — sim_jin via Hypothesis.

Covers boundedness, monotonicity, conservation, parameter sensitivity,
and repair response as defined in Issue #3.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import assume, given, settings, strategies as st

from fch.model.dynamics import compute_brittleness, sim_jin

# ---------------------------------------------------------------------------
# Shared strategy helpers
# ---------------------------------------------------------------------------

gamma_st = st.floats(min_value=1e-9, max_value=0.1).filter(lambda x: x > 0)
"""Gamma in (0, 0.1] — decay coefficient."""

rho_st = st.floats(min_value=1e-9, max_value=1.0).filter(
    lambda x: 0 < x < 1
)
"""Rho in (0, 1) — repair strength."""

rho_strong_st = st.floats(min_value=0.11, max_value=1.0).filter(
    lambda x: 0.11 <= x < 1.0
)
"""Rho >= 0.11 — strong enough to guarantee D drops on repair (see proof in test_repair_drops_D)."""

T_st = st.integers(min_value=10, max_value=500)

no_repair_st = st.just("zeros")
"""Strategy that always yields a zero repair schedule (constructed in test body)."""


# ---------------------------------------------------------------------------
# Boundedness
# ---------------------------------------------------------------------------

@given(gamma=gamma_st, rho=rho_st, T=T_st)
@settings(max_examples=200)
def test_boundedness_no_repair(gamma: float, rho: float, T: int) -> None:
    """No NaN or Inf in I or D when running without any repair events."""
    repair = np.zeros(T, dtype=np.float64)
    Z = sim_jin(gamma, rho, T, repair_schedule=repair)
    assert Z.shape == (2, T)
    assert not np.any(np.isnan(Z)), f"NaN found at gamma={gamma}, rho={rho}, T={T}"
    assert not np.any(np.isinf(Z)), f"Inf found at gamma={gamma}, rho={rho}, T={T}"
    assert np.all(np.isfinite(Z))


@given(gamma=gamma_st, rho=rho_st, T=T_st)
@settings(max_examples=200)
def test_boundedness_single_repair(gamma: float, rho: float, T: int) -> None:
    """No NaN or Inf with a single mid-simulation repair event."""
    repair = np.zeros(T, dtype=np.float64)
    repair[T // 2] = 1.0
    Z = sim_jin(gamma, rho, T, repair_schedule=repair)
    assert Z.shape == (2, T)
    assert np.all(np.isfinite(Z))


@given(gamma=gamma_st, rho=rho_st, T=st.integers(min_value=50, max_value=500))
@settings(max_examples=150)
def test_boundedness_multiple_repairs(gamma: float, rho: float, T: int) -> None:
    """No NaN or Inf with periodic repair events (every ~25 steps)."""
    repair = np.zeros(T, dtype=np.float64)
    for t in range(20, T, 25):
        repair[t] = 1.0
    Z = sim_jin(gamma, rho, T, repair_schedule=repair)
    assert np.all(np.isfinite(Z))


# ---------------------------------------------------------------------------
# Monotonicity (D non-decreasing without repair)
# ---------------------------------------------------------------------------

@given(gamma=gamma_st, rho=rho_st, T=T_st)
@settings(max_examples=200)
def test_D_non_decreasing_without_repair(gamma: float, rho: float, T: int) -> None:
    """Without repair, D[t] >= D[t-1] for all t (actually strictly increasing).

    Proof sketch: I[t] = I[t-1] * (1 - gamma * D[t-1]). Since D[t-1] >= 0
    and gamma > 0, I[t] <= I[t-1] <= I[0] = 0.9. Hence 1 - I[t-1] >= 0.1 > 0,
    so D[t] = D[t-1] + 0.01*(1 - I[t-1]) > D[t-1].
    """
    repair = np.zeros(T, dtype=np.float64)
    Z = sim_jin(gamma, rho, T, repair_schedule=repair)
    D = Z[1]
    diffs = np.diff(D)
    assert np.all(diffs >= 0), (
        f"D not non-decreasing at gamma={gamma}, rho={rho}, T={T}. "
        f"First violation index: {np.argmax(diffs < 0)}"
    )


# ---------------------------------------------------------------------------
# Conservation (I never exceeds 1.0)
# ---------------------------------------------------------------------------

@given(
    gamma=gamma_st,
    rho=rho_st,
    T=T_st,
    repair_mode=st.sampled_from(["none", "single", "multi"]),
)
@settings(max_examples=250)
def test_I_never_exceeds_one(
    gamma: float, rho: float, T: int, repair_mode: str
) -> None:
    """Integration I[t] never exceeds 1.0 regardless of repair pattern.

    Proof: I[0] = 0.9. I[t] = I[t-1] * (1 - gamma * D[t-1]).
    Since gamma*D[t-1] >= 0, the multiplier is <= 1, so I[t] <= I[t-1] <= 0.9 < 1.
    """
    if repair_mode == "none":
        repair = np.zeros(T, dtype=np.float64)
    elif repair_mode == "single":
        repair = np.zeros(T, dtype=np.float64)
        repair[T // 2] = 1.0
    else:
        repair = np.zeros(T, dtype=np.float64)
        for t in range(10, T, 20):
            repair[t] = 1.0

    Z = sim_jin(gamma, rho, T, repair_schedule=repair)
    I = Z[0]
    assert np.all(I <= 1.0), (
        f"I exceeded 1.0: max={np.max(I):.4f} at gamma={gamma}, rho={rho}, T={T}"
    )
    # Tighter bound: I should never exceed its initial value
    assert np.all(I <= 0.9 + 1e-12), (
        f"I exceeded 0.9: max={np.max(I):.4f} at gamma={gamma}, rho={rho}, T={T}"
    )


# ---------------------------------------------------------------------------
# Parameter sensitivity (gamma near 0 → I stays near 0.9)
# ---------------------------------------------------------------------------

@given(
    gamma=st.floats(min_value=0.0, max_value=1e-5).filter(lambda x: x >= 0),
    rho=rho_st,
    T=st.integers(min_value=100, max_value=500),
)
@settings(max_examples=100)
def test_small_gamma_keeps_I_near_09(gamma: float, rho: float, T: int) -> None:
    """With gamma <= 1e-5, I stays close to its initial 0.9.

    Proof: D[t] <= 0.1 + t*0.01 (no repair, D monotonic).
    For T <= 500: D_max <= 5.09. Per-step decay factor:
    1 - gamma*D_max >= 1 - 1e-5*5.09 = 0.9999491.
    I[T-1] >= 0.9 * 0.9999491^499 >= 0.9 * 0.9749 ≈ 0.877.
    Threshold of 0.85 provides safety margin.
    """
    repair = np.zeros(T, dtype=np.float64)
    Z = sim_jin(gamma, rho, T, repair_schedule=repair)
    I = Z[0]
    assert np.all(I >= 0.85), (
        f"I dropped below 0.85: min={np.min(I):.4f} at gamma={gamma}, rho={rho}, T={T}"
    )


@given(
    gamma=st.just(0.0),
    rho=rho_st,
    T=T_st,
)
@settings(max_examples=50)
def test_zero_gamma_I_constant(gamma: float, rho: float, T: int) -> None:
    """With gamma=0, integration stays exactly at 0.9 for all t."""
    repair = np.zeros(T, dtype=np.float64)
    Z = sim_jin(gamma, rho, T, repair_schedule=repair)
    I = Z[0]
    np.testing.assert_allclose(I, 0.9, atol=1e-15)


# ---------------------------------------------------------------------------
# Repair response (D drops when repair fires)
# ---------------------------------------------------------------------------

@given(
    gamma=gamma_st,
    rho=rho_strong_st,
    T=st.integers(min_value=3, max_value=500),
)
@settings(max_examples=200)
def test_repair_drops_D_single(gamma: float, rho: float, T: int) -> None:
    """When a single repair fires at time r (>=1), D[r] < D[r-1].

    Proof: D[r] = D[r-1] + 0.01*(1 - I[r-1]) - rho*D[r-1].
    D[r] < D[r-1]  ⇔  0.01*(1 - I[r-1]) < rho*D[r-1].
    Since I[r-1] ∈ [0, 0.9] → 0.01*(1-I[r-1]) ≤ 0.01 and
    D[r-1] ≥ 0.1 (D never decreased before first repair), we need rho > 0.1.
    The rho_strong_st strategy enforces rho >= 0.11, guaranteeing the drop.
    """
    rep_step = np.random.default_rng(0).integers(1, T)  # deterministic pseudo-random
    repair = np.zeros(T, dtype=np.float64)
    repair[rep_step] = 1.0
    Z = sim_jin(gamma, rho, T, repair_schedule=repair)
    D = Z[1]
    assert D[rep_step] < D[rep_step - 1], (
        f"D did not drop at repair step {rep_step}: "
        f"D[{rep_step}]={D[rep_step]:.6f}, D[{rep_step - 1}]={D[rep_step - 1]:.6f}, "
        f"gamma={gamma}, rho={rho}, T={T}"
    )


@given(
    gamma=gamma_st,
    rho=rho_strong_st,
    T=st.integers(min_value=30, max_value=500),
)
@settings(max_examples=150)
def test_repair_drops_D_periodic(gamma: float, rho: float, T: int) -> None:
    """With periodic repairs (every 20 steps from step 15), D drops at each repair.

    For rho >= 0.11, the same inequality from test_repair_drops_D_single applies
    to each individual repair event against the local D[t-1] >= 0.1 condition.
    """
    period = 20
    start = 15
    repair = np.zeros(T, dtype=np.float64)
    for t in range(start, T, period):
        repair[t] = 1.0
    Z = sim_jin(gamma, rho, T, repair_schedule=repair)
    D = Z[1]
    for t in range(start, T, period):
        if t < T:
            assert D[t] < D[t - 1], (
                f"D did not drop at periodic repair t={t}: "
                f"D[t]={D[t]:.6f}, D[t-1]={D[t-1]:.6f}, "
                f"gamma={gamma}, rho={rho}, T={T}"
            )


# ---------------------------------------------------------------------------
# Edge cases / sanity
# ---------------------------------------------------------------------------

def test_sim_jin_default_repair() -> None:
    """Default behaviour: single repair at T//2 gives consistent shape."""
    Z = sim_jin(0.05, 0.3, 100)
    assert Z.shape == (2, 100)
    assert np.all(np.isfinite(Z))
    # D should drop at T//2 = 50
    D = Z[1]
    assert D[50] < D[49]


def test_compute_brittleness_shape() -> None:
    """Brittleness computation preserves shape."""
    Z = sim_jin(0.05, 0.3, 100)
    B = compute_brittleness(Z)
    assert B.shape == (100,)
    assert np.all(np.isfinite(B))
    assert np.all(B >= 0)


def test_repair_schedule_length_mismatch_raises() -> None:
    """ValueError when repair_schedule length != T."""
    with pytest.raises(ValueError, match="repair_schedule length"):
        sim_jin(0.05, 0.3, 10, repair_schedule=np.array([0.0, 1.0]))
