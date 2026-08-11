"""Tests for fch.model.macro_dynamics — the 6 theory simulators."""

import numpy as np
import pytest

from fch.model.macro_dynamics import (
    MACRO_THEORIES,
    sim_allen,
    sim_marx,
    sim_pasinetti,
    sim_sraffa,
    sim_yang,
    simulate_theory,
)


@pytest.mark.parametrize("name", sorted(MACRO_THEORIES))
def test_sim_shape_and_finite(name):
    out = MACRO_THEORIES[name](120)
    assert out.ndim == 2
    assert out.shape[1] == 120
    assert np.all(np.isfinite(out))


def test_simulate_theory_dispatch():
    assert simulate_theory("allen", 50).shape == (7, 50)
    with pytest.raises(ValueError):
        simulate_theory("nope", 50)


def test_allen_cobb_douglas_limiting_case():
    """sigma_KL = 1 must give constant factor shares (Cobb-Douglas)."""
    a = sim_allen(120, sigma_KL=1.0)
    assert np.allclose(a[3], a[3, 0], atol=1e-6)   # phi_K constant
    assert np.allclose(a[4], a[4, 0], atol=1e-6)   # phi_L constant


def test_allen_engels_pause_mechanism():
    """sigma_KL < 1 -> capital share RISES as effective labour outruns K."""
    a = sim_allen(120, sigma_KL=0.2)
    assert a[3, -1] > a[3, 0] + 0.05          # phi_K up
    assert a[4, -1] < a[4, 0] - 0.05          # phi_L down


def test_pasinetti_cambridge_equation():
    p = sim_pasinetti(100, s_K=0.25)
    assert np.allclose(p[0], p[1] / p[2], atol=1e-10)  # r = g / s_K


def test_marx_falling_rate():
    m = sim_marx(200, gamma_tech=0.015)
    assert m[1, -1] < m[1, 0]                  # profit rate falls
    assert m[0, -1] > m[0, 0]                  # c/v rises


def test_yang_specialization_transition():
    y = sim_yang(300, tau_0=0.2, tau_growth=0.01)
    assert y[1, 0] < 0.05                       # autarky: D ~ 0
    assert y[1, -1] > 0.95                      # full specialization: D ~ 1
    assert y[2, -1] > y[2, 0]                   # productivity up


def test_sraffa_frontier_negative_slope():
    s = sim_sraffa(100)
    assert np.all(np.diff(s[1]) <= 1e-12)            # w falls as r rises
    assert np.all(s[1] >= 0)
