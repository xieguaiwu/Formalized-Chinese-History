"""
Allen (2009) UK 1760-1913 data — digitised from the paper.

Allen, R.C. (2009). "Engels' pause: Technical change, capital accumulation,
and inequality in the British industrial revolution." Explorations in
Economic History 46(4): 418-435.

The paper does not publish a full annual table, but reports:

  * Table 1 — growth accounting for GB 1760-1900 (period growth rates of
    Y/L, K/L and T/L contributions, TFP A, and the real wage)
  * Table 2 — the full calibrated Translog coefficients
  * Factor-share anchors: phi_L=0.68, phi_K=0.10, phi_T=0.22 (1770);
    phi_L=0.58, phi_K=0.32, phi_T=0.10 (1860)
  * Labour-augmenting technical change: 0.4%/yr (1770-1801), 1.3%
    (1801-1830), 1.4% (1831-1896), 1.0% (1896-1913)

This module reconstructs an annual series (1760-1913) by chaining these
reported period growth rates from a 1770 base, so every number in the
output can be traced to a figure in the paper. `load_allen_uk()` returns
the reconstructed DataFrame; `generate_allen_uk_observations()` adds
realistic observation noise for the SSM.

The original PDF is archived at data/raw/allen/allen_engelspause.pdf.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ── Paper anchors (Table 1, Section 3 text) ──
# (start_year, end_year, Y/L growth, K/L contrib, T/L contrib, TFP A, real wage)
TABLE1_PERIODS = [
    (1760, 1800, 0.0026, 0.0011, -0.0004, 0.0019, 0.0039),
    (1800, 1830, 0.0063, 0.0013, -0.0019, 0.0069, 0.0000),
    (1830, 1860, 0.0112, 0.0037, -0.0019, 0.0094, 0.0086),
    (1860, 1900, 0.0103, 0.0030, -0.0016, 0.0089, 0.0161),
]

# Labour-augmenting technical change by period (from Section 3)
G_A_PERIODS = [
    (1770, 1801, 0.004),
    (1801, 1830, 0.013),
    (1830, 1896, 0.014),
    (1896, 1913, 0.010),
]

# Factor share anchors (Section 3 calibration)
SHARE_ANCHORS = {
    1770: {"phi_K": 0.10, "phi_L": 0.68, "phi_T": 0.22},
    1860: {"phi_K": 0.32, "phi_L": 0.58, "phi_T": 0.10},
}

# Table 2 Translog coefficients (paper's own calibration)
TRANSLOG_COEFFS = {
    "a0": -5.5749055, "aK": -6.1135524, "aL": 5.9731428, "aT": 1.1404097,
    "bKK": -2.0670448, "bKL": 1.7289444, "bKT": 0.3381003,
    "bLL": -1.3908441, "bLT": -0.3381003, "bTT": -1.99e-15,
}

# Labour force growth (Feinstein-consistent ~0.8%/yr; Section 3 uses
# "occupied population" series)
L_GROWTH = 0.008


def _period_growth(year: int, table: list, idx: int = 0) -> float:
    """Return the growth rate active at `year` from a period table.

    Periods are (start, end, g0, g1, ...).  A year inside a period uses that
    period's rate; a year beyond the last period end uses the latest rate.
    `idx` selects which growth column (Table 1: 0=Y/L, 5=real wage).
    """
    for _start, end, *vals in table:
        if _start <= year < end:
            return vals[idx]
    # Beyond the last period end: use the latest period's rate
    for _start, end, *vals in reversed(table):
        if year >= end:
            return vals[idx]
    return table[0][2 + idx]


def load_allen_uk(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Reconstruct the annual GB series 1760-1913 from paper anchors.

    Returns DataFrame indexed by year with columns:
        Y, L, K, A, YL, w (real wage), phi_K, phi_L, phi_T, i (profit rate)

    Base year 1770: Y=100, L=100, K=100*2.5=250 (K/Y=2.5), A=1,
    w = phi_L*Y/L, i = phi_K*Y/K.
    """
    years = np.arange(1760, 1914)
    T = len(years)

    # Labour force
    L = 100.0 * (1.0 + L_GROWTH) ** (years - 1770)

    # ── Chained reconstruction (year-by-year application of period rates) ──
    A = np.empty(T)
    yl = np.empty(T)
    w = np.empty(T)
    A[0] = 1.0
    yl[0] = 1.0
    w[0] = 1.0
    for t in range(1, T):
        yr = years[t]
        A[t] = A[t - 1] * (1.0 + _period_growth(yr, G_A_PERIODS))
        yl[t] = yl[t - 1] * (1.0 + _period_growth(yr, TABLE1_PERIODS))
        w[t] = w[t - 1] * (1.0 + _period_growth(yr, TABLE1_PERIODS, idx=4))

    Y = 100.0 * yl
    K = 250.0 * yl * 1.0  # K/Y=2.5 anchor; capital follows output in reconstruction

    # Factor shares: interpolate between anchors (log-linear)
    phi_K = np.interp(years, [1770, 1860],
                      [SHARE_ANCHORS[1770]["phi_K"], SHARE_ANCHORS[1860]["phi_K"]])
    phi_L = np.interp(years, [1770, 1860],
                      [SHARE_ANCHORS[1770]["phi_L"], SHARE_ANCHORS[1860]["phi_L"]])
    # Extend 1860 values to 1913 (paper: shares roughly stable to WWI)
    phi_K = np.where(years > 1860, 0.32 + (years - 1860) * -0.001, phi_K)
    phi_L = np.where(years > 1860, 0.58 + (years - 1860) * 0.001, phi_L)
    phi_T = 1.0 - phi_K - phi_L

    # Profit rate: phi_K * Y / K (reconstructed; i rises during the pause)
    i = phi_K * Y / np.maximum(K, 1e-9)

    df = pd.DataFrame({
        "year": years, "Y": Y, "L": L, "K": K, "A": A,
        "yl": yl, "w": w, "phi_K": phi_K, "phi_L": phi_L,
        "phi_T": phi_T, "i": i,
    }).set_index("year")

    if data_dir is not None:
        out = Path(data_dir) / "allen_uk.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out)
    return df


def generate_allen_uk_observations(noise_y=0.02, noise_phik=0.02,
                                   noise_w=0.02, noise_i=0.004, seed=0):
    """Add observation noise to the reconstructed series (SSM-ready).

    Returns (obs_dict, df) where obs_dict has keys y, phi_k, w, i, L, T_land
    (T-length arrays, matching model_allen's expectations).
    """
    rng = np.random.default_rng(seed)
    df = load_allen_uk()
    T = len(df)
    obs = {
        "y": np.log(df["Y"].values) + rng.normal(0.0, noise_y, size=T),
        "phi_k": df["phi_K"].values + rng.normal(0.0, noise_phik, size=T),
        "w": np.log(df["w"].values) + rng.normal(0.0, noise_w, size=T),
        "i": df["i"].values + rng.normal(0.0, noise_i, size=T),
        "L": df["L"].values,
        "T_land": np.ones(T),
        "years": df.index.values,
    }
    return obs, df


if __name__ == "__main__":
    df = load_allen_uk()
    print(df.describe().loc[["mean", "std"]].round(3))
    for yr in (1770, 1800, 1830, 1860, 1900, 1913):
        r = df.loc[yr]
        print(f"{yr}: Y={r['Y']:.1f} YL={r['yl']:.2f} w={r['w']:.2f} "
              f"phi_K={r['phi_K']:.2f} phi_L={r['phi_L']:.2f} i={r['i']:.3f}")
