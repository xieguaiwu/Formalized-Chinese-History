#!/usr/bin/env python3
"""
ralph1_experiments.py — FCH Experiment Suite E1–E6
====================================================
Self-contained script that runs the formalized Chinese history experiment
suite with CORRECTED repair schedules (fixing the legacy T/2 hardcoding).

Experiments:
  E1 – Fisher Information Matrix analysis (K=1,2,3; T=30,100,200,500)
  E2 – K=2 theory bakeoff (6 theories, 20 seeds)
  E3 – T extension experiment (K=1,3; T=80,200,500; 10 seeds)
  E4 – Noise robustness scan (σ=0.01..0.40; K=1,3; 10 seeds)
  E5 – 6×6 theory pair distinguishability matrix (K=3, T=80, 20 seeds)
  E6 – Cross-civilization SSM with REAL repair schedules (7 civilizations,
        T/2 vs real repair comparison)

Output: results/ralph1_experiments.json + stdout summary.

Usage:
    python3 scripts/ralph1_experiments.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── Ensure the package root is on sys.path ──────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fch.model.dynamics import sim_jin, compute_brittleness
from fch.model.repair_schedules import get_repair_schedule

# ══════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════

CIVS: Dict[str, Dict[str, Any]] = {
    "Rome":              {"ngas": ["Latium"],                          "start": -753, "end": 1453},
    "China_YellowRiver": {"ngas": ["Middle Yellow River Valley"],       "start": -2000,"end": 1911},
    "Mesopotamia":       {"ngas": ["Southern Mesopotamia"],            "start": -3000,"end": 1900},
    "India_Deccan":      {"ngas": ["Deccan"],                          "start": -500, "end": 1800},
    "CentralAsia":       {"ngas": ["Orkhon Valley", "Sogdiana"],       "start": -500, "end": 1500},
    "Japan":             {"ngas": ["Kansai"],                          "start": -500, "end": 1868},
    "Mesoamerica":       {"ngas": ["Basin of Mexico", "Valley of Oaxaca"], "start": -2000,"end": 1521},
}

THEORY_NAMES = ["jin", "acemoglu", "khaldun", "turchin", "beer", "olson"]

# True parameters (gamma, rho) for each theory — all use the Jin dynamics form
TRUE_PARAMS: Dict[str, Tuple[float, float]] = {
    "jin":      (0.003, 0.70),
    "acemoglu": (0.004, 0.60),
    "khaldun":  (0.005, 0.65),
    "turchin":  (0.0035, 0.75),
    "beer":     (0.006, 0.55),
    "olson":    (0.004, 0.50),
}

# Observation matrices for each theory at K=1, K=2, K=3 channels.
# Access via get_W(theory_name, K).
W1: Dict[str, np.ndarray] = {
    n: np.array([v[0]], dtype=np.float64)
    for n, v in {
        "jin":      [[0.8, 0.2]],
        "acemoglu": [[0.9, 0.1]],
        "khaldun":  [[0.7, 0.3]],
        "turchin":  [[0.6, 0.4]],
        "beer":     [[0.5, 0.5]],
        "olson":    [[0.3, 0.7]],
    }.items()
}

W2: Dict[str, np.ndarray] = {
    n: np.array(v, dtype=np.float64)
    for n, v in {
        "jin":      [[0.8, 0.2], [0.6, 0.4]],
        "acemoglu": [[0.9, 0.1], [0.5, 0.5]],
        "khaldun":  [[0.7, 0.3], [0.85, 0.15]],
        "turchin":  [[0.6, 0.4], [0.7, 0.3]],
        "beer":     [[0.5, 0.5], [0.65, 0.35]],
        "olson":    [[0.3, 0.7], [0.45, 0.55]],
    }.items()
}

W3: Dict[str, np.ndarray] = {
    n: np.array(v, dtype=np.float64)
    for n, v in {
        "jin":      [[0.8, 0.2], [0.6, 0.4], [0.4, 0.6]],
        "acemoglu": [[0.9, 0.1], [0.5, 0.5], [0.3, 0.7]],
        "khaldun":  [[0.7, 0.3], [0.85, 0.15], [0.55, 0.45]],
        "turchin":  [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]],
        "beer":     [[0.5, 0.5], [0.65, 0.35], [0.75, 0.25]],
        "olson":    [[0.3, 0.7], [0.45, 0.55], [0.55, 0.45]],
    }.items()
}

W_CACHE = {1: W1, 2: W2, 3: W3}


def get_W(theory: str, K: int) -> np.ndarray:
    """Return the observation matrix for a theory at K channels."""
    return W_CACHE[K][theory]


# ══════════════════════════════════════════════════════════════════════
# Helper functions
# ══════════════════════════════════════════════════════════════════════

SEP = "=" * 70


def fit_candidate_ols(
    Y: np.ndarray,
    theory: str,
    T: int,
    repair_schedule: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Fit observation matrix W via OLS for a candidate theory.

    Args:
        Y: Observations, shape (K, T).
        theory: Theory name key in TRUE_PARAMS.
        T: Number of time steps.
        repair_schedule: Optional repair schedule array for sim_jin.

    Returns:
        (mse, W_hat) — MSE of the fit and estimated W matrix.
    """
    g, r = TRUE_PARAMS[theory]
    Z = sim_jin(g, r, T, repair_schedule=repair_schedule)  # (2, T)

    # OLS: W_hat = Y @ Z^T @ (Z @ Z^T + λI)^{-1}
    ZZT = Z @ Z.T
    reg = np.eye(2, dtype=np.float64) * 1e-8
    W_hat = Y @ Z.T @ np.linalg.inv(ZZT + reg)

    residuals = Y - W_hat @ Z
    mse = float(np.mean(residuals ** 2))
    return mse, W_hat


def identify_theory(
    Y: np.ndarray,
    T: int,
    repair_schedule: Optional[np.ndarray] = None,
) -> Tuple[str, float, Dict[str, float]]:
    """Fit all 6 theories to Y; return the best-fitting theory name, its MSE,
    and the full MSE dictionary.
    """
    best_theory = ""
    best_mse = float("inf")
    all_mses: Dict[str, float] = {}

    for tname in THEORY_NAMES:
        mse, _ = fit_candidate_ols(Y, tname, T, repair_schedule=repair_schedule)
        all_mses[tname] = float(mse)
        if mse < best_mse:
            best_mse = float(mse)
            best_theory = tname

    return best_theory, best_mse, all_mses


def generate_dataset(
    true_theory: str,
    T: int,
    K: int,
    noise: float = 0.02,
    repair_schedule: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic observations from a ground-truth theory.

    Returns:
        (Y, Z_true, W_true) — observations, latent trajectory, true W.
    """
    if seed is not None:
        np.random.seed(seed)

    g, r = TRUE_PARAMS[true_theory]
    Z = sim_jin(g, r, T, repair_schedule=repair_schedule)
    Wt = get_W(true_theory, K)
    Y = Wt @ Z + np.random.normal(0.0, noise, (K, T))
    return Y, Z, Wt


# ══════════════════════════════════════════════════════════════════════
# E1: Fisher Information Matrix Analysis
# ══════════════════════════════════════════════════════════════════════


def compute_fim_for_config(
    gamma: float,
    rho: float,
    T: int,
    K: int,
    noise: float = 1.0,
    repair_schedule: Optional[np.ndarray] = None,
    eps: float = 1e-4,
) -> Dict[str, Any]:
    """Compute Fisher Information Matrix for a specific (K, T) configuration.

    FIM = (1/σ²) Σ_t J_t^T W^T W J_t

    where J_t = ∂z_t/∂θ is the 2×2 Jacobian of the latent state at time t
    with respect to θ = (gamma, rho), computed via central finite differences.
    """
    # Use a unit-magnitude W to isolate the structural properties
    # (the condition number is invariant to isotropic scaling).
    # We construct a generic W for the given K:
    # K=1: [0.8, 0.2]; K=2: [[0.8,0.2],[0.6,0.4]];
    # K=3: [[0.8,0.2],[0.6,0.4],[0.4,0.6]]
    w_rows = []
    for i in range(K):
        alpha = 0.8 - 0.2 * i
        beta = 0.2 + 0.2 * i
        w_rows.append([max(0.1, alpha), min(0.9, beta)])
    W = np.array(w_rows, dtype=np.float64)

    # Base trajectory
    Z0 = sim_jin(gamma, rho, T, repair_schedule=repair_schedule)

    # Central differences for ∂Z/∂gamma
    Z_gp = sim_jin(gamma + eps, rho, T, repair_schedule=repair_schedule)
    Z_gm = sim_jin(gamma - eps, rho, T, repair_schedule=repair_schedule)
    dZ_dg = (Z_gp - Z_gm) / (2.0 * eps)  # (2, T)

    # Central differences for ∂Z/∂rho
    Z_rp = sim_jin(gamma, rho + eps, T, repair_schedule=repair_schedule)
    Z_rm = sim_jin(gamma, rho - eps, T, repair_schedule=repair_schedule)
    dZ_dr = (Z_rp - Z_rm) / (2.0 * eps)  # (2, T)

    # W^T W — the observation projection
    WTW = W.T @ W  # (2, 2)

    # Assemble FIM
    FIM = np.zeros((2, 2), dtype=np.float64)
    for t in range(T):
        J_t = np.column_stack([dZ_dg[:, t], dZ_dr[:, t]])  # (2, 2)
        FIM += J_t.T @ WTW @ J_t

    FIM /= noise ** 2

    # Spectral analysis
    svals = np.linalg.svd(FIM, compute_uv=False)
    cond = svals[0] / (svals[-1] + 1e-16) if svals[-1] > 1e-16 else float("inf")
    rank = int(np.sum(svals > 1e-10))

    return {
        "cond": float(cond),
        "rank": rank,
        "identifiable": rank >= 2,
        "singular_values": [float(v) for v in svals],
    }


def run_e1_fim() -> Dict[str, Any]:
    """E1: FIM analysis for K=1,2,3 across T=30,100,200,500."""
    print(f"\n{SEP}\nE1: Fisher Information Matrix Analysis\n{SEP}")

    T_vals = [30, 100, 200, 500]
    K_vals = [1, 2, 3]
    results: Dict[str, Dict[int, Dict[str, Any]]] = {}

    for K in K_vals:
        label = f"K{K}"
        results[label] = {}
        for T in T_vals:
            r = compute_fim_for_config(
                gamma=0.003, rho=0.70, T=T, K=K, noise=1.0
            )
            results[label][T] = r
            ident = "✓" if r["identifiable"] else "✗"
            cond_str = f"{r['cond']:.1f}" if r["cond"] != float("inf") else "∞"
            print(
                f"  K={K} T={T:>3d}: cond={cond_str:>8s}  "
                f"rank={r['rank']}  identifiable={ident}"
            )

    # Summary metrics
    for K in K_vals:
        label = f"K{K}"
        conds = [results[label][t]["cond"] for t in T_vals if results[label][t]["cond"] != float("inf")]
        results[f"summary_K{K}"] = {
            "mean_cond": float(np.mean(conds)) if conds else float("inf"),
            "all_identifiable": all(results[label][t]["identifiable"] for t in T_vals),
        }

    return results


# ══════════════════════════════════════════════════════════════════════
# E2: K=2 Theory Bakeoff
# ══════════════════════════════════════════════════════════════════════


def run_e2_k2_bakeoff(
    T: int = 80,
    noise: float = 0.02,
    seeds: int = 20,
) -> Dict[str, Any]:
    """E2: K=2 theory bakeoff — which theory best explains the data?

    For each theory as ground truth, generate data and fit all 6 theories.
    Correct identification means the true theory has lowest MSE.
    """
    print(f"\n{SEP}\nE2: K=2 Theory Bakeoff (T={T}, σ={noise}, {seeds} seeds)\n{SEP}")

    K = 2
    confusion: Dict[str, Dict[str, int]] = {
        tn: {cn: 0 for cn in THEORY_NAMES} for tn in THEORY_NAMES
    }
    total_trials = seeds * len(THEORY_NAMES)

    # Per-theory correct counts for tracking
    correct_by_theory: Dict[str, int] = {tn: 0 for tn in THEORY_NAMES}

    for tn_true in THEORY_NAMES:
        for seed in range(seeds):
            # Generate data from true theory
            rng_seed = seed * 1000 + hash(tn_true) % 10000
            Y, _, _ = generate_dataset(
                tn_true, T, K, noise=noise, seed=rng_seed
            )

            # Fit all 6 candidate theories
            found, best_mse, all_mses = identify_theory(Y, T)

            confusion[tn_true][found] += 1
            if found == tn_true:
                correct_by_theory[tn_true] += 1

    # Compute win rate
    total_correct = sum(correct_by_theory.values())
    win_rate = total_correct / total_trials

    print(f"  Overall win rate: {total_correct}/{total_trials} = {win_rate:.1%}")
    print(f"  Per-theory accuracy:")
    for tn in THEORY_NAMES:
        c = correct_by_theory[tn]
        print(f"    {tn:>10s}: {c}/{seeds} = {c/seeds:.0%}")

    print(f"  Confusion matrix (rows=true, cols=predicted):")
    header = "           " + " ".join(f"{n:>10s}" for n in THEORY_NAMES)
    print(f"  {header}")
    for tn in THEORY_NAMES:
        row = " ".join(f"{confusion[tn][cn]:10d}" for cn in THEORY_NAMES)
        print(f"    {tn:>10s}: {row}")

    return {
        "config": {"T": T, "K": K, "noise": noise, "seeds": seeds},
        "win_rate": round(win_rate, 4),
        "total_correct": total_correct,
        "total_trials": total_trials,
        "correct_by_theory": correct_by_theory,
        "confusion": confusion,
    }


# ══════════════════════════════════════════════════════════════════════
# E3: T Extension Experiment
# ══════════════════════════════════════════════════════════════════════


def run_e3_t_extension(
    T_vals: List[int] = None,
    seeds: int = 10,
) -> Dict[str, Any]:
    """E3: T extension — identification rate and separability vs T.

    For K=1 and K=3, generate Jin data at T=80,200,500.
    For each condition, fit all 6 theories; report:
      - identification_rate: fraction of seeds where Jin is correctly identified
      - mean_separation: average relative MSE degradation for wrong theories
        separation = mean over wrong theories of (MSE_wrong - MSE_jin) / MSE_jin
    """
    if T_vals is None:
        T_vals = [80, 200, 500]

    print(f"\n{SEP}\nE3: T Extension (K=1,3; T={T_vals}; {seeds} seeds)\n{SEP}")

    K_vals = [1, 3]
    noise = 0.02
    results: Dict[str, Dict[int, Any]] = {}

    for K in K_vals:
        label = f"K{K}"
        results[label] = {}
        for T in T_vals:
            correct = 0
            separations: List[float] = []

            for seed in range(seeds):
                rng_seed = seed * 2000 + T
                Y, _, _ = generate_dataset(
                    "jin", T, K, noise=noise, seed=rng_seed
                )
                best, best_mse, all_mses = identify_theory(Y, T)

                if best == "jin":
                    correct += 1

                # Compute separation: relative degradation of wrong theories
                jin_mse = all_mses["jin"]
                if jin_mse > 1e-12:
                    wrong_mses = [all_mses[tn] for tn in THEORY_NAMES if tn != "jin"]
                    sep_i = np.mean([(m - jin_mse) / jin_mse for m in wrong_mses])
                    separations.append(float(sep_i))

            id_rate = correct / seeds
            mean_sep = float(np.mean(separations)) if separations else 0.0
            results[label][T] = {
                "identification_rate": round(id_rate, 4),
                "correct": correct,
                "seeds": seeds,
                "mean_separation": round(mean_sep, 4),
                "n_valid_separations": len(separations),
            }
            print(
                f"  K={K} T={T:>3d}: id_rate={id_rate:.1%}  "
                f"mean_sep={mean_sep:.4f}"
            )

    return results


# ══════════════════════════════════════════════════════════════════════
# E4: Noise Robustness Scan
# ══════════════════════════════════════════════════════════════════════


def run_e4_noise_robustness(
    T: int = 80,
    seeds: int = 10,
) -> Dict[str, Any]:
    """E4: Noise robustness — identification rate vs σ.

    Scan σ = 0.01, 0.05, 0.10, 0.20, 0.40 for K=1 and K=3.
    """
    sigmas = [0.01, 0.05, 0.10, 0.20, 0.40]
    K_vals = [1, 3]

    print(f"\n{SEP}\nE4: Noise Robustness (K=1,3; T={T}; {seeds} seeds)\n{SEP}")

    results: Dict[str, Dict[float, Any]] = {}

    for K in K_vals:
        label = f"K{K}"
        results[label] = {}
        for sigma in sigmas:
            correct = 0
            separations: List[float] = []

            for seed in range(seeds):
                rng_seed = seed * 3000 + int(sigma * 1000)
                Y, _, _ = generate_dataset(
                    "jin", T, K, noise=sigma, seed=rng_seed
                )
                best, best_mse, all_mses = identify_theory(Y, T)

                if best == "jin":
                    correct += 1

                jin_mse = all_mses["jin"]
                if jin_mse > 1e-12:
                    wrong_mses = [
                        all_mses[tn] for tn in THEORY_NAMES if tn != "jin"
                    ]
                    sep_i = np.mean(
                        [(m - jin_mse) / jin_mse for m in wrong_mses]
                    )
                    separations.append(float(sep_i))

            id_rate = correct / seeds
            mean_sep = float(np.mean(separations)) if separations else 0.0
            results[label][sigma] = {
                "identification_rate": round(id_rate, 4),
                "correct": correct,
                "seeds": seeds,
                "mean_separation": round(mean_sep, 4),
            }
            print(
                f"  K={K} σ={sigma:.2f}: id_rate={id_rate:.1%}  "
                f"mean_sep={mean_sep:.4f}"
            )

    return results


# ══════════════════════════════════════════════════════════════════════
# E5: 6×6 Theory Pair Distinguishability Matrix
# ══════════════════════════════════════════════════════════════════════


def run_e5_pair_matrix(
    K: int = 3,
    T: int = 80,
    noise: float = 0.02,
    seeds: int = 20,
) -> Dict[str, Any]:
    """E5: 6×6 pair distinguishability matrix.

    For each ordered pair (Ti, Tj) where i != j:
      - Generate data from Ti (true theory)
      - Compute MSE for fitting Ti vs Tj
      - separability(Ti, Tj) = (MSE(Tj) - MSE(Ti)) / MSE(Ti)

    Diagonal entries = 0 (self-fitting, no degradation).
    """
    print(f"\n{SEP}\nE5: 6×6 Pairwise Distinguishability (K={K}, T={T}, {seeds} seeds)\n{SEP}")

    # Accumulators: separability[Ti][Tj] list of values
    accum: Dict[str, Dict[str, List[float]]] = {
        tn: {cn: [] for cn in THEORY_NAMES} for tn in THEORY_NAMES
    }

    for tn_true in THEORY_NAMES:
        for seed in range(seeds):
            rng_seed = seed * 4000 + hash(tn_true) % 10000
            Y, _, _ = generate_dataset(
                tn_true, T, K, noise=noise, seed=rng_seed
            )

            # Fit true theory
            mse_true, _ = fit_candidate_ols(Y, tn_true, T)

            # Fit all other theories
            for tn_cand in THEORY_NAMES:
                if tn_cand == tn_true:
                    continue
                mse_cand, _ = fit_candidate_ols(Y, tn_cand, T)
                if mse_true > 1e-12:
                    sep = (mse_cand - mse_true) / mse_true
                    accum[tn_true][tn_cand].append(float(sep))

    # Build matrix
    sep_matrix: Dict[str, Dict[str, float]] = {
        tn: {} for tn in THEORY_NAMES
    }
    for tn in THEORY_NAMES:
        sep_matrix[tn][tn] = 0.0  # diagonal
        for cn in THEORY_NAMES:
            if cn == tn:
                continue
            vals = accum[tn][cn]
            sep_matrix[tn][cn] = round(float(np.mean(vals)), 4) if vals else 0.0

    # Print matrix
    print(f"  Separability matrix (rows=true, cols=fitted):")
    header = "           " + " ".join(f"{n:>10s}" for n in THEORY_NAMES)
    print(f"  {header}")
    for tn in THEORY_NAMES:
        row = " ".join(f"{sep_matrix[tn][cn]:10.4f}" for cn in THEORY_NAMES)
        print(f"    {tn:>10s}: {row}")

    # Summary: average off-diagonal (how distinguishable on average)
    off_diag = []
    for tn in THEORY_NAMES:
        for cn in THEORY_NAMES:
            if tn != cn:
                off_diag.append(sep_matrix[tn][cn])
    mean_sep = float(np.mean(off_diag))

    return {
        "config": {"K": K, "T": T, "noise": noise, "seeds": seeds},
        "separability_matrix": sep_matrix,
        "mean_off_diagonal_separability": round(mean_sep, 4),
    }


# ══════════════════════════════════════════════════════════════════════
# E6: Cross-Civilization SSM with REAL Repair Schedules
# ══════════════════════════════════════════════════════════════════════


def run_e6_cross_civ_corrected(
    K: int = 3,
    noise: float = 0.02,
    time_step: int = 25,
) -> Dict[str, Any]:
    """E6: Cross-civilization SSM using REAL historical repair schedules.

    For each of the 7 civilizations:
      1. Build time_grid = range(start, end+1, step).
      2. Get repair_schedule via get_repair_schedule(civ_name, T, time_grid).
      3. Generate synthetic Jin observations with REAL repair schedule.
      4. Fit all 6 theories (each using the SAME real repair schedule
         for fairness) → determine winning theory.
      5. Compare: fit Jin with T/2 repair vs. real repair schedule —
         the ΔMSE measures the impact of the bug fix.

    Civilizations without recorded repair events (India_Deccan, CentralAsia)
    naturally fall back to T/2, producing ΔMSE ≈ 0.
    """
    print(f"\n{SEP}\nE6: Cross-Civilization SSM with REAL Repair Schedules\n{SEP}")

    results: Dict[str, Dict[str, Any]] = {}

    for civ_name, cfg in CIVS.items():
        start, end = cfg["start"], cfg["end"]
        time_grid = list(range(start, end + 1, time_step))
        T = len(time_grid)

        # Get REAL repair schedule
        real_schedule = get_repair_schedule(civ_name, T, time_grid)
        n_events = int(real_schedule.sum())

        # Generate data with REAL repair schedule
        g_jin, r_jin = TRUE_PARAMS["jin"]
        Z_real = sim_jin(g_jin, r_jin, T, repair_schedule=real_schedule)
        W_jin = get_W("jin", K)
        np.random.seed(hash(civ_name) % 2**31)
        Y = W_jin @ Z_real + np.random.normal(0.0, noise, (K, T))

        # Fit all 6 theories with REAL repair schedule
        best_theory, best_mse, all_mses = identify_theory(
            Y, T, repair_schedule=real_schedule
        )

        # Fit Jin with T/2 repair (the legacy bug)
        mse_t2, _ = fit_candidate_ols(
            Y, "jin", T, repair_schedule=None  # falls back to T//2
        )
        mse_real = all_mses["jin"]
        delta_mse = mse_t2 - mse_real

        has_real_events = (n_events > 1) or (
            n_events == 1 and real_schedule[T // 2] == 0.0
        )

        results[civ_name] = {
            "T": T,
            "time_span": f"{start}–{end}",
            "n_real_repair_events": n_events,
            "has_real_events": has_real_events,
            "winning_theory": best_theory,
            "all_mses_real_repair": {tn: round(v, 6) for tn, v in all_mses.items()},
            "jin_mse_t2": round(mse_t2, 6),
            "jin_mse_real": round(mse_real, 6),
            "delta_mse_t2_vs_real": round(delta_mse, 6),
            "repair_impact_percent": round(
                (delta_mse / (mse_real + 1e-12)) * 100, 2
            ),
        }

        # Print summary
        winner_marker = "←" if best_theory == "jin" else "  "
        real_marker = "real repair" if has_real_events else "T/2 fallback (no events)"
        delta_sign = "+" if delta_mse >= 0 else ""
        print(
            f"  {civ_name:<20s} T={T:>3d}  events={n_events:>2d}  "
            f"winner={best_theory:>10s}  MSE_jin={mse_real:.6f}  "
            f"ΔT2={delta_sign}{delta_mse:.6f}  [{real_marker}]"
        )

    # Summary of winners
    jin_wins = sum(1 for v in results.values() if v["winning_theory"] == "jin")
    print(f"\n  Jin wins in {jin_wins}/{len(results)} civilizations")
    print(f"  Mean ΔMSE (T/2 vs real): "
          f"{np.mean([v['delta_mse_t2_vs_real'] for v in results.values()]):.6f}")

    return results


# ══════════════════════════════════════════════════════════════════════
# Main runner
# ══════════════════════════════════════════════════════════════════════


def main() -> None:
    t_start = time.monotonic()
    timestamp = datetime.now(timezone.utc).isoformat()

    print(f"{SEP}")
    print(f"  Ralph1 Experiment Suite — E1 through E6")
    print(f"  Timestamp: {timestamp}")
    print(f"{SEP}")

    all_results: Dict[str, Any] = {
        "experiment": "ralph1_experiments",
        "timestamp": timestamp,
    }

    # ── E1 ──
    t1 = time.monotonic()
    all_results["E1_fim"] = run_e1_fim()
    print(f"  [E1 done in {time.monotonic() - t1:.1f}s]")

    # ── E2 ──
    t2 = time.monotonic()
    all_results["E2_k2_bakeoff"] = run_e2_k2_bakeoff(T=80, noise=0.02, seeds=20)
    print(f"  [E2 done in {time.monotonic() - t2:.1f}s]")

    # ── E3 ──
    t3 = time.monotonic()
    all_results["E3_t_extension"] = run_e3_t_extension(
        T_vals=[80, 200, 500], seeds=10
    )
    print(f"  [E3 done in {time.monotonic() - t3:.1f}s]")

    # ── E4 ──
    t4 = time.monotonic()
    all_results["E4_noise_robustness"] = run_e4_noise_robustness(T=80, seeds=10)
    print(f"  [E4 done in {time.monotonic() - t4:.1f}s]")

    # ── E5 ──
    t5 = time.monotonic()
    all_results["E5_pair_matrix"] = run_e5_pair_matrix(K=3, T=80, noise=0.02, seeds=20)
    print(f"  [E5 done in {time.monotonic() - t5:.1f}s]")

    # ── E6 ──
    t6 = time.monotonic()
    all_results["E6_cross_civ_corrected"] = run_e6_cross_civ_corrected(
        K=3, noise=0.02, time_step=25
    )
    print(f"  [E6 done in {time.monotonic() - t6:.1f}s]")

    # ── Aggregate and save ──
    total_time = time.monotonic() - t_start
    all_results["total_time_s"] = round(total_time, 1)

    # Save to results/
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ralph1_experiments.json"

    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{SEP}")
    print(f"  ALL EXPERIMENTS COMPLETE — {total_time:.0f}s")
    print(f"  Results saved to: {out_path}")
    print(f"{SEP}")

    # Print a compact summary to stdout
    print("\n" + "=" * 70)
    print("  COMPACT SUMMARY")
    print("=" * 70)

    # E1 summary
    e1 = all_results["E1_fim"]
    print(f"\n  E1 — FIM Analysis:")
    for K in [1, 2, 3]:
        summary = e1.get(f"summary_K{K}", {})
        if summary:
            iden = "ALL identifiable" if summary.get("all_identifiable") else "NOT all identifiable"
            print(f"    K={K}: mean_cond={summary.get('mean_cond', 999):.1f}, {iden}")

    # E2 summary
    e2 = all_results["E2_k2_bakeoff"]
    print(f"\n  E2 — K=2 Bakeoff: win_rate={e2['win_rate']:.1%} "
          f"({e2['total_correct']}/{e2['total_trials']})")

    # E3 summary
    e3 = all_results["E3_t_extension"]
    print(f"\n  E3 — T Extension:")
    for K in ["K1", "K3"]:
        if K in e3:
            for T, v in e3[K].items():
                print(f"    {K} T={T:>3d}: id_rate={v['identification_rate']:.1%}  "
                      f"sep={v['mean_separation']:.4f}")

    # E4 summary
    e4 = all_results["E4_noise_robustness"]
    print(f"\n  E4 — Noise Robustness:")
    for K in ["K1", "K3"]:
        if K in e4:
            for sig, v in e4[K].items():
                print(f"    {K} σ={sig:.2f}: id_rate={v['identification_rate']:.1%}  "
                      f"sep={v['mean_separation']:.4f}")

    # E5 summary
    e5 = all_results["E5_pair_matrix"]
    print(f"\n  E5 — Pairwise: mean_off_diagonal_sep={e5['mean_off_diagonal_separability']:.4f}")

    # E6 summary
    e6 = all_results["E6_cross_civ_corrected"]
    print(f"\n  E6 — Cross-Civilization (corrected):")
    for civ, v in e6.items():
        events_note = f"({v['n_real_repair_events']} real events)" if v['has_real_events'] else "(T/2 fallback)"
        print(f"    {civ:<20s} winner={v['winning_theory']:>10s}  "
              f"ΔMSE_T2={v['delta_mse_t2_vs_real']:+.6f}  {events_note}")

    print(f"\n  Total time: {total_time:.0f}s")
    print(f"  Output: {out_path}")


if __name__ == "__main__":
    main()
