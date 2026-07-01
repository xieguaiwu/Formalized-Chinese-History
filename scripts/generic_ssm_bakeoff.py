"""
Generic SSM Bake-Off (Task 1b — More Realistic)
==================================================
Tests whether multi-channel observations help when the fitting model
does NOT know the theory's dynamics form.

Design (matches original server experiment's finding of 20% at K=1):
  - 6 theories generate data from their OWN dynamics + OWN W matrix
  - Fitting uses a GENERIC Jin-equivalent SSM that LEARNS W via OLS
  - This removes the "known exact dynamics" advantage
  - Question: does K≥3 help the generic model distinguish theories?

Key metric: MSE of fitted model. If all theories produce similar MSE
with generic model at K=1, but diverge at K≥3, hypothesis is confirmed.

Usage:
  python scripts/generic_ssm_bakeoff.py
  python scripts/generic_ssm_bakeoff.py --quick
"""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness

# ──────────────────────────────────────────────
# 1. Theory Dynamics (same as multi_channel_bakeoff.py)
# ──────────────────────────────────────────────

def run_dynamics(sim_fn, γ, ρ, T):
    z1, z2 = sim_fn(γ, ρ, T)
    return np.stack([np.array(z1), np.array(z2)])

def jin(γ, ρ, T):
    I, D = [0.9], [0.1]
    for t in range(1, T):
        r = 1.0 if t == T//2 else 0.0
        I.append(I[-1] * (1.0 - γ * D[-1]))
        D.append(D[-1] + 0.01*(1.0 - I[-2]) - ρ * r * D[-1])
    return I, D

def acemoglu(γ, ρ, T):
    Q, E = [0.9], [0.1]
    for t in range(1, T):
        r = 1.0 if t == T//2 else 0.0
        Q.append(Q[-1] * (1.0 - γ * E[-1]))
        E.append(E[-1] + 0.01*(1.0 - Q[-2]) - ρ * r * E[-1])
    return Q, E

def khaldun(γ, ρ, T):
    A, L = [0.9], [0.1]
    for t in range(1, T):
        r = 1.0 if t == T//2 else 0.0
        g = 1.0 if t >= T//3 else 0.0
        A.append(A[-1] * (1.0 - γ * L[-1] * g))
        L.append(L[-1] + 0.01*(1.0 - A[-2]) - ρ * r * L[-1])
    return A, L

def turchin(γ, ρ, T):
    F, P = [0.9], [0.1]
    for t in range(1, T):
        r = 1.0 if t == T//2 else 0.0
        F.append(F[-1] * (1.0 - γ * P[-1]))
        P.append(P[-1] + 0.01*(1.0 - F[-2]) - ρ * r * P[-1])
    return F, P

def beer(γ, ρ, T):
    S, N = [0.9], [0.1]
    for t in range(1, T):
        r = 1.0 if t == T//2 else 0.0
        S.append(S[-1] * (1.0 + γ * (1.0 - N[-1])))
        N.append(N[-1] + 0.01*(1.0 - abs(S[-2])) - ρ * r * N[-1])
    return S, N

def olson(γ, ρ, T):
    G, C = [0.1], [0.9]
    for t in range(1, T):
        r = 1.0 if t == T//2 else 0.0
        G.append(G[-1] + γ * (1.0 - G[-1]))
        C.append(C[-1] * (1.0 - 0.5*γ*G[-2]) + ρ * r * (1.0 - C[-1]))
    return G, C

# ──────────────────────────────────────────────
# 2. Registry
# ──────────────────────────────────────────────

W_ALL = {
    "jin":      [[0.80,0.20],[0.60,0.40],[0.40,0.60],[0.20,0.80],
                 [0.70,0.30],[0.50,0.50],[0.30,0.70],[0.10,0.90]],
    "acemoglu": [[0.90,0.10],[0.50,0.50],[0.30,0.70],[0.70,0.30],
                 [0.80,0.20],[0.40,0.60],[0.20,0.80],[0.60,0.40]],
    "khaldun":  [[0.70,0.30],[0.85,0.15],[0.55,0.45],[0.95,0.05],
                 [0.45,0.55],[0.35,0.65],[0.25,0.75],[0.15,0.85]],
    "turchin":  [[0.60,0.40],[0.70,0.30],[0.50,0.50],[0.80,0.20],
                 [0.40,0.60],[0.90,0.10],[0.30,0.70],[0.20,0.80]],
    "beer":     [[0.50,0.50],[0.65,0.35],[0.75,0.25],[0.85,0.15],
                 [0.35,0.65],[0.25,0.75],[0.15,0.85],[0.95,0.05]],
    "olson":    [[0.30,0.70],[0.45,0.55],[0.55,0.45],[0.65,0.35],
                 [0.75,0.25],[0.85,0.15],[0.95,0.05],[0.20,0.80]],
}
W_MAT = {k: np.array(v) for k, v in W_ALL.items()}

FNS = {
    "jin": jin, "acemoglu": acemoglu, "khaldun": khaldun,
    "turchin": turchin, "beer": beer, "olson": olson,
}

TRUE_P = {
    "jin": (0.003, 0.70), "acemoglu": (0.004, 0.60),
    "khaldun": (0.005, 0.65), "turchin": (0.0035, 0.75),
    "beer": (0.006, 0.55), "olson": (0.004, 0.50),
}

NAMES = list(FNS.keys())
N_T = len(NAMES)


# ──────────────────────────────────────────────
# 3. Data Generation
# ──────────────────────────────────────────────

def generate(theory, K, T, noise=0.02, seed=42):
    γ, ρ = TRUE_P[theory]
    Z = run_dynamics(FNS[theory], γ, ρ, T)
    W = W_MAT[theory][:K]
    return W @ Z + np.random.default_rng(seed).normal(0, noise, (K, T))


# ──────────────────────────────────────────────
# 4. Generic Fitting (Jin dynamics + learned W)
# ──────────────────────────────────────────────

def fit_generic(Y: np.ndarray, T: int, n_γ: int, n_ρ: int) -> dict:
    """Fit with generic Jin dynamics + OLS-learned W.
    
    For each (γ, ρ) in grid:
      1. Simulate Jin latents Z = (2, T)
      2. Estimate W_hat via OLS: W = Y Z^T (Z Z^T)^-1
      3. Return best MSE and learned W_hat
    
    This tests: does the data FROM ANY theory fit well with generic Jin
    dynamics, given enough channels to learn W?
    """
    K = Y.shape[0]
    best_mse = float('inf')
    best_γ, best_ρ = None, None
    
    γ_coarse = np.linspace(0.0002, 0.012, n_γ)
    ρ_coarse = np.linspace(0.05, 0.95, n_ρ)
    
    for γ in γ_coarse:
        for ρ in ρ_coarse:
            Z = jin(γ, ρ, T)
            Z = np.stack([np.array(Z[0]), np.array(Z[1])])  # (2, T)
            ZZT = Z @ Z.T
            if np.linalg.cond(ZZT) > 1e8:
                continue
            W_hat = Y @ Z.T @ np.linalg.inv(ZZT)
            mse = np.mean((Y - W_hat @ Z) ** 2)
            if mse < best_mse:
                best_mse, best_γ, best_ρ = mse, γ, ρ
    
    # Fine grid
    if best_γ is not None:
        γ_fine = np.linspace(max(0.0001, best_γ-0.002),
                             min(0.015, best_γ+0.002), n_γ//2)
        ρ_fine = np.linspace(max(0.01, best_ρ-0.1),
                             min(0.99, best_ρ+0.1), n_ρ//2)
        for γ in γ_fine:
            for ρ in ρ_fine:
                Z = jin(γ, ρ, T)
                Z = np.stack([np.array(Z[0]), np.array(Z[1])])
                ZZT = Z @ Z.T
                if np.linalg.cond(ZZT) > 1e8:
                    continue
                W_hat = Y @ Z.T @ np.linalg.inv(ZZT)
                mse = np.mean((Y - W_hat @ Z) ** 2)
                if mse < best_mse:
                    best_mse = mse
    
    return {"mse": best_mse, "γ_hat": best_γ, "ρ_hat": best_ρ}


# ──────────────────────────────────────────────
# 5. Cross-Distance Matrix Analysis
# ──────────────────────────────────────────────

def compute_mse_matrix(K: int, T: int, noise: float, seeds: int,
                       n_γ: int, n_ρ: int) -> dict:
    """Compute MSE matrix of (generator × generic_fit).
    
    If K=1 produces similar MSE for all generators (all fit equally well
    with generic Jin model), and K≥3 produces DIVERGENT MSE (some fit better),
    then multi-channel helps distinguish theories.
    """
    mse_matrix = np.zeros((N_T, seeds))
    
    for i, true_n in enumerate(NAMES):
        for s in range(seeds):
            Y = generate(true_n, K, T, noise, s + hash(true_n) % 100000)
            result = fit_generic(Y, T, n_γ, n_ρ)
            mse_matrix[i, s] = result["mse"]
    
    # Statistics
    means = mse_matrix.mean(axis=1)
    stds = mse_matrix.std(axis=1)
    # Coefficient of variation across theories (higher = more distinguishable)
    cv_across = means.std() / (means.mean() + 1e-10)
    # Within-theory variance (higher = noisier)
    within_var = stds.mean()
    # Separability: ratio of between-theory variance to within-theory variance
    between_var = means.var()
    separability = between_var / (within_var**2 + 1e-10)
    
    return {
        "K": K, "T": T, "noise": noise, "seeds": seeds,
        "mse_means": {n: float(means[i]) for i, n in enumerate(NAMES)},
        "mse_stds": {n: float(stds[i]) for i, n in enumerate(NAMES)},
        "cv_across_theories": float(cv_across),
        "within_theory_noise": float(within_var),
        "separability": float(separability),
    }


# ──────────────────────────────────────────────
# 6. Main
# ──────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--k", type=int)
    p.add_argument("--t", type=int, default=80)
    p.add_argument("--noise", type=float, default=0.03)
    p.add_argument("--seeds", type=int, default=15)
    p.add_argument("--n-gamma", type=int, default=30)
    p.add_argument("--n-rho", type=int, default=30)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    print("Generic SSM Bake-Off (Task 1b — Realistic)")
    print("=" * 60)
    print("Generator: each theory's OWN dynamics + OWN W matrix")
    print("Fitting: GENERIC Jin dynamics + OLS-learned W")
    print("Question: does multi-channel help when dynamics are unknown?")
    print("=" * 60)

    K_vals = [args.k] if args.k else ([1, 3] if args.quick else [1, 3, 5, 8])
    T = 50 if args.quick else args.t
    seeds = 10 if args.quick else args.seeds
    n_γ = 20 if args.quick else args.n_gamma
    n_ρ = 20 if args.quick else args.n_rho
    noise = args.noise

    print(f"\nConfig: T={T}, noise={noise}, seeds={seeds}, grid={n_γ}×{n_ρ}")
    
    all_results = {}
    for K in K_vals:
        print(f"\n  K={K} ...", end=" ", flush=True)
        t0 = time.monotonic()
        r = compute_mse_matrix(K, T, noise, seeds, n_γ, n_ρ)
        r["time_s"] = round(time.monotonic() - t0, 1)
        all_results[f"K{K}"] = r
        
        print(f"done ({r['time_s']:.0f}s)")
        print(f"    MSE means: " + ", ".join(f"{n}={r['mse_means'][n]:.5f}" for n in NAMES))
        print(f"    CV={r['cv_across_theories']:.4f}  separability={r['separability']:.2f}  within_noise={r['within_theory_noise']:.4f}")

    # Summary
    print(f"\n{'═'*60}")
    print(f"  SUMMARY — Generic SSM Fit Quality vs K")
    print(f"{'═'*60}")
    print(f"  {'K':>5} {'CV_across':>12} {'Separability':>14} {'Within_noise':>14}")
    for K in K_vals:
        r = all_results[f"K{K}"]
        print(f"  {K:>5} {r['cv_across_theories']:>11.4f} {r['separability']:>13.2f} {r['within_theory_noise']:>13.4f}")
    
    # At K=1, all theories should have similar MSE (CV low)
    # At K≥3, MSE should diverge (CV higher) = theories are distinguishable
    cv_1 = all_results.get("K1", {}).get("cv_across_theories", 0)
    best_cv = max(all_results.values(), key=lambda r: r["cv_across_theories"])
    
    print(f"\n  K=1 CV: {cv_1:.4f}")
    print(f"  Best: K={best_cv['K']} CV={best_cv['cv_across_theories']:.4f}")
    
    if best_cv['K'] > 1 and best_cv['cv_across_theories'] > cv_1 * 1.5:
        print(f"  ✅ Multi-channel improves distinguishability!")
        print(f"     CV increases by +{(best_cv['cv_across_theories']/cv_1 - 1)*100:.0f}%")
    elif best_cv['K'] > 1 and best_cv['cv_across_theories'] > cv_1:
        print(f"  ⚠️  Multi-channel helps modestly (+{(best_cv['cv_across_theories']/cv_1 - 1)*100:.0f}%)")
    else:
        print(f"  ❌ Multi-channel does NOT help with generic SSM.")
    
    print(f"\n  Per-theory MSE at each K:")
    for n in NAMES:
        vals = " ".join(f"K{k}={all_results[f'K{k}']['mse_means'][n]:.5f}" for k in K_vals)
        print(f"    {n:>10}: {vals}")
    
    # Save
    out = args.output or str(Path(__file__).parent.parent / "results" / "generic_ssm_bakeoff_results.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  → {out}")


if __name__ == "__main__":
    main()
