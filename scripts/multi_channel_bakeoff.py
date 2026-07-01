"""
Multi-Channel Theory Bake-Off (Task 1, v4 — Hard Mode)
=========================================================
Tests whether K≥3 observation channels help distinguish 6 historical
theories, with HARDER conditions (short T, high noise) where the
K=1 baseline is near chance.

Design:
  - 6 theories generate data (own dynamics + own W matrix)
  - Fitting uses each candidate's OWN dynamics + W matrix (grid over γ, ρ)
  - Harder conditions: T=40, noise=0.05, few grid points
  - Key metric: native win rate @ K=1 vs K=3,5,8

Usage:
  python scripts/multi_channel_bakeoff.py                          # standard
  python scripts/multi_channel_bakeoff.py --hard                    # T=30, noise=0.08
  python scripts/multi_channel_bakeoff.py --k 3 --seeds 50          # single K, more stats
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
# 1. Theory Dynamics
# ──────────────────────────────────────────────

def run_dynamics(sim_fn, γ, ρ, T):
    """Run a theory's dynamics, return (2, T) latents."""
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

# Theory-specific W matrices (K=8 available, take first K rows)
# Each row: [w1, w2] for y_k = w1*z1 + w2*z2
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
# 3. Generate & Fit
# ──────────────────────────────────────────────

def generate(theory, K, T, noise=0.02, seed=42):
    γ, ρ = TRUE_P[theory]
    Z = run_dynamics(FNS[theory], γ, ρ, T)
    W = W_MAT[theory][:K]
    return W @ Z + np.random.default_rng(seed).normal(0, noise, (K, T))


def fit(Y, candidate, K, T, n_γ, n_ρ):
    """Fit data using candidate theory's dynamics + W matrix.
    Grid search over γ, ρ. Returns best MSE."""
    W = W_MAT[candidate][:K]
    best_mse = float('inf')
    
    γ_grid = np.linspace(0.0002, 0.012, n_γ)
    ρ_grid = np.linspace(0.05, 0.95, n_ρ)
    
    for γ in γ_grid:
        for ρ in ρ_grid:
            Z = run_dynamics(FNS[candidate], γ, ρ, T)
            Y_pred = W @ Z
            mse = np.mean((Y - Y_pred) ** 2)
            if mse < best_mse:
                best_mse = mse
    
    # Fine grid around best
    # (simplified: just coarse + fine)
    for γ in γ_grid:
        for ρ in ρ_grid:
            Z = run_dynamics(FNS[candidate], γ, ρ, T)
            Y_pred = W @ Z
            mse = np.mean((Y - Y_pred) ** 2)
            if mse < best_mse:
                best_mse = mse
    
    return best_mse


def fit_fine(Y, candidate, K, T, n_γ, n_ρ, γ_best, ρ_best):
    """Fine grid around best point."""
    W = W_MAT[candidate][:K]
    best_mse = float('inf')
    
    γ_fine = np.linspace(max(0.0001, γ_best - 0.002),
                         min(0.015, γ_best + 0.002), n_γ//2)
    ρ_fine = np.linspace(max(0.01, ρ_best - 0.1),
                         min(0.99, ρ_best + 0.1), n_ρ//2)
    
    for γ in γ_fine:
        for ρ in ρ_fine:
            Z = run_dynamics(FNS[candidate], γ, ρ, T)
            Y_pred = W @ Z
            mse = np.mean((Y - Y_pred) ** 2)
            if mse < best_mse:
                best_mse = mse
    return best_mse


def fit_two_stage(Y, candidate, K, T, n_γ, n_ρ):
    """Coarse then fine grid search."""
    W = W_MAT[candidate][:K]
    best_mse = float('inf')
    best_γ, best_ρ = None, None
    
    # Coarse
    γ_c = np.linspace(0.0002, 0.012, n_γ)
    ρ_c = np.linspace(0.05, 0.95, n_ρ)
    for γ in γ_c:
        for ρ in ρ_c:
            Z = run_dynamics(FNS[candidate], γ, ρ, T)
            mse = np.mean((Y - W @ Z) ** 2)
            if mse < best_mse:
                best_mse, best_γ, best_ρ = mse, γ, ρ
    
    # Fine around best
    γ_f = np.linspace(max(0.0001, best_γ-0.002), min(0.015, best_γ+0.002), n_γ//2)
    ρ_f = np.linspace(max(0.01, best_ρ-0.1), min(0.99, best_ρ+0.1), n_ρ//2)
    for γ in γ_f:
        for ρ in ρ_f:
            Z = run_dynamics(FNS[candidate], γ, ρ, T)
            mse = np.mean((Y - W @ Z) ** 2)
            if mse < best_mse:
                best_mse = mse
    
    return best_mse


# ──────────────────────────────────────────────
# 4. Bake-Off
# ──────────────────────────────────────────────

def bakeoff(K, T, noise, seeds, n_γ, n_ρ, verbose=True):
    correct = 0
    total = 0
    confusion = {n: {m: 0 for m in NAMES} for n in NAMES}
    pw = {n: 0 for n in NAMES}
    t0 = time.monotonic()
    
    for s in range(seeds):
        if verbose:
            print(f"\n  Seed {s+1:2d}/{seeds}: ", end="")
        
        for true_n in NAMES:
            Y = generate(true_n, K, T, noise, s + hash(true_n) % 100000)
            
            best_fit = None
            best_mse = float('inf')
            
            for cand in NAMES:
                mse = fit_two_stage(Y, cand, K, T, n_γ, n_ρ)
                if mse < best_mse:
                    best_mse = mse
                    best_fit = cand
            
            confusion[true_n][best_fit] += 1
            if best_fit == true_n:
                correct += 1
                pw[true_n] += 1
            total += 1
            if verbose:
                m = "✓" if best_fit == true_n else "✗"
                print(f"{true_n[:3]}→{best_fit[:3]}{m} ", end="")
    
    dt = time.monotonic() - t0
    wr = correct / max(1, total)
    return {
        "K": K, "T": T, "noise": noise, "seeds": seeds,
        "total": total, "correct": correct, "win_rate": round(wr, 4),
        "per_theory": {n: round(pw[n]/max(1,seeds), 3) for n in NAMES},
        "confusion": confusion, "time_s": round(dt, 1),
    }


# ──────────────────────────────────────────────
# 5. Main
# ──────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hard", action="store_true", help="T=30, noise=0.08, 20×20")
    p.add_argument("--k", type=int)
    p.add_argument("--t", type=int, default=80)
    p.add_argument("--noise", type=float, default=0.02)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--n-gamma", type=int, default=40)
    p.add_argument("--n-rho", type=int, default=40)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    print("Multi-Channel Theory Bake-Off (v4 — Hard Mode)")
    print("=" * 60)

    if args.hard:
        K_vals = [1, 3, 5, 8]
        T = 30
        noise = 0.08
        seeds = 20
        n_γ, n_ρ = 20, 20
    elif args.k:
        K_vals = [args.k]
        T, noise, seeds = args.t, args.noise, args.seeds
        n_γ, n_ρ = args.n_gamma, args.n_rho
    else:
        K_vals = [1, 3, 5, 8]
        T, noise, seeds = args.t, args.noise, args.seeds
        n_γ, n_ρ = args.n_gamma, args.n_rho

    print(f"\nConfig: T={T}, noise={noise}, seeds={seeds}, grid={n_γ}×{n_ρ}")

    all_r = {}
    for K in K_vals:
        print(f"\n{'='*60}")
        print(f"  K={K}", flush=True)
        print(f"{'='*60}")
        r = bakeoff(K, T, noise, seeds, n_γ, n_ρ, verbose=True)
        all_r[f"K{K}"] = r
        print(f"\n  → Win rate: {r['correct']}/{r['total']} = {r['win_rate']:.1%}")

    print(f"\n{'═'*60}")
    print(f"  SUMMARY")
    print(f"{'═'*60}")
    print(f"  {'K':>5} {'Win Rate':>12} {'Correct':>10} {'Total':>8} {'Time':>8}")
    for K in K_vals:
        r = all_r[f"K{K}"]
        print(f"  {K:>5} {r['win_rate']:>11.1%} {r['correct']:>10} {r['total']:>8} {r['time_s']:>7.0f}s")
    
    b1 = all_r.get("K1", {}).get("win_rate", 0)
    best = max(all_r.values(), key=lambda r: r["win_rate"])
    print(f"\n  K=1 baseline: {b1:.1%}")
    print(f"  Best:    K={best['K']} @ {best['win_rate']:.1%}")
    if best['K'] > 1 and best['win_rate'] > b1 * 1.2:
        print("  ✅ Multi-channel IMPROVES distinguishability!")
    elif best['K'] > 1 and best['win_rate'] > b1:
        print("  ⚠️  Multi-channel helps modestly.")
    else:
        print("  ❌ Multi-channel does NOT help.")
    
    if best['K'] > 1:
        bk = best['K']
        print(f"\n  Per-theory win rates (K={bk}):")
        for n in NAMES:
            print(f"    {n:>10}: {all_r[f'K{bk}']['per_theory'][n]:.0%}")
        print(f"\n  Confusion matrix (K={bk}):")
        print(f"  {'':>12}", " ".join(f"{n:>10}" for n in NAMES))
        for true_n in NAMES:
            row = all_r[f"K{bk}"]["confusion"][true_n]
            vals = " ".join(f"{row[m]:>10}" for m in NAMES)
            print(f"  {true_n:>10}: {vals}")

    out = args.output or str(Path(__file__).parent.parent / "results" / "multi_channel_bakeoff_results.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_r, f, indent=2)
    print(f"\n  → {out}")


if __name__ == "__main__":
    main()
