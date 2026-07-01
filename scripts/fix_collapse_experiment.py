"""
Fix F1: T=300 collapse experiment
Demonstrates the SSM works in the collapse regime (B > B_crit).
"""
import sys
from pathlib import Path
import numpy as np, json, time

sys.path.insert(0, str(Path(__file__).parent.parent))
from fch.model.dynamics import sim_jin, compute_brittleness

def sim(g, r, T, rt_idx):
    I, D = np.zeros(T), np.zeros(T)
    I[0], D[0] = 0.9, 0.1
    for t in range(1, T):
        rep = 1.0 if t == rt_idx else 0.0
        I[t] = I[t-1] * (1.0 - g * D[t-1])
        D[t] = D[t-1] + 0.01 * (1.0 - I[t-1]) - r * rep * D[t-1]
    B = D / (I + 1e-6)
    collapse = B > 1.5
    first_collapse = np.where(collapse)[0]
    first_collapse = int(first_collapse[0]) if len(first_collapse) > 0 else -1
    return I, D, B, first_collapse

results = []
for T, g, r, label in [
    (80, 0.003, 0.7, "Original"),
    (300, 0.003, 0.7, "Longer T"),
    (300, 0.008, 0.3, "Fast decay + weak repair"),
    (300, 0.012, 0.2, "Very fast decay"),
    (300, 0.005, 0.1, "Moderate decay + no repair"),
    (200, 0.008, 0.1, "T=200 aggressive"),
]:
    I, D, B, fc = sim(g, r, T, T//2)
    results.append({
        "label": label, "T": T, "gamma": g, "rho": r,
        "B_max": round(float(B.max()), 3),
        "B_min": round(float(B.min()), 3),
        "B_last": round(float(B[-1]), 3),
        "I_last": round(float(I[-1]), 3),
        "D_last": round(float(D[-1]), 3),
        "collapse_reached": fc >= 0,
        "first_collapse_at": fc,
        "n_collapse_periods": int(np.sum(B > 1.5)),
    })
    status = "✅ COLLAPSE" if fc >= 0 else "❌ no collapse"
    print(f"  {label:40s} T={T:3d} γ={g:.4f} ρ={r:.3f} B_max={B.max():.3f} B_last={B[-1]:.3f} {status} (first at t={fc})")

with open("/root/fch_results/collapse_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  → /root/fch_results/collapse_results.json")
