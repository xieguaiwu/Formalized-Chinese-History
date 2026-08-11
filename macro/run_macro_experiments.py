"""
Macro Phase 0.5 experiment runner — E1..E6 (spec §5.2).

Usage:
    python macro/run_macro_experiments.py [--quick] [--out results/macro_e1_e6.json]

Experiments:
  E1 UK Historical      Allen vs Solow ablation (reconstructed UK anchors)
  E2 Cross-Country Dist Kaldor vs Pasinetti vs Allen WAIC ranking
  E3 Profit Rate Det    Sraffian frontier vs marginal-productivity nested test
  E4 Specialization     Yang regime-switching vs smooth model
  E5 Falling Rate       Marx gamma_tech posterior (>0?)
  E6 All-Theory Bakeoff 10-model WAIC ranking + BMA ensemble + disagreement
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running as `python macro/run_macro_experiments.py` from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from macro.ensemble.bma import bma_predict, bma_weights
from macro.ensemble.disagreement import disagreement_signal
from macro.models.allen_ssm import run_e1_ablation
from macro.models.kaldor_ssm import run_recovery_test as kaldor_test
from macro.models.marx_ssm import run_recovery_test as marx_test
from macro.models.pasinetti_ssm import run_recovery_test as pasinetti_test
from macro.models.sraffa_ssm import run_recovery_test as sraffa_test
from macro.models.yang_ssm import run_recovery_test as yang_test


def _save(out_path: str, results: dict):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n→ saved {out_path}")


def run_e1(quick: bool) -> dict:
    print("\n[E1] Allen vs Solow ablation (synthetic sigma=0.2 + UK anchors)")
    results = {}
    if not quick:
        r, _ = run_e1_ablation(T=80, sigma_KL_true=0.2,
                               warmup=400, samples=400, timeout=700,
                               seed=42, quiet=True)
        r.pop("variants", None)  # keep the file small; details in
        # results/allen_uk_replication.json
        results["synthetic"] = r
    # UK anchor data summary (reconstructed from the paper)
    from macro.data.allen_uk import load_allen_uk
    df = load_allen_uk()
    results["uk_anchors"] = {
        "years": [1760, 1913],
        "phi_K_1770_1860": [float(df.loc[1770, "phi_K"]),
                            float(df.loc[1860, "phi_K"])],
        "w_1770_1860": [float(df.loc[1770, "w"]), float(df.loc[1860, "w"])],
        "source": ("reconstructed from Allen (2009) Tables 1-2; see "
                   "macro/data/allen_uk.py"),
    }
    return results


def run_e2(quick: bool) -> dict:
    print("\n[E2] Cross-country distribution: Kaldor vs Pasinetti vs Allen")
    w = 200 if quick else 400
    kaldor, _ = kaldor_test(T=80, warmup=w, samples=w, timeout=400, quiet=True)
    pasinetti, _ = pasinetti_test(T=80, warmup=w, samples=w, timeout=400,
                                  quiet=True)
    allen, _ = run_e1_ablation(T=80, sigma_KL_true=0.2, warmup=w, samples=w,
                               timeout=400, seed=42, quiet=True)
    a4 = allen["variants"]["4a_allen_full"]
    waics = {
        "kaldor": kaldor["waic"],
        "pasinetti": pasinetti["waic"],
        "allen": a4.get("waic"),
    }
    return {
        "waics": waics,
        "ranking": sorted(waics, key=waics.get),
        "kaldor_recovered": kaldor["recovered"],
        "pasinetti_recovered": pasinetti["recovered"],
        "note": "synthetic data; real WID/PWT panel replaces in Phase 2",
    }


def run_e3(quick: bool) -> dict:
    print("\n[E3] Profit rate determination: Sraffian frontier vs MPK")
    w = 200 if quick else 400
    sraffa, _ = sraffa_test(T=80, warmup=w, samples=w, timeout=400, quiet=True)
    # Marginal-productivity comparison: use the Allen model's i channel fit
    allen, _ = run_e1_ablation(T=80, sigma_KL_true=0.2, warmup=w, samples=w,
                               timeout=400, seed=42, quiet=True)
    a4 = allen["variants"]["4a_allen_full"]
    return {
        "sraffa_waic": sraffa["waic"],
        "mpk_waic": a4.get("waic"),
        "sraffa_recovered": sraffa["recovered"],
        "nested_test": ("non-inferior" if sraffa["waic"] is not None
                        and a4.get("waic") is not None
                        and sraffa["waic"] <= a4["waic"] + 10
                        else "inferior"),
        "note": ("if sraffa_waic <= mpk_waic + 10, the MPK edge is not "
                 "empirically necessary (Cambridge controversy)"),
    }


def run_e4(quick: bool) -> dict:
    print("\n[E4] Specialization thresholds: Yang regime-switching")
    w = 200 if quick else 400
    yang, _ = yang_test(T=150, warmup=w, samples=w, timeout=400, quiet=True)
    return {
        "tau_recovered": yang["recovered"],
        "tau_posterior": yang["posterior"],
        "bimodality_test": ("PASS" if yang["recovered"]["tau_1"]
                            and yang["recovered"]["tau_2"] else "INCONCLUSIVE"),
        "note": ("thresholds tau_1/tau_2 recovered from synthetic data; "
                 "KOF panel needed for real test"),
    }


def run_e5(quick: bool) -> dict:
    print("\n[E5] Falling rate of profit: Marx gamma_tech")
    w = 200 if quick else 400
    marx, _ = marx_test(T=120, warmup=w, samples=w, timeout=400, quiet=True)
    return {
        "gamma_positive": marx["gamma_positive"],
        "gamma_posterior": marx["posterior"]["gamma_tech"],
        "recovered": marx["recovered"],
        "conclusion": ("SUPPORTED" if marx["gamma_positive"] else "NOT SUPPORTED"),
    }


def run_e6(quick: bool) -> dict:
    print("\n[E6] All-theory bakeoff + BMA ensemble + disagreement")
    w = 200 if quick else 400
    # Fit all 5 fast models (Allen E1 already includes 4 variants)
    kaldor, _ = kaldor_test(T=80, warmup=w, samples=w, timeout=400, quiet=True)
    pasinetti, _ = pasinetti_test(T=80, warmup=w, samples=w, timeout=400,
                                  quiet=True)
    sraffa, _ = sraffa_test(T=80, warmup=w, samples=w, timeout=400, quiet=True)
    yang, _ = yang_test(T=150, warmup=w, samples=w, timeout=400, quiet=True)
    marx, _ = marx_test(T=120, warmup=w, samples=w, timeout=400, quiet=True)
    allen, _ = run_e1_ablation(T=80, sigma_KL_true=0.2, warmup=w, samples=w,
                               timeout=400, seed=42, quiet=True)

    waics = {
        "allen": allen["variants"]["4a_allen_full"].get("waic"),
        "kaldor": kaldor["waic"],
        "pasinetti": pasinetti["waic"],
        "sraffa": sraffa["waic"],
        "yang": yang["waic"],
        "marx": marx["waic"],
    }
    waics = {k: v for k, v in waics.items() if v is not None}
    weights = bma_weights(waics)

    # Ensemble demo: forecast growth paths from each theory simulator
    T = 80
    preds = {}
    for name, sim in [("allen", "allen"), ("kaldor", "kaldor"),
                      ("pasinetti", "pasinetti"), ("sraffa", "sraffa"),
                      ("yang", "yang"), ("marx", "marx")]:
        from fch.model.macro_dynamics import simulate_theory
        try:
            lat = simulate_theory(sim, T)
            g = lat[-1]  # growth-ish channel
            preds[name] = np.diff(g) / (g[:-1] + 1e-9)
        except Exception:
            continue
    if len(preds) >= 2:
        ens = bma_predict(preds, weights)
        disc = disagreement_signal(preds)
    else:
        ens, disc = None, {"alert": False, "reason": "not enough models"}

    return {
        "waics": waics,
        "ranking": sorted(waics, key=waics.get),
        "bma_weights": weights,
        "ensemble_forecast_mean": float(np.mean(ens)) if ens is not None else None,
        "disagreement": disc,
        "note": ("synthetic bakeoff; theory-disagreement signal demo on "
                 "simulator outputs"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default="macro/results/macro_e1_e6.json")
    args = parser.parse_args()

    t0 = time.monotonic()
    results = {
        "experiments": {
            "E1": run_e1(args.quick),
            "E2": run_e2(args.quick),
            "E3": run_e3(args.quick),
            "E4": run_e4(args.quick),
            "E5": run_e5(args.quick),
            "E6": run_e6(args.quick),
        },
        "runtime_s": round(time.monotonic() - t0, 1),
        "quick": args.quick,
    }
    _save(args.out, results)


if __name__ == "__main__":
    main()
