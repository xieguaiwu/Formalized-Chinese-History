"""
Macroeconomic Structural Ablation — Main Experiment Runner.

Compares competing macro theories (RBC, New Keynesian, Minsky) 
via structural ablation on FRED time series data.

Usage:
    python macro/main.py                    # Full experiment with WAIC comparison
    python macro/main.py --synthetic        # Use synthetic data (no API key needed)
    python macro/main.py --quick            # Minimal run for testing
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpyro
import numpy as np

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from macro.models.dsge_ssm import (
    model_ar1, model_rbc, model_nk, model_minsky,
    run_mcmc, compute_waic,
)
from macro.data.fred_data import fetch_fred_data, preprocess_macro_data


def standardize(x):
    """Z-score standardize."""
    return (x - x.mean()) / x.std()


def run_experiment(data_dict, warmup=300, samples=300, timeout=1200):
    """Run structural ablation experiment on macro data.
    
    Args:
        data_dict: dict with 'gdp_growth', 'inflation', 'fedfunds' keys
        warmup: MCMC warmup steps
        samples: MCMC samples
        timeout: per-model timeout in seconds
    
    Returns:
        dict with all results
    """
    # Prepare observations
    y = jnp.array(standardize(data_dict["gdp_growth"].values).astype(np.float32))
    has_inflation = "inflation" in data_dict
    has_rates = "fedfunds" in data_dict
    
    pi = jnp.array(standardize(data_dict["inflation"].values).astype(np.float32)) if has_inflation else None
    i_rate = jnp.array(standardize(data_dict["fedfunds"].values).astype(np.float32)) if has_rates else None
    
    T = len(y)
    results = {
        "config": {"T": T, "warmup": warmup, "samples": samples},
        "models": {},
    }
    print(f"\n{'='*60}")
    print(f"Macro Structural Ablation — T={T} obs")
    print(f"{'='*60}")
    
    # ─── Model 1: AR(1) baseline ───
    print("\n[AR(1) Baseline] No theory structure")
    try:
        m, dt = run_mcmc(model_ar1, y, warmup=warmup, samples=samples, timeout=timeout)
        s = m.get_samples()
        results["models"]["ar1"] = {
            "time_s": round(dt, 1),
            "phi": float(jnp.mean(s["phi"])),
            "phi_std": float(jnp.std(s["phi"])),
            "sigma": float(jnp.mean(s["sigma"])),
        }
        w = compute_waic(m)
        if w is not None:
            results["models"]["ar1"]["waic"] = float(w)
        print(f"  φ={results['models']['ar1']['phi']:.3f} WAIC={results['models']['ar1'].get('waic','?'):>8}  [{dt:.0f}s]")
    except Exception as e:
        print(f"  FAILED: {e}")
        results["models"]["ar1"] = {"error": str(e)}
    
    # ─── Model 2: RBC ───
    print("\n[RBC] Technology shock → output")
    try:
        m, dt = run_mcmc(model_rbc, y, warmup=warmup, samples=samples, timeout=timeout)
        s = m.get_samples()
        results["models"]["rbc"] = {
            "time_s": round(dt, 1),
            "rho": float(jnp.mean(s["rho"])),
            "sigma_z": float(jnp.mean(s["sigma_z"])),
            "sigma_y": float(jnp.mean(s["sigma_y"])),
        }
        w = compute_waic(m)
        if w is not None:
            results["models"]["rbc"]["waic"] = float(w)
        print(f"  ρ={results['models']['rbc']['rho']:.3f} WAIC={results['models']['rbc'].get('waic','?'):>8}  [{dt:.0f}s]")
    except Exception as e:
        print(f"  FAILED: {e}")
        results["models"]["rbc"] = {"error": str(e)}
    
    # ─── Model 3: New Keynesian (if multi-channel data available) ───
    if has_inflation and has_rates:
        print("\n[New Keynesian] Phillips curve + Taylor rule")
        try:
            m, dt = run_mcmc(model_nk, y, pi, i_rate, warmup=warmup, samples=samples, timeout=timeout)
            s = m.get_samples()
            results["models"]["nk"] = {
                "time_s": round(dt, 1),
                "beta": float(jnp.mean(s["beta"])),
                "kappa": float(jnp.mean(s["kappa"])),
                "phi_pi": float(jnp.mean(s["phi_pi"])),
                "phi_y": float(jnp.mean(s["phi_y"])),
            }
            w = compute_waic(m)
            if w is not None:
                results["models"]["nk"]["waic"] = float(w)
            print(f"  κ={results['models']['nk']['kappa']:.3f} φ_π={results['models']['nk']['phi_pi']:.2f} WAIC={results['models']['nk'].get('waic','?'):>8}  [{dt:.0f}s]")
        except Exception as e:
            print(f"  FAILED: {e}")
            results["models"]["nk"] = {"error": str(e)}
    else:
        print("\n[New Keynesian] SKIP — need inflation + fed funds data")
    
    # ─── Model 4: Minsky ───
    print("\n[Minsky] Debt → fragility → crisis")
    try:
        m, dt = run_mcmc(model_minsky, y, warmup=warmup, samples=samples, timeout=timeout)
        s = m.get_samples()
        results["models"]["minsky"] = {
            "time_s": round(dt, 1),
            "gamma": float(jnp.mean(s["gamma"])),
            "delta": float(jnp.mean(s["delta"])),
            "alpha": float(jnp.mean(s["alpha"])),
            "beta_d": float(jnp.mean(s["beta_d"])),
        }
        w = compute_waic(m)
        if w is not None:
            results["models"]["minsky"]["waic"] = float(w)
        print(f"  γ={results['models']['minsky']['gamma']:.3f} β_d={results['models']['minsky']['beta_d']:.3f} WAIC={results['models']['minsky'].get('waic','?'):>8}  [{dt:.0f}s]")
    except Exception as e:
        print(f"  FAILED: {e}")
        results["models"]["minsky"] = {"error": str(e)}
    
    # ─── Structural Ablation Summary ───
    print(f"\n{'='*60}")
    print("Structural Ablation Results")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'WAIC':>10} {'ΔWAIC':>10} {'Time':>8}")
    print("-" * 50)
    
    waics = {}
    for name, r in results["models"].items():
        if "waic" in r:
            waics[name] = r["waic"]
    
    if waics:
        best_name = min(waics, key=waics.get)
        best_waic = waics[best_name]
        for name in ["ar1", "rbc", "nk", "minsky"]:
            if name in waics:
                delta = waics[name] - best_waic
                t = results["models"][name].get("time_s", 0)
                print(f"{name:<20} {waics[name]:>10.1f} {delta:>+10.1f} {t:>7.0f}s")
        results["ablation"] = {
            "winner": best_name,
            "best_waic": float(best_waic),
            "delta_waic": {n: float(w - best_waic) for n, w in waics.items()},
        }
        print(f"\n  🏆 Best model by WAIC: {best_name} ({best_waic:.1f})")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Macro Structural Ablation")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data")
    parser.add_argument("--quick", action="store_true", help="Quick test (100 warmup, 100 samples)")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()
    
    # Get data
    if args.synthetic:
        print("Using SYNTHETIC macro data")
        from macro.data.fred_data import _make_synthetic_macro_data
        data = _make_synthetic_macro_data(T=200)
    else:
        print("Fetching FRED data...")
        df = fetch_fred_data()
        if len(df) > 10:
            data = preprocess_macro_data(df)
            print(f"FRED data: {len(data)} obs, {list(data.columns)}")
        else:
            print("FRED unavailable, falling back to synthetic")
            from macro.data.fred_data import _make_synthetic_macro_data
            data = _make_synthetic_macro_data(T=200)
    
    # Run experiment
    warmup = 100 if args.quick else 300
    samples = 100 if args.quick else 300
    timeout = 300 if args.quick else 1800
    
    results = run_experiment(data, warmup=warmup, samples=samples, timeout=timeout)
    
    # Save results
    output_path = args.output or str(Path(__file__).parent / "results" / "macro_ablation_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults → {output_path}")


if __name__ == "__main__":
    main()
