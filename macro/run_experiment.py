"""
Macro Structural Ablation — Simple Runner.

Usage:
    python macro/run_experiment.py [--quick] [--synthetic]
"""

import argparse
import json
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from macro.data.fred_data import fetch_fred_data, preprocess_macro_data, _make_synthetic_macro_data
from macro.models.dsge_ssm import (
    model_ar1, model_rbc, model_nk, model_minsky,
    run_mcmc, compute_waic,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    warmup = 100 if args.quick else 300
    samples = 100 if args.quick else 300
    timeout = 120 if args.quick else 600

    # Data
    if args.synthetic:
        data = _make_synthetic_macro_data(T=100)
    else:
        df = fetch_fred_data()
        data = preprocess_macro_data(df) if len(df) > 50 else _make_synthetic_macro_data(T=200)

    # Prepare observations
    y = jnp.array(data["gdp_growth"].values.astype(np.float32))
    y = (y - y.mean()) / y.std()

    results = {"T": len(y), "warmup": warmup, "samples": samples, "models": {}}

    # AR(1) baseline
    print("\n[AR(1)] Baseline")
    try:
        m, dt = run_mcmc(model_ar1, y, warmup=warmup, samples=samples, timeout=timeout)
        s = m.get_samples()
        results["models"]["ar1"] = {
            "time_s": round(dt, 1),
            "phi": float(jnp.mean(s["phi"])),
            "waic": float(compute_waic(m) or 0),
        }
        print(f"  φ={results['models']['ar1']['phi']:.3f}  [{dt:.0f}s]")
    except Exception as e:
        print(f"  FAILED: {e}")
        results["models"]["ar1"] = {"error": str(e)}

    # RBC
    print("[RBC] Technology → output")
    try:
        m, dt = run_mcmc(model_rbc, y, warmup=warmup, samples=samples, timeout=timeout)
        s = m.get_samples()
        results["models"]["rbc"] = {
            "time_s": round(dt, 1),
            "rho": float(jnp.mean(s["rho"])),
            "waic": float(compute_waic(m) or 0),
        }
        print(f"  ρ={results['models']['rbc']['rho']:.3f}  [{dt:.0f}s]")
    except Exception as e:
        print(f"  FAILED: {e}")
        results["models"]["rbc"] = {"error": str(e)}

    # Minsky
    print("[Minsky] Debt → fragility")
    try:
        m, dt = run_mcmc(model_minsky, y, warmup=warmup, samples=samples, timeout=timeout)
        s = m.get_samples()
        results["models"]["minsky"] = {
            "time_s": round(dt, 1),
            "alpha": float(jnp.mean(s["alpha"])),
            "beta_d": float(jnp.mean(s["beta_d"])),
            "waic": float(compute_waic(m) or 0),
        }
        print(f"  α={results['models']['minsky']['alpha']:.2f} β_d={results['models']['minsky']['beta_d']:.3f}  [{dt:.0f}s]")
    except Exception as e:
        print(f"  FAILED: {e}")
        results["models"]["minsky"] = {"error": str(e)}

    # Results
    print(f"\n{'='*50}")
    print("Structural Ablation Results")
    print(f"{'='*50}")
    print(f"{'Model':<15} {'WAIC':>10} {'ΔWAIC':>10} {'Time':>8}")
    print("-" * 45)

    waics = {n: r["waic"] for n, r in results["models"].items() if "waic" in r}
    if waics:
        best = min(waics, key=waics.get)
        for name in ["ar1", "rbc", "minsky"]:
            if name in waics:
                d = waics[name] - waics[best]
                t = results["models"][name].get("time_s", 0)
                print(f"{name:<15} {waics[name]:>10.1f} {d:>+10.1f} {t:>7.0f}s")
        print(f"\n  🏆 Best: {best} (WAIC={waics[best]:.1f})")

    out = Path(__file__).parent / "results" / "macro_ablation.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
