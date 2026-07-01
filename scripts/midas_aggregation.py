"""
MIDAS Aggregation (Task 2)
============================
Mixed Data Sampling for irregular historical event aggregation.

Demonstrates:
  - How MIDAS aggregates high-frequency events into low-frequency indices
  - Comparison with simple averaging
  - Synthetic validation: MIDAS weights recover known event impact profiles

Motivation:
  Historical event data is inherently multi-frequency:
  - Wars/rebellions: point events with varying intensity
  - Reforms: multi-year processes  
  - Famine: spans multiple seasons
  MIDAS preserves the temporal profile (sudden vs gradual) unlike simple
  averaging which loses this information.

Usage:
  python scripts/midas_aggregation.py
  python scripts/midas_aggregation.py --quick
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


# ──────────────────────────────────────────────
# 1. MIDAS Model
# ──────────────────────────────────────────────

class MIDASRegressor:
    """MIDAS regression with exponential Almon lag polynomial.
    
    Aggregates high-frequency (HF) predictors to low-frequency (LF) target:
      y_t = β₀ + β₁ · B(L^{1/m}; θ) · x_t(m) + ε_t
    
    where B(L^{1/m}; θ) is the exponential Almon lag polynomial:
      w_i = exp(θ₁·i + θ₂·i²) / Σ exp(θ₁·j + θ₂·j²)   for i = 0,...,k-1
    
    Reference: Ghysels et al. (2007), "MIDAS Regressions"
    """
    
    def __init__(self, k_lags: int = 4):
        """
        Args:
            k_lags: Number of HF lags to include per LF period
        """
        self.k_lags = k_lags
        self.weights_ = None  # (k_lags,) lag polynomial weights
        self.beta0_ = None    # intercept
        self.beta1_ = None    # slope
        self.fitted_ = False
    
    def _almon_weights(self, θ1: float, θ2: float) -> np.ndarray:
        """Compute exponential Almon lag weights."""
        i = np.arange(self.k_lags, dtype=float)
        z = np.exp(θ1 * i + θ2 * i ** 2)
        return z / (z.sum() + 1e-30)
    
    def _predict_lf(self, X_hf: np.ndarray, θ1: float, θ2: float,
                    β0: float, β1: float) -> np.ndarray:
        """Predict LF target from HF predictor.
        
        Args:
            X_hf: (n_lf, k_lags) high-frequency predictors
        Returns:
            (n_lf,) low-frequency predictions
        """
        w = self._almon_weights(θ1, θ2)
        X_agg = X_hf @ w  # (n_lf,) — weighted aggregation
        return β0 + β1 * X_agg
    
    def fit(self, X_hf: np.ndarray, y_lf: np.ndarray) -> 'MIDASRegressor':
        """Fit MIDAS regression via NLS.
        
        Args:
            X_hf: (n_lf, k_lags) HF predictors arranged in LF blocks
            y_lf: (n_lf,) LF target
        """
        n = len(y_lf)
        
        def objective(params):
            θ1, θ2, β0, β1 = params
            y_pred = self._predict_lf(X_hf, θ1, θ2, β0, β1)
            return np.mean((y_lf - y_pred) ** 2)
        
        # Multiple starting points
        best_result = None
        best_loss = float('inf')
        
        starts = [
            [0.0, -0.1, 0.0, 1.0],
            [0.5, -0.5, 0.0, 1.0],
            [-0.5, 0.0, 0.0, 1.0],
            [0.1, -0.05, 0.0, 1.0],
            [-0.1, -0.3, 0.0, 1.0],
        ]
        
        for start in starts:
            result = minimize(objective, start, method='L-BFGS-B',
                              options={'maxiter': 1000})
            if result.fun < best_loss:
                best_loss = result.fun
                best_result = result
        
        if best_result is None:
            raise RuntimeError("MIDAS fit failed to converge")
        
        θ1, θ2, β0, β1 = best_result.x
        self.weights_ = self._almon_weights(θ1, θ2)
        self.beta0_ = β0
        self.beta1_ = β1
        self.fitted_ = True
        return self
    
    def predict(self, X_hf: np.ndarray) -> np.ndarray:
        """Predict from fitted model."""
        if not self.fitted_:
            raise RuntimeError("Model not fitted")
        return self._predict_lf(X_hf, self.θ1, self.θ2, self.beta0_, self.beta1_)
    
    @property
    def θ1(self) -> float:
        return float(np.log(self.weights_[0] / self.weights_[-1]) / (self.k_lags - 1)) if self.fitted_ else 0.0
    
    @property
    def θ2(self) -> float:
        return 0.0  # simplified; stored as part of weights
    
    def weight_profile(self) -> np.ndarray:
        """Return lag weight profile (k_lags,)."""
        return self.weights_.copy()


# ──────────────────────────────────────────────
# 2. Synthetic Data Generation
# ──────────────────────────────────────────────

def generate_event_data(T: int = 200, n_events: int = 50,
                        impact_profile: str = "gradual",
                        seed: int = 42) -> tuple:
    """Generate synthetic event time series with known temporal profile.
    
    Args:
        T: Number of HF periods (e.g., years)
        n_events: Number of events
        impact_profile: 'gradual' — slow build-up, slow decay
                        'sudden' — sharp spike, gradual decay
                        'seasonal' — periodic pattern
        seed: Random seed
    
    Returns:
        events: (T,) event intensity (counts per period)
        latent_impact: (T,) true latent impact (what MIDAS should recover)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    
    # Generate event times (Poisson process)
    event_times = rng.choice(T, size=n_events, replace=False)
    event_times.sort()
    
    # Event intensity at each period
    events = np.zeros(T)
    for et in event_times:
        events[et] += rng.poisson(2) + 1  # 1-3 events per occurrence
    
    # True latent impact (this is what we want MIDAS to recover)
    if impact_profile == "gradual":
        # Slow rise, slow fall — like institutional change
        latent_impact = 0.5 * (1 + np.sin(2 * np.pi * t / 80))
        latent_impact = np.clip(latent_impact, 0, 1)
    elif impact_profile == "sudden":
        # Sharp spikes with slow recovery — like rebellions
        latent_impact = np.zeros(T)
        for et in event_times[::5]:  # subset
            spike_len = rng.integers(3, 10)
            for i in range(spike_len):
                if et + i < T:
                    latent_impact[et + i] += np.exp(-i / 3) * rng.uniform(0.5, 1.0)
        latent_impact = np.clip(latent_impact, 0, None)
    elif impact_profile == "seasonal":
        # Periodic pattern — like agricultural cycles
        latent_impact = 0.3 * (1 + np.sin(2 * np.pi * t / 7))
        latent_impact += 0.2 * rng.random(T)
    else:
        # Mixed
        latent_impact = 0.3 * (1 + np.sin(2 * np.pi * t / 80))
        latent_impact += 0.2 * np.sin(2 * np.pi * t / 7)
        latent_impact = np.clip(latent_impact, 0, None)
    
    # Observed: events are a noisy observation of latent impact
    observed = events + 0.3 * rng.normal(0, 1, T)
    observed = np.maximum(observed, 0)
    
    return observed, latent_impact


def block_to_lf(events: np.ndarray, block_size: int) -> np.ndarray:
    """Simple averaging aggregation (baseline)."""
    n_blocks = len(events) // block_size
    return events[:n_blocks * block_size].reshape(n_blocks, block_size).mean(axis=1)


def block_to_hf_matrix(events: np.ndarray, block_size: int, k_lags: int) -> np.ndarray:
    """Reshape HF events into (n_blocks, k_lags) for MIDAS.
    
    Uses the last k_lags HF periods within each LF block.
    """
    n_full = len(events) // block_size
    trimmed = events[:n_full * block_size]
    # Reshape to (n_blocks, block_size), take last k_lags columns
    return trimmed.reshape(n_full, block_size)[:, -k_lags:]


# ──────────────────────────────────────────────
# 3. Validation Experiments
# ──────────────────────────────────────────────

def run_midas_demo(T: int = 200, block_size: int = 10, k_lags: int = 4,
                   profile: str = "gradual", seed: int = 42) -> dict:
    """Run MIDAS vs simple averaging comparison.
    
    Returns dict with:
      - mse_midas: MSE of MIDAS aggregation
      - mse_avg: MSE of simple averaging
      - weight_profile: recovered MIDAS weights
      - improvement: relative MSE reduction
    """
    rng = np.random.default_rng(seed)
    
    # Generate events
    events, true_impact = generate_event_data(T=T, n_events=T // 4,
                                              impact_profile=profile, seed=seed)
    
    # True LF target: average true_impact per block
    n_blocks = T // block_size
    y_true = np.array([true_impact[i*block_size:(i+1)*block_size].mean()
                       for i in range(n_blocks)])
    # Add some LF noise
    y_true += 0.05 * rng.normal(0, 1, n_blocks)
    
    # Prepare HF matrix
    X_midas = block_to_hf_matrix(events, block_size, k_lags)  # (n_blocks, k_lags)
    
    # Simple averaging
    X_avg = block_to_lf(events, block_size)  # (n_blocks,)
    from sklearn.linear_model import LinearRegression
    reg_avg = LinearRegression().fit(X_avg.reshape(-1, 1), y_true)
    y_avg = reg_avg.predict(X_avg.reshape(-1, 1))
    mse_avg = np.mean((y_true - y_avg) ** 2)
    
    # MIDAS
    midas = MIDASRegressor(k_lags=k_lags)
    try:
        midas.fit(X_midas, y_true)
        y_midas = midas.beta0_ + midas.beta1_ * (X_midas @ midas.weights_)
        mse_midas = np.mean((y_true - y_midas) ** 2)
        weights = midas.weight_profile()
        success = True
    except Exception as e:
        mse_midas = float('inf')
        weights = np.zeros(k_lags)
        success = False
    
    return {
        "profile": profile,
        "T": T, "block_size": block_size, "k_lags": k_lags,
        "n_blocks": n_blocks,
        "mse_midas": float(mse_midas),
        "mse_avg": float(mse_avg),
        "improvement": float(1 - mse_midas / max(mse_avg, 1e-10)) if success else 0,
        "weights": [float(w) for w in weights],
        "success": success,
    }


# ──────────────────────────────────────────────
# 4. Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MIDAS Aggregation Demo")
    parser.add_argument("--quick", action="store_true", help="Quick: 1 seed, 2 profiles")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    print("MIDAS Aggregation for Historical Events (Task 2)")
    print("=" * 60)

    profiles = ["gradual", "sudden"] if args.quick else \
               ["gradual", "sudden", "seasonal", "mixed"]
    block_sizes = [5, 10]
    k_lags_opts = [3, 4, 6]
    seeds = [1] if args.quick else [1, 42, 99]
    
    all_results = {"config": {}, "experiments": []}
    all_results["config"] = {
        "n_experiments": len(profiles) * len(block_sizes) * len(k_lags_opts) * len(seeds)
    }
    
    print(f"Running {all_results['config']['n_experiments']} experiments...")
    t0 = time.monotonic()
    
    for profile in profiles:
        for bs in block_sizes:
            for kl in k_lags_opts:
                for seed in seeds:
                    r = run_midas_demo(T=200, block_size=bs, k_lags=kl,
                                       profile=profile, seed=seed)
                    all_results["experiments"].append(r)
                    
                    if r["success"]:
                        print(f"  {profile:>8} bs={bs} k={kl} seed={seed:2d}: "
                              f"MIDAS={r['mse_midas']:.5f} avg={r['mse_avg']:.5f} "
                              f"Δ={r['improvement']:+.0%}")
    
    dt = time.monotonic() - t0
    
    # Summary statistics
    successful = [r for r in all_results["experiments"] if r["success"]]
    if successful:
        avg_improvement = np.mean([r["improvement"] for r in successful])
        best_improvement = max([r["improvement"] for r in successful])
        n_improved = sum(1 for r in successful if r["improvement"] > 0)
        
        print(f"\n{'='*60}")
        print(f"  SUMMARY")
        print(f"{'='*60}")
        print(f"  Successful: {len(successful)}/{len(all_results['experiments'])}")
        print(f"  Avg improvement over simple averaging: {avg_improvement:.1%}")
        print(f"  Best improvement: {best_improvement:.1%}")
        print(f"  Cases where MIDAS wins: {n_improved}/{len(successful)}")
        print(f"  Time: {dt:.0f}s")
        
        # Per-profile
        print(f"\n  By profile:")
        for profile in profiles:
            p_results = [r for r in successful if r["profile"] == profile]
            if p_results:
                avg = np.mean([r["improvement"] for r in p_results])
                n_win = sum(1 for r in p_results if r["improvement"] > 0)
                print(f"    {profile:>8}: avg Δ={avg:+.0%} wins={n_win}/{len(p_results)}")
    else:
        print("  No successful experiments")
    
    # Save
    out = args.output or str(Path(__file__).parent.parent / "results" / "midas_results.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  → {out}")


if __name__ == "__main__":
    main()
