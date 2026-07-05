#!/usr/bin/env python3
"""
collapse_prediction.py — Predictive Collapse Early Warning System
=================================================================

Survival-analysis-based early warning system that forecasts when a
civilization will experience a collapse (regime-shift / repair event).

Uses theory-derived leading indicators from all 6 structurally distinct
macrohistorical theories (Jin, Turchin, Olson, Khaldun, Acemoglu, Beer)
simulated with each civilization's real historical repair schedule.

Key innovations:
  1. Multi-theory feature extraction — each theory's latent dynamics
     contribute structurally distinct leading indicators.
  2. Leave-One-Civilization-Out (LOCO) cross-validation — tests
     out-of-sample generalizability across 12 civilizations.
  3. Numpy-only implementation — no sklearn, no scipy; runs anywhere.
  4. Theory-ablation comparison — combined model vs per-theory models
     to quantify which theories contribute predictive power.

Output: results/collapse_prediction.json

Usage:
    python3 scripts/collapse_prediction.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── Ensure the package root is on sys.path ──────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fch.model.repair_schedules import get_repair_schedule
from fch.model.theory_dynamics import THEORY_REGISTRY


# ══════════════════════════════════════════════════════════════════════
# Civilization Configuration
# ══════════════════════════════════════════════════════════════════════

CIVILIZATIONS: Dict[str, Dict[str, Any]] = {
    # Original 7 from ralph1_experiments
    "China_YellowRiver": {"start": -2000, "end": 1911},
    "Rome":              {"start":  -753, "end": 1453},
    "Mesopotamia":       {"start": -3000, "end": 1900},
    "Japan":             {"start":  -500, "end": 1868},
    "Mesoamerica":       {"start": -2000, "end": 1521},
    "India_Deccan":      {"start":  -500, "end": 1800},
    "CentralAsia":       {"start":  -500, "end": 1500},
    # New 5 from repair_schedules.py
    "Egypt":             {"start": -3000, "end":  700},
    "Andean":            {"start": -1000, "end": 1600},
    "Persia":            {"start":  -600, "end": 1600},
    "SoutheastAsia":     {"start":     0, "end": 1500},
    "Europe":            {"start":  -800, "end": 1850},
}

TIME_STEP: int = 25  # years per model step


# ══════════════════════════════════════════════════════════════════════
# Feature Extraction
# ══════════════════════════════════════════════════════════════════════


def extract_features(
    Z_jin: np.ndarray,
    Z_turchin: np.ndarray,
    Z_olson: np.ndarray,
    Z_khaldun: np.ndarray,
    Z_acemoglu: np.ndarray,
    Z_beer: np.ndarray,
    t: int,
    repair_schedule: np.ndarray,
) -> Dict[str, float]:
    """Extract theory-derived leading indicators at time *t*.

    Each ``Z_*`` is the latent trajectory from that theory's simulation
    (shape ``(dim, T)``).  Returns a flat feature vector combining
    indicators from all 6 theories.

    Args:
        Z_jin: Jin trajectory (4, T) — [I, D_pol, D_econ, Ideo]
        Z_turchin: Turchin trajectory (3, T) — [Elite, Population, Fiscal]
        Z_olson: Olson trajectory (2, T) — [Groups, Efficiency]
        Z_khaldun: Khaldun trajectory (2, T) — [Asabiyya, Luxury]
        Z_acemoglu: Acemoglu trajectory (2, T) — [Quality, Extractive]
        Z_beer: Beer trajectory (2, T) — [Deviation, Feedback]
        t: Time index.
        repair_schedule: Binary array of shape (T,).

    Returns:
        Dict mapping feature name → value.
    """
    eps = 1e-6
    features: Dict[str, float] = {}

    # ── Jin (4D: I, D_pol, D_econ, Ideo) ──
    I, D_pol, D_econ, Ideo = (
        float(Z_jin[0, t]),
        float(Z_jin[1, t]),
        float(Z_jin[2, t]),
        float(Z_jin[3, t]),
    )
    features["jin_integration"] = I
    features["jin_d_pol"] = D_pol
    features["jin_d_econ"] = D_econ
    features["jin_ideology"] = Ideo
    features["jin_brittleness"] = (D_pol + D_econ) / (I + eps)
    features["jin_ideology_gap"] = 1.0 - Ideo

    # ── Turchin (3D: Elite, Population, Fiscal) ──
    E, Pop, Fisc = (
        float(Z_turchin[0, t]),
        float(Z_turchin[1, t]),
        float(Z_turchin[2, t]),
    )
    features["turchin_elite"] = E
    features["turchin_population"] = Pop
    features["turchin_fiscal"] = Fisc
    features["turchin_elite_pressure"] = E / (Fisc + eps)
    features["turchin_pop_burden"] = E / (Pop + eps)

    # ── Olson (2D: Groups, Efficiency) ──
    G, Eff = float(Z_olson[0, t]), float(Z_olson[1, t])
    features["olson_groups"] = G
    features["olson_efficiency"] = Eff
    features["olson_sclerosis"] = G / (Eff + eps)

    # ── Khaldun (2D: Asabiyya, Luxury) ──
    A, L = float(Z_khaldun[0, t]), float(Z_khaldun[1, t])
    features["khaldun_asabiyya"] = A
    features["khaldun_luxury"] = L
    features["khaldun_decadence"] = L / (A + eps)

    # ── Acemoglu (2D: Quality, Extractive) ──
    Q, Ex = float(Z_acemoglu[0, t]), float(Z_acemoglu[1, t])
    features["acemoglu_quality"] = Q
    features["acemoglu_extractive"] = Ex
    features["acemoglu_extraction_pressure"] = Ex / (Q + eps)

    # ── Beer (2D: Deviation, Feedback) ──
    S, N = float(Z_beer[0, t]), float(Z_beer[1, t])
    features["beer_deviation"] = S
    features["beer_feedback"] = N
    features["beer_control_gap"] = abs(S - 0.5) - N  # positive when
    # deviation exceeds feedback capacity
    features["beer_instability"] = S / (N + eps)

    # ── Cross-theory composite indicators ──
    # Fragility: combines brittleness (jin), elite pressure (turchin),
    # sclerotic decay (olson)
    features["fragility_composite"] = (
        0.35 * features["jin_brittleness"]
        + 0.30 * features["turchin_elite_pressure"]
        + 0.20 * features["olson_sclerosis"]
        + 0.15 * features["khaldun_decadence"]
    )

    # Resilience: combines ideology (jin), asabiyya (khaldun),
    # institutional quality (acemoglu), feedback (beer)
    features["resilience_composite"] = (
        0.25 * Ideo
        + 0.25 * A
        + 0.25 * Q
        + 0.25 * N
    )

    # ── Rate-of-change features (Δ over last 5 steps) ──
    if t >= 5:
        I5 = float(Z_jin[0, t - 5])
        Dp5 = float(Z_jin[1, t - 5])
        De5 = float(Z_jin[2, t - 5])
        Id5 = float(Z_jin[3, t - 5])
        brittleness5 = (Dp5 + De5) / (I5 + eps)
        features["jin_brittleness_rate"] = features["jin_brittleness"] - brittleness5
        features["jin_integration_rate"] = I - I5
        features["jin_ideology_rate"] = Ideo - Id5

        E5 = float(Z_turchin[0, t - 5])
        Pop5 = float(Z_turchin[1, t - 5])
        Fisc5 = float(Z_turchin[2, t - 5])
        elite_pressure5 = E5 / (Fisc5 + eps)
        features["turchin_elite_rate"] = E - E5
        features["turchin_pop_rate"] = Pop - Pop5
        features["turchin_elite_pressure_rate"] = (
            features["turchin_elite_pressure"] - elite_pressure5
        )

        G5 = float(Z_olson[0, t - 5])
        Eff5 = float(Z_olson[1, t - 5])
        features["olson_group_rate"] = G - G5
        features["olson_efficiency_rate"] = Eff - Eff5

        A5 = float(Z_khaldun[0, t - 5])
        L5 = float(Z_khaldun[1, t - 5])
        features["khaldun_asabiyya_rate"] = A - A5
        features["khaldun_luxury_rate"] = L - L5

        Q5 = float(Z_acemoglu[0, t - 5])
        Ex5 = float(Z_acemoglu[1, t - 5])
        features["acemoglu_quality_rate"] = Q - Q5
        features["acemoglu_extractive_rate"] = Ex - Ex5

        S5 = float(Z_beer[0, t - 5])
        N5 = float(Z_beer[1, t - 5])
        features["beer_deviation_rate"] = S - S5
        features["beer_feedback_rate"] = N - N5
    else:
        # For early time steps, set rate features to 0
        for key in [
            "jin_brittleness_rate", "jin_integration_rate", "jin_ideology_rate",
            "turchin_elite_rate", "turchin_pop_rate", "turchin_elite_pressure_rate",
            "olson_group_rate", "olson_efficiency_rate",
            "khaldun_asabiyya_rate", "khaldun_luxury_rate",
            "acemoglu_quality_rate", "acemoglu_extractive_rate",
            "beer_deviation_rate", "beer_feedback_rate",
        ]:
            features[key] = 0.0

    # ── Repair-history features ──
    # Count steps since last repair event (Olson's peace duration)
    steps_since_repair = 0
    for prev in range(t, -1, -1):
        if repair_schedule[prev] > 0.5:
            break
        steps_since_repair += 1
    features["years_since_repair"] = float(steps_since_repair)
    features["recent_repair"] = 1.0 if steps_since_repair <= 5 else 0.0
    features["long_peace"] = 1.0 if steps_since_repair > 20 else 0.0

    return features


def build_feature_matrix(
    trajectories: Dict[str, np.ndarray],
    repair_schedule: np.ndarray,
    T: int,
) -> Tuple[np.ndarray, List[str]]:
    """Build a design matrix X of shape (T, D) from trajectories.

    Extracts features at every time step.  The feature names are
    derived from the first valid extraction.

    Args:
        trajectories: Dict mapping theory_name → latent trajectory.
        repair_schedule: Binary repair array of length T.
        T: Number of time steps.

    Returns:
        (X, feature_names) where X has shape (T, D) and feature_names
        has length D.
    """
    feature_names: Optional[List[str]] = None
    rows: List[List[float]] = []

    for t in range(T):
        feats = extract_features(
            Z_jin=trajectories["jin"],
            Z_turchin=trajectories["turchin"],
            Z_olson=trajectories["olson"],
            Z_khaldun=trajectories["khaldun"],
            Z_acemoglu=trajectories["acemoglu"],
            Z_beer=trajectories["beer"],
            t=t,
            repair_schedule=repair_schedule,
        )
        if feature_names is None:
            feature_names = list(feats.keys())
        row = [feats[name] for name in feature_names]  # type: ignore[union-attr]
        rows.append(row)

    X = np.array(rows, dtype=np.float64)
    assert feature_names is not None
    return X, feature_names


# ══════════════════════════════════════════════════════════════════════
# Collapse Label Definition
# ══════════════════════════════════════════════════════════════════════


def define_collapse_labels(
    repair_schedule: np.ndarray,
    horizon: int = 10,
) -> np.ndarray:
    """Label each time step by whether a collapse occurs within ``horizon``.

    A "collapse" is defined as any repair event (repair_schedule[t] > 0.5)
    occurring within the forward window ``[t+1, t+horizon]``.

    The last ``horizon`` time steps are excluded from training because
    we cannot observe the full forward window.

    Args:
        repair_schedule: Binary array of shape (T,) — 1.0 at repair events.
        horizon: Forward-looking window size (in model steps, 25yr each).

    Returns:
        labels: int array of shape (T,) — 1 if collapse imminent, 0 otherwise,
            -1 for censored tail (insufficient future horizon).
    """
    T = len(repair_schedule)
    labels = -np.ones(T, dtype=np.int32)

    for t in range(T):
        end = min(t + horizon + 1, T)
        future_window = repair_schedule[t + 1 : end]
        if len(future_window) < horizon:
            # Insufficient future data — censored, skip
            continue
        labels[t] = 1 if np.any(future_window > 0.5) else 0

    return labels


def define_survival_labels(
    repair_schedule: np.ndarray,
    horizon: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Define survival-analysis style labels.

    Args:
        repair_schedule: Binary array of shape (T,).
        horizon: Maximum follow-up window.

    Returns:
        time_to_event: int array of shape (T,) — steps until next
            repair event (clamped to horizon for censored).
        event_indicator: int array of shape (T,) — 1 if event observed
            within horizon, 0 if censored.
    """
    T = len(repair_schedule)
    time_to_event = np.full(T, horizon, dtype=np.int32)
    event_indicator = np.zeros(T, dtype=np.int32)

    for t in range(T):
        found = False
        for dt in range(1, min(horizon + 1, T - t)):
            if repair_schedule[t + dt] > 0.5:
                time_to_event[t] = dt
                event_indicator[t] = 1
                found = True
                break
        if not found and (t + horizon < T):
            # Censored — survived full horizon without event
            time_to_event[t] = horizon
            event_indicator[t] = 0

    return time_to_event, event_indicator


# ══════════════════════════════════════════════════════════════════════
# Logistic Regression (from scratch)
# ══════════════════════════════════════════════════════════════════════


class LogisticRegression:
    """Binary logistic regression with L2 regularization.

    Implemented from scratch with numpy — no sklearn dependency.
    Uses gradient descent with standardized features.

    Args:
        lr: Learning rate.
        n_iter: Number of gradient descent iterations.
        l2: L2 regularization strength (0 = no regularization).
        tol: Convergence tolerance (stop if loss change < tol).
        verbose: If True, print loss during training.
    """

    def __init__(
        self,
        lr: float = 0.01,
        n_iter: int = 1000,
        l2: float = 0.01,
        tol: float = 1e-6,
        verbose: bool = False,
    ) -> None:
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.tol = tol
        self.verbose = verbose
        self.w: np.ndarray = np.array([])
        self.b: float = 0.0
        self.mean_: np.ndarray = np.array([])
        self.std_: np.ndarray = np.array([])
        self._fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """Fit logistic regression model.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Binary labels of shape (n_samples,).

        Returns:
            self.
        """
        y = np.asarray(y, dtype=np.float64)
        if np.unique(y).size < 2:
            # Degenerate case: all same label
            self.w = np.zeros(X.shape[1], dtype=np.float64)
            self.b = np.log(np.mean(y) / (1.0 - np.mean(y) + 1e-8)) if np.mean(y) > 0 else -10.0
            self.mean_ = X.mean(axis=0)
            self.std_ = X.std(axis=0) + 1e-8
            self._fitted = True
            return self

        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        Xs = (X - self.mean_) / self.std_

        n, d = Xs.shape
        self.w = np.zeros(d, dtype=np.float64)
        self.b = 0.0
        prev_loss = float("inf")

        for i in range(self.n_iter):
            z = Xs @ self.w + self.b
            # Numerically stable sigmoid
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))

            # Gradients with L2
            grad_w = Xs.T @ (p - y) / n + self.l2 * self.w
            grad_b = np.mean(p - y)

            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b

            # Convergence check every 100 iterations
            if i % 100 == 0 and i > 0:
                loss = self._loss(Xs, y, p)
                if abs(prev_loss - loss) < self.tol:
                    if self.verbose:
                        print(f"  Converged at iter {i}, loss={loss:.6f}")
                    break
                prev_loss = loss

        self._fitted = True
        return self

    def _loss(self, Xs: np.ndarray, y: np.ndarray, p: np.ndarray) -> float:
        """Compute binary cross-entropy loss with L2 penalty."""
        eps = 1e-12
        n = Xs.shape[0]
        ce = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        reg = 0.5 * self.l2 * np.sum(self.w**2)
        return float(ce + reg)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of class 1 (collapse imminent).

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Probability array of shape (n_samples,).
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        Xs = (X - self.mean_) / self.std_
        z = Xs @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary class labels."""
        return (self.predict_proba(X) >= threshold).astype(np.int32)


class LogisticRegressionTheory:
    """Logistic regression limited to features from a single theory."""

    def __init__(self, theory_name: str, **kwargs: Any) -> None:
        self.theory_name = theory_name
        self.kwargs = kwargs
        self.model = LogisticRegression(**kwargs)
        self.feature_mask: List[int] = []

    def fit(
        self, X: np.ndarray, y: np.ndarray, feature_names: List[str]
    ) -> "LogisticRegressionTheory":
        """Fit using only features for this theory."""
        self.feature_mask = [
            i for i, name in enumerate(feature_names)
            if name.startswith(self.theory_name)
        ]
        if not self.feature_mask:
            # Fallback: use first 5 features
            self.feature_mask = list(range(min(5, X.shape[1])))
        X_sub = X[:, self.feature_mask]
        self.model.fit(X_sub, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X[:, self.feature_mask])


# ══════════════════════════════════════════════════════════════════════
# Concordance Index (Harrell's C-index, from scratch)
# ══════════════════════════════════════════════════════════════════════


def concordance_index(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Compute Harrell's concordance index (C-index).

    C-index = P(predicted risk is higher for the case that collapses sooner).
    For each comparable pair (i, j) where:
      - i has an event (collapse) before j's observation time
      - OR both have events and i collapses first

    Args:
        y_true: Array of shape (n_samples, 2) with columns
                [time_to_event, event_indicator].
        y_pred: Predicted risk scores of shape (n_samples,).

    Returns:
        C-index between 0.0 and 1.0 (0.5 = random).
    """
    if isinstance(y_true, np.ndarray) and y_true.ndim == 1:
        # Fallback: treat as binary classification and compute AUC-style C
        return _binary_c_index(y_true, y_pred)

    time_arr = np.asarray(y_true[:, 0], dtype=np.float64)
    event_arr = np.asarray(y_true[:, 1], dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    n = len(time_arr)
    if n < 2:
        return 0.5

    concordant = 0
    comparable = 0

    for i in range(n):
        if event_arr[i] < 0.5:
            # Censored subject — can only be compared to events
            # that occur before its censoring time
            for j in range(n):
                if i == j:
                    continue
                if event_arr[j] > 0.5 and time_arr[j] < time_arr[i]:
                    comparable += 1
                    if pred_arr[j] > pred_arr[i]:
                        concordant += 1
                    elif abs(pred_arr[j] - pred_arr[i]) < 1e-10:
                        concordant += 0.5
        else:
            # Subject with event
            for j in range(n):
                if i == j:
                    continue
                if event_arr[j] > 0.5:
                    # Both have events — compare times
                    if time_arr[i] < time_arr[j]:
                        comparable += 1
                        if pred_arr[i] > pred_arr[j]:
                            concordant += 1
                        elif abs(pred_arr[i] - pred_arr[j]) < 1e-10:
                            concordant += 0.5
                elif time_arr[j] > time_arr[i]:
                    # j is censored after i's event
                    comparable += 1
                    if pred_arr[i] > pred_arr[j]:
                        concordant += 1
                    elif abs(pred_arr[i] - pred_arr[j]) < 1e-10:
                        concordant += 0.5

    if comparable == 0:
        return 0.5
    return concordant / comparable


def _binary_c_index(y_binary: np.ndarray, y_pred: np.ndarray) -> float:
    """C-index for binary classification (equivalent to AUC).

    For each pair of one positive and one negative sample, check if the
    prediction ranks them correctly.
    """
    pos_mask = y_binary > 0.5
    neg_mask = ~pos_mask
    pos_pred = y_pred[pos_mask]
    neg_pred = y_pred[neg_mask]

    n_pos = len(pos_pred)
    n_neg = len(neg_pred)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    concordant = 0
    for pp in pos_pred:
        for np_ in neg_pred:
            if pp > np_:
                concordant += 1
            elif abs(pp - np_) < 1e-10:
                concordant += 0.5
    return concordant / (n_pos * n_neg)


def brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Brier score (mean squared error of probabilistic predictions).

    Args:
        y_true: Binary labels (0/1).
        y_pred: Predicted probabilities.

    Returns:
        Brier score between 0.0 (perfect) and 1.0 (worst).
    """
    return float(np.mean((y_pred - y_true) ** 2))


# ══════════════════════════════════════════════════════════════════════
# Simulation Helpers
# ══════════════════════════════════════════════════════════════════════


def simulate_all_theories(
    T: int,
    repair_schedule: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Run all 6 theory simulations for a civilization.

    Args:
        T: Number of time steps.
        repair_schedule: Binary repair array of length T.

    Returns:
        Dict mapping theory_name → latent trajectory (dim, T).
    """
    trajectories: Dict[str, np.ndarray] = {}

    for theory_name, theory_info in THEORY_REGISTRY.items():
        sim_fn = theory_info["sim"]
        params = theory_info["params"]
        Z = sim_fn(T, repair_schedule=repair_schedule, **params)
        trajectories[theory_name] = Z

    return trajectories


def prepare_civilization_data(
    civ_name: str,
    cfg: Dict[str, Any],
    time_step: int,
    horizon: int,
    noise_std: float = 0.0,
) -> Dict[str, Any]:
    """Prepare features and labels for one civilization.

    Returns a dict with X, y_binary, survival_info, feature_names,
    and metadata.
    """
    start, end = cfg["start"], cfg["end"]
    time_grid = list(range(start, end + 1, time_step))
    T = len(time_grid)

    # Get real repair schedule
    repair_schedule = get_repair_schedule(civ_name, T, time_grid)
    n_events = int(repair_schedule.sum())

    # Simulate all 6 theories with this civilization's repair schedule
    trajectories = simulate_all_theories(T, repair_schedule)

    # Extract features
    X, feature_names = build_feature_matrix(trajectories, repair_schedule, T)

    # Add noise if requested
    if noise_std > 0:
        rng = np.random.default_rng(abs(hash(civ_name)) % 2**31)
        X = X + rng.normal(0, noise_std, X.shape)

    # Sanity check: clip extreme values
    X = np.clip(X, -100.0, 100.0)

    # Define labels
    y_binary = define_collapse_labels(repair_schedule, horizon=horizon)
    surv_time, surv_event = define_survival_labels(repair_schedule, horizon=horizon)

    return {
        "X": X,
        "y_binary": y_binary,
        "surv_time": surv_time,
        "surv_event": surv_event,
        "feature_names": feature_names,
        "T": T,
        "n_events": n_events,
        "time_grid": time_grid,
        "repair_schedule": repair_schedule,
        "trajectories": trajectories,
    }


# ══════════════════════════════════════════════════════════════════════
# Feature Importance via Permutation
# ══════════════════════════════════════════════════════════════════════


def permutation_importance(
    model: LogisticRegression,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 10,
) -> Dict[str, float]:
    """Compute permutation-based feature importance.

    Importance = drop in C-index when feature is randomly shuffled.

    Args:
        model: Fitted LogisticRegression model.
        X: Feature matrix.
        y: Binary labels.
        feature_names: Names of features.
        n_repeats: Number of shuffle repetitions.

    Returns:
        Dict mapping feature name → mean importance score.
    """
    baseline_pred = model.predict_proba(X)
    baseline_c = _binary_c_index(y, baseline_pred)

    importances: Dict[str, float] = {}
    rng = np.random.default_rng(42)

    for idx, name in enumerate(feature_names):
        scores = []
        col = X[:, idx].copy()
        for _ in range(n_repeats):
            X_shuffled = X.copy()
            rng.shuffle(X_shuffled[:, idx])
            pred_shuf = model.predict_proba(X_shuffled)
            c_shuf = _binary_c_index(y, pred_shuf)
            scores.append(baseline_c - c_shuf)
        # Restore original column
        X[:, idx] = col
        importances[name] = float(np.mean(scores))

    return importances


# ══════════════════════════════════════════════════════════════════════
# LOCO Cross-Validation
# ══════════════════════════════════════════════════════════════════════


def run_loco_evaluation(
    civilizations: Dict[str, Dict[str, Any]],
    horizon: int = 10,
    noise_std: float = 0.02,
    time_step: int = 25,
) -> Dict[str, Any]:
    """Leave-One-Civilization-Out cross-validation.

    For each civilization, train on all others, predict on the held-out one.
    Compares combined model vs per-theory models vs random baseline.

    Args:
        civilizations: Dict of civ_name → {start, end}.
        horizon: Forward-looking window (steps).
        noise_std: Observation noise standard deviation.
        time_step: Years per model step.

    Returns:
        Dict with loco results for all models.
    """
    print(f"\n{'='*70}")
    print(f"  LOCO Cross-Validation")
    print(f"  Horizon = {horizon} steps ({horizon * time_step} years)")
    print(f"  Noise = {noise_std}")
    print(f"{'='*70}\n")

    civ_names = list(civilizations.keys())
    n_civs = len(civ_names)

    # Prepare data for all civilizations
    all_data: Dict[str, Dict[str, Any]] = {}
    for civ_name in civ_names:
        print(f"  Preparing {civ_name}...")
        all_data[civ_name] = prepare_civilization_data(
            civ_name, civilizations[civ_name],
            time_step=time_step, horizon=horizon, noise_std=noise_std,
        )
        print(f"    T={all_data[civ_name]['T']}, events={all_data[civ_name]['n_events']}")

    # Initialize results storage
    model_names = ["combined"] + list(THEORY_REGISTRY.keys()) + ["random"]
    per_civ_results: Dict[str, Dict[str, Any]] = {m: {} for m in model_names}
    all_c_indices: Dict[str, List[float]] = {m: [] for m in model_names}
    all_brier: Dict[str, List[float]] = {m: [] for m in model_names}

    # Feature importance accumulator
    feature_importance_accum: Dict[str, List[float]] = {}

    for holdout_idx, holdout_name in enumerate(civ_names):
        print(f"\n  ── LOCO fold {holdout_idx + 1}/{n_civs}: hold-out = {holdout_name} ──")

        # ── Build training set from all other civilizations ──
        X_train_list: List[np.ndarray] = []
        y_train_list: List[np.ndarray] = []
        feature_names: Optional[List[str]] = None

        for train_name in civ_names:
            if train_name == holdout_name:
                continue
            data = all_data[train_name]
            yb = data["y_binary"]
            # Only use non-censored samples
            mask = yb >= 0
            if feature_names is None:
                feature_names = data["feature_names"]
            X_train_list.append(data["X"][mask])
            y_train_list.append(yb[mask])

        X_train = np.vstack(X_train_list)
        y_train = np.hstack(y_train_list)
        assert feature_names is not None

        # ── Hold-out data ──
        holdout_data = all_data[holdout_name]
        X_test = holdout_data["X"]
        y_test_bin = holdout_data["y_binary"]
        surv_time = holdout_data["surv_time"]
        surv_event = holdout_data["surv_event"]

        # Only evaluate on non-censored test samples
        test_mask = y_test_bin >= 0
        X_test_valid = X_test[test_mask]
        y_test_valid = y_test_bin[test_mask]

        if len(y_test_valid) < 2 or len(np.unique(y_test_valid)) < 2:
            print(f"    ⚠ Skipping {holdout_name}: insufficient valid test samples")
            continue

        survival_info = np.column_stack([
            surv_time[test_mask],
            surv_event[test_mask],
        ])
        survival_binary = np.column_stack([
            surv_time[test_mask],
            surv_event[test_mask],
        ])

        # ── Combined model (all theories) ──
        lr_combined = LogisticRegression(lr=0.01, n_iter=2000, l2=0.01, verbose=False)
        lr_combined.fit(X_train, y_train)
        proba_combined = lr_combined.predict_proba(X_test_valid)
        c_combined = concordance_index(survival_info, proba_combined)
        b_combined = brier_score(y_test_valid, proba_combined)

        all_c_indices["combined"].append(c_combined)
        all_brier["combined"].append(b_combined)
        per_civ_results["combined"][holdout_name] = {
            "c_index": round(c_combined, 4),
            "brier": round(b_combined, 4),
        }
        print(f"    combined: C-index={c_combined:.4f}, Brier={b_combined:.4f}")

        # ── Feature importance (from combined model, first fold only) ──
        if not feature_importance_accum and len(y_train) >= 10:
            importances = permutation_importance(
                lr_combined, X_train, y_train, feature_names, n_repeats=5
            )
            for feat, imp in importances.items():
                feature_importance_accum.setdefault(feat, []).append(imp)

        # ── Per-theory models ──
        for theory_name in THEORY_REGISTRY.keys():
            lr_th = LogisticRegressionTheory(theory_name, lr=0.01, n_iter=2000, l2=0.01)
            try:
                lr_th.fit(X_train, y_train, feature_names)
                proba_th = lr_th.predict_proba(X_test_valid)
            except Exception:
                proba_th = np.full(len(y_test_valid), np.mean(y_train))

            c_th = concordance_index(survival_info, proba_th)
            b_th = brier_score(y_test_valid, proba_th)

            all_c_indices[theory_name].append(c_th)
            all_brier[theory_name].append(b_th)
            per_civ_results[theory_name][holdout_name] = {
                "c_index": round(c_th, 4),
                "brier": round(b_th, 4),
            }
            print(f"    {theory_name:>10s}: C-index={c_th:.4f}, Brier={b_th:.4f}")

        # ── Random baseline ──
        rng = np.random.default_rng(42 + holdout_idx)
        proba_random = rng.uniform(0, 1, len(y_test_valid))
        c_random = concordance_index(survival_info, proba_random)
        b_random = brier_score(y_test_valid, proba_random)

        all_c_indices["random"].append(c_random)
        all_brier["random"].append(b_random)
        per_civ_results["random"][holdout_name] = {
            "c_index": round(c_random, 4),
            "brier": round(b_random, 4),
        }
        print(f"    random:    C-index={c_random:.4f}, Brier={b_random:.4f}")

    # ── Aggregate feature importance ──
    feature_importance_agg: Dict[str, float] = {}
    for feat, vals in feature_importance_accum.items():
        feature_importance_agg[feat] = round(float(np.mean(vals)), 6)

    # Sort by importance
    feature_importance_sorted = dict(
        sorted(feature_importance_agg.items(), key=lambda x: x[1], reverse=True)
    )

    # ── Aggregate results ──
    loco_c_index: Dict[str, float] = {}
    loco_brier: Dict[str, float] = {}
    for model_name in model_names:
        vals = all_c_indices[model_name]
        loco_c_index[model_name] = round(float(np.mean(vals)) if vals else 0.5, 4)
        vals_b = all_brier[model_name]
        loco_brier[model_name] = round(float(np.mean(vals_b)) if vals_b else 0.5, 4)

    return {
        "loco_c_index": loco_c_index,
        "loco_brier": loco_brier,
        "per_civilization": {
            name: {
                "T": all_data[name]["T"],
                "n_events": all_data[name]["n_events"],
                "time_span": f"{civilizations[name]['start']}–{civilizations[name]['end']}",
                "models": {
                    model: per_civ_results[model].get(name, {})
                    for model in model_names
                },
            }
            for name in civ_names
        },
        "feature_importance": feature_importance_sorted,
        "all_c_indices": {k: [round(v, 4) for v in vals] for k, vals in all_c_indices.items()},
        "all_brier": {k: [round(v, 4) for v in vals] for k, vals in all_brier.items()},
    }


# ══════════════════════════════════════════════════════════════════════
# Calibration Analysis
# ══════════════════════════════════════════════════════════════════════


def compute_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute calibration curve (reliability diagram data).

    Args:
        y_true: Binary labels.
        y_pred: Predicted probabilities.
        n_bins: Number of bins.

    Returns:
        Dict with bin_centers, observed_frequencies, counts per bin.
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    observed = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int32)

    for i in range(n_bins):
        mask = (y_pred >= bins[i]) & (y_pred < bins[i + 1])
        counts[i] = mask.sum()
        if counts[i] > 0:
            observed[i] = y_true[mask].mean()

    return {
        "bin_centers": [round(float(c), 4) for c in bin_centers],
        "observed_frequencies": [round(float(o), 4) for o in observed],
        "bin_counts": [int(c) for c in counts],
        "ece": float(
            np.average(np.abs(observed - bin_centers), weights=counts / max(counts.sum(), 1))
        ) if counts.sum() > 0 else 0.0,
    }


# ══════════════════════════════════════════════════════════════════════
# Main Pipeline
# ══════════════════════════════════════════════════════════════════════


def main() -> None:
    t_start = time.monotonic()

    print("=" * 70)
    print("  Collapse Prediction — Early Warning System")
    print("  Formalized Chinese History Project")
    print("=" * 70)
    print(f"\n  Civilizations: {len(CIVILIZATIONS)}")
    print(f"  Theories: {len(THEORY_REGISTRY)}")
    print(f"  Time step: {TIME_STEP} years")

    config = {
        "horizon": 10,
        "noise": 0.02,
        "time_step": TIME_STEP,
        "n_civilizations": len(CIVILIZATIONS),
    }

    # ── Run LOCO evaluation ──
    loco_results = run_loco_evaluation(
        civilizations=CIVILIZATIONS,
        horizon=config["horizon"],
        noise_std=config["noise"],
        time_step=TIME_STEP,
    )

    # ── Calibration analysis (pooled across all civilizations) ──
    print(f"\n{'='*70}")
    print("  Calibration Analysis (pooled predictions)")
    print(f"{'='*70}")

    # Collect pooled predictions from LOCO for the combined model
    all_y_true: List[np.ndarray] = []
    all_y_pred: List[np.ndarray] = []
    feature_names: Optional[List[str]] = None

    civ_names = list(CIVILIZATIONS.keys())
    for holdout_idx, holdout_name in enumerate(civ_names):
        # Build training set from all others (same as LOCO)
        X_train_list = []
        y_train_list = []
        for train_name in civ_names:
            if train_name == holdout_name:
                continue
            data = prepare_civilization_data(
                train_name, CIVILIZATIONS[train_name],
                time_step=TIME_STEP, horizon=config["horizon"],
                noise_std=config["noise"],
            )
            yb = data["y_binary"]
            mask = yb >= 0
            if feature_names is None:
                feature_names = data["feature_names"]
            X_train_list.append(data["X"][mask])
            y_train_list.append(yb[mask])

        X_train = np.vstack(X_train_list)
        y_train = np.hstack(y_train_list)

        # Hold-out
        holdout_data = prepare_civilization_data(
            holdout_name, CIVILIZATIONS[holdout_name],
            time_step=TIME_STEP, horizon=config["horizon"],
            noise_std=config["noise"],
        )
        X_test = holdout_data["X"]
        y_test_bin = holdout_data["y_binary"]
        test_mask = y_test_bin >= 0

        if test_mask.sum() < 2 or len(np.unique(y_test_bin[test_mask])) < 2:
            continue

        lr = LogisticRegression(lr=0.01, n_iter=2000, l2=0.01)
        lr.fit(X_train, y_train)
        proba = lr.predict_proba(X_test[test_mask])

        all_y_true.append(y_test_bin[test_mask])
        all_y_pred.append(proba)

    if all_y_true:
        y_true_pooled = np.hstack(all_y_true)
        y_pred_pooled = np.hstack(all_y_pred)
        calibration = compute_calibration(y_true_pooled, y_pred_pooled)
        print(f"  ECE (Expected Calibration Error): {calibration['ece']:.4f}")
        print(f"  Base rate (P(collapse)): {y_true_pooled.mean():.4f}")
        print(f"  Mean predicted probability: {y_pred_pooled.mean():.4f}")
    else:
        calibration = {}

    # ── Assemble final output ──
    # ── Add per-civilization event count to per_civilization ──
    # Already in loco_results["per_civilization"]

    output = {
        "experiment": "collapse_prediction",
        "config": config,
        "results": {
            "loco_c_index": loco_results["loco_c_index"],
            "loco_brier": loco_results["loco_brier"],
            "feature_importance": loco_results["feature_importance"],
            "per_civilization": loco_results["per_civilization"],
            "calibration": calibration,
            "raw": {
                "c_index_per_fold": loco_results["all_c_indices"],
                "brier_per_fold": loco_results["all_brier"],
            },
        },
        "runtime_seconds": round(time.monotonic() - t_start, 2),
    }

    # ── Save ──
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "collapse_prediction.json"

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # ── Summary ──
    elapsed = time.monotonic() - t_start
    print(f"\n{'='*70}")
    print("  RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"\n  C-index (higher = better, 0.5 = random):")
    for model, ci in loco_results["loco_c_index"].items():
        marker = " ★" if model == "combined" else ""
        print(f"    {model:>15s}: {ci:.4f}{marker}")

    print(f"\n  Brier score (lower = better, 0.25 = constant 0.5):")
    for model, bs in loco_results["loco_brier"].items():
        print(f"    {model:>15s}: {bs:.4f}")

    if loco_results["feature_importance"]:
        print(f"\n  Top-10 most important features:")
        top10 = list(loco_results["feature_importance"].items())[:10]
        for name, imp in top10:
            print(f"    {name:<35s}: {imp:.6f}")

    print(f"\n  Output: {out_path}")
    print(f"  Runtime: {elapsed:.1f}s")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
