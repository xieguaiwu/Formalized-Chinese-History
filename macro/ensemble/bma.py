"""
Bayesian Model Averaging over macro theory SSMs.

w_i ∝ exp(-WAIC_i / 2) * prior_i, weights updated on rolling windows
(spec §6.2).
"""

from __future__ import annotations

import numpy as np


def bma_weights(waics: dict[str, float], prior: dict[str, float] | None = None
                ) -> dict[str, float]:
    """Compute BMA weights from WAIC scores.

    Args:
        waics: {model_name: waic} (lower is better).
        prior: {model_name: prior_weight} or None for uniform.

    Returns:
        {model_name: weight} summing to 1.
    """
    if prior is None:
        prior = {k: 1.0 for k in waics}
    log_weights = {
        k: -w / 2.0 + np.log(prior.get(k, 1.0)) for k, w in waics.items()
    }
    mx = max(log_weights.values())
    w = {k: np.exp(lw - mx) for k, lw in log_weights.items()}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


def bma_predict(predictions: dict[str, np.ndarray],
                weights: dict[str, float]) -> np.ndarray:
    """Weighted average forecast.

    Args:
        predictions: {model_name: (T,) or (T, H) array}.
        weights: {model_name: weight}.

    Returns:
        Weighted mean array of the same shape as the predictions.
    """
    names = [k for k in predictions if k in weights and weights[k] > 0]
    if not names:
        raise ValueError("No overlapping model/weight names")
    shape = np.shape(predictions[names[0]])
    total = np.zeros(shape)
    wsum = 0.0
    for n in names:
        total += weights[n] * np.asarray(predictions[n])
        wsum += weights[n]
    return total / wsum


def bma_uncertainty(predictions: dict[str, np.ndarray],
                    weights: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Decompose forecast uncertainty.

    Returns (within_model_var, between_model_var):
      within  = sum_i w_i * Var_i          (each model's own variance)
      between = sum_i w_i * (y_i - y_bar)^2 (disagreement across models)
    """
    names = [k for k in predictions if k in weights and weights[k] > 0]
    if not names:
        raise ValueError("No overlapping model/weight names")
    y_bar = bma_predict(predictions, weights)
    within = np.zeros_like(y_bar)
    between = np.zeros_like(y_bar)
    wsum = sum(weights[n] for n in names)
    for n in names:
        y = np.asarray(predictions[n])
        # variance across forecast horizon / time as empirical variance
        var_i = np.var(y, axis=-1) if y.ndim > 1 else np.zeros_like(y)
        within += (weights[n] / wsum) * var_i
        between += (weights[n] / wsum) * (y - y_bar) ** 2
    return within, between
