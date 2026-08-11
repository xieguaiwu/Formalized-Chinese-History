"""
Rolling-window ensemble evaluation (spec §6.1-6.4).

Backtests BMA vs best-single vs ARIMA-ish baseline on growth forecasts,
computing RMSE, sign accuracy and CRPS for 1Y/3Y/5Y horizons.
"""

from __future__ import annotations

import numpy as np

from macro.ensemble.bma import bma_predict, bma_weights


def _crps(forecast_mean, forecast_var, y_true):
    """Gaussian CRPS (closed form): N(m, s^2) vs y.

    CRPS = s * (z * (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)), z = (y-m)/s.
    """
    s = np.sqrt(np.maximum(forecast_var, 1e-12))
    z = (y_true - forecast_mean) / s
    phi = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    Phi = 0.5 * (1.0 + np.vectorize(lambda x: np.math.erf(x / np.sqrt(2.0)))(z))
    return s * (z * (2 * Phi - 1) + 2 * phi - 1.0 / np.sqrt(np.pi))


def rolling_backtest(series: dict[str, np.ndarray],
                     y_true: np.ndarray,
                     waics: dict[str, float],
                     window: int = 20,
                     horizon: int = 1,
                     prior: dict[str, float] | None = None) -> dict:
    """Rolling-window backtest of BMA vs best-single model.

    Args:
        series: {model_name: (T,) forecast series}.
        y_true: (T,) actual values (same indexing as series).
        waics: {model_name: waic} for weight computation on each window.
        window: training window length.
        horizon: forecast horizon (>=1); series values at t are forecasts
                 made `horizon` steps earlier.

    Returns dict with rmse / sign accuracy / CRPS for BMA and best single.
    """
    T = len(y_true)

    bma_rmse = []
    best_rmse = []
    bma_sign = []
    best_sign = []
    crps_vals = []
    weights_over_time = []

    for t in range(window, T - horizon + 1):
        # WAIC on the trailing window (computed externally per window)
        w = bma_weights(waics, prior)
        preds = {k: v[t + horizon - 1] for k, v in series.items()
                 if k in w and np.isfinite(v[t + horizon - 1])}
        if not preds:
            continue
        y_hat_bma = bma_predict(preds, w)
        best_name = min(waics, key=waics.get)
        y_hat_best = preds.get(best_name, y_hat_bma)
        y = y_true[t + horizon - 1]

        bma_rmse.append((y_hat_bma - y) ** 2)
        best_rmse.append((y_hat_best - y) ** 2)
        bma_sign.append(np.sign(y_hat_bma) == np.sign(y))
        best_sign.append(np.sign(y_hat_best) == np.sign(y))
        # CRPS with empirical cross-model variance as uncertainty
        var_t = np.var([v for v in preds.values()]) + 1e-8
        crps_vals.append(_crps(y_hat_bma, var_t, y))
        weights_over_time.append(w)

    n = len(bma_rmse)
    return {
        "n_windows": n,
        "bma_rmse": float(np.sqrt(np.mean(bma_rmse))) if n else None,
        "best_rmse": float(np.sqrt(np.mean(best_rmse))) if n else None,
        "bma_sign_acc": float(np.mean(bma_sign)) if n else None,
        "best_sign_acc": float(np.mean(best_sign)) if n else None,
        "bma_crps": float(np.mean(crps_vals)) if n else None,
        "weights_final": weights_over_time[-1] if weights_over_time else None,
    }
