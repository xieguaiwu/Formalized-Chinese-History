"""
Theory-disagreement early-warning detector (spec §6.3).

When models disagree by more than 2 sigma of average uncertainty, flag
"high theory disagreement" — structural uncertainty is large and the
divergence identifies exactly which theoretical assumptions matter.
"""

from __future__ import annotations

import numpy as np


def disagreement_signal(predictions: dict[str, np.ndarray],
                        threshold_sigma: float = 2.0) -> dict:
    """Compute the theory-disagreement signal at each time point.

    Args:
        predictions: {model_name: (T,) or (T, H) forecast array}.
        threshold_sigma: alert when max-min > threshold * avg uncertainty.

    Returns:
        dict with per-t spread, alert flags, and the disagreeing pair.
    """
    names = list(predictions.keys())
    if len(names) < 2:
        return {"alert": False, "reason": "need >= 2 models"}

    arr = np.stack([np.asarray(predictions[n]) for n in names])  # (M, T[,H])
    spread = arr.max(axis=0) - arr.min(axis=0)
    avg_uncertainty = arr.std(axis=0)

    flagged = spread > threshold_sigma * (avg_uncertainty + 1e-8)
    alert = bool(np.any(flagged)) if flagged.ndim == 1 else bool(np.any(flagged))

    # Which pair disagrees most at the alert point
    pair = None
    if np.any(flagged):
        idx = int(np.argmax(flagged)) if flagged.ndim == 1 else int(
            np.unravel_index(np.argmax(flagged), flagged.shape)[0])
        vals = {n: float(arr[i, idx]) for i, n in enumerate(names)}
        lo = min(vals, key=vals.get)
        hi = max(vals, key=vals.get)
        pair = {"t": idx, "low": lo, "high": hi,
                "gap": vals[hi] - vals[lo]}

    return {
        "alert": alert,
        "threshold_sigma": threshold_sigma,
        "n_flagged": int(np.sum(flagged)) if flagged.ndim == 1
                     else int(np.sum(flagged)),
        "spread": spread.tolist() if spread.ndim == 1 else None,
        "disagreeing_pair": pair,
        "models": names,
    }
