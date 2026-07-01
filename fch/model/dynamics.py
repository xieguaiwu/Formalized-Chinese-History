"""
Unified SSM dynamics module.

Provides the core Jin Guantao ultrastable-structure dynamics
(:func:`sim_jin`) and derived quantities (:func:`compute_brittleness`).

The module fixes the ``I[-2]`` lagged-index bug found during FIM
analysis — the original list‑based implementation accidentally relied on
list‑append ordering, which masked incorrect indexing when refactored
to pre‑allocated NumPy arrays.  The corrected implementation uses
explicit ``[t-1]`` indexing throughout.
"""

from __future__ import annotations

import numpy as np


def sim_jin(
    gamma: float,
    rho: float,
    T: int,
    repair_schedule: np.ndarray | None = None,
) -> np.ndarray:
    """Simulate Jin Guantao's ultrastable-structure latent dynamics.

    Dynamics (for :math:`t = 1 \\dots T-1`):

    .. math::

        I_t &= I_{t-1} \\cdot (1 - \\gamma \\cdot D_{t-1}) \\\\
        D_t &= D_{t-1} + 0.01 \\cdot (1 - I_{t-1})
                - \\rho \\cdot r_t \\cdot D_{t-1}

    where :math:`r_t` is the repair indicator at time *t*.

    Args:
        gamma: Decay coefficient — how much disorganising force
               erodes integration per step.
        rho: Repair strength — fraction of disorganising force
             removed during a repair event.
        T: Number of time steps.
        repair_schedule: Boolean or float array of shape ``(T,)``
            indicating repair events (e.g. ``1.0`` at dynasty
            founding steps, ``0.0`` elsewhere).  If *None*, a single
            repair at ``T // 2`` is used (legacy behaviour).

    Returns:
        np.ndarray of shape ``(2, T)``.
        Row 0 = integration :math:`I`, row 1 = disorganising force
        :math:`D`.

    Raises:
        ValueError: If *repair_schedule* is not *None* and its length
            does not equal *T*.
    """
    if repair_schedule is None:
        repair_schedule = np.zeros(T, dtype=np.float64)
        repair_schedule[T // 2] = 1.0
    elif len(repair_schedule) != T:
        raise ValueError(
            f"repair_schedule length ({len(repair_schedule)}) "
            f"must equal T ({T})"
        )

    I = np.empty(T, dtype=np.float64)
    D = np.empty(T, dtype=np.float64)

    I[0] = 0.9
    D[0] = 0.1

    for t in range(1, T):
        rep = repair_schedule[t]
        I[t] = I[t - 1] * (1.0 - gamma * D[t - 1])
        D[t] = (
            D[t - 1]
            + 0.01 * (1.0 - I[t - 1])
            - rho * rep * D[t - 1]
        )

    return np.stack([I, D])


def compute_brittleness(Z: np.ndarray) -> np.ndarray:
    """Compute brittleness time series from latent trajectories.

    Brittleness is defined as the ratio of disorganising force to
    integration (stabilised to avoid division by zero):

    .. math::

        B_t = \\frac{D_t}{I_t + 10^{-6}}

    Args:
        Z: Latent trajectory array of shape ``(2, T)``, where
           ``Z[0]`` = integration *I* and ``Z[1]`` = disorganising
           force *D*.

    Returns:
        np.ndarray of shape ``(T,)`` — brittleness *B* at each time
        step.
    """
    I = Z[0]
    D = Z[1]
    return D / (I + 1e-6)
