"""Model package - SSM dynamics, repair schedules, and inference."""

from fch.model.dynamics import compute_brittleness, sim_jin

__all__ = ["sim_jin", "compute_brittleness"]
