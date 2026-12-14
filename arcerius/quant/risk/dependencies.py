"""Shared-dependency concentration (Framework IV, section 4.3).

Venues that look independent can rely on the same oracle, collateral asset,
bridge or chain. ``dependency[i, k]`` in [0, 1] is the exposure of venue ``i``
to risk factor ``k``; ``factor_covariance`` describes the factors themselves.
"""

from __future__ import annotations

import numpy as np


def dependency_exposure(weights, dependency) -> np.ndarray:
    """Portfolio exposure to each risk factor: ``e = M^T w``."""
    weights = np.asarray(weights, dtype=float)
    dependency = np.asarray(dependency, dtype=float)
    if dependency.ndim != 2 or dependency.shape[0] != weights.shape[0]:
        raise ValueError("dependency must have one row per weight")
    return dependency.T @ weights


def systemic_penalty(weights, dependency, factor_covariance) -> float:
    """Systemic concentration ``e^T Omega e``."""
    exposure = dependency_exposure(weights, dependency)
    factor_covariance = np.asarray(factor_covariance, dtype=float)
    if factor_covariance.shape != (exposure.size, exposure.size):
        raise ValueError("factor_covariance must be square with one row per factor")
    return float(exposure @ factor_covariance @ exposure)
