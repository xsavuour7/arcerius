"""Conditional Value at Risk of a scenario loss distribution (Framework IV)."""

from __future__ import annotations

import numpy as np


def cvar(losses, alpha: float = 0.95, probabilities=None) -> float:
    """Expected loss in the worst ``1 - alpha`` probability tail.

    With ``probabilities`` omitted every scenario is equally likely and the
    tail is weighted fractionally, so the result is exact for any sample size.
    With ``probabilities`` given, scenarios carry those weights (they must be
    non-negative and sum to 1), which supports stratified scenario sets.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")

    losses = np.asarray(losses, dtype=float).ravel()
    if losses.size == 0:
        raise ValueError("Loss scenarios cannot be empty")

    if probabilities is None:
        return _equal_weight_cvar(losses, alpha)

    probabilities = np.asarray(probabilities, dtype=float).ravel()
    if probabilities.shape != losses.shape:
        raise ValueError("probabilities must match losses in length")
    if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0, atol=1e-9):
        raise ValueError("probabilities must be non-negative and sum to 1")

    return weighted_tail_mean(losses, probabilities, alpha)


def weighted_tail_mean(
    losses: np.ndarray, probabilities: np.ndarray, alpha: float
) -> float:
    """``cvar`` for weighted scenarios without input validation (for inner loops)."""
    tail_mass = 1.0 - alpha
    order = np.argsort(-losses, kind="stable")
    ordered_losses = losses[order]
    ordered_probs = probabilities[order]
    mass_before = np.cumsum(ordered_probs) - ordered_probs
    used = np.clip(tail_mass - mass_before, 0.0, ordered_probs)
    return float(np.dot(used, ordered_losses) / tail_mass)


def _equal_weight_cvar(losses: np.ndarray, alpha: float) -> float:
    n = losses.size
    # Rounding removes floating-point fuzz such as (1 - 0.95) * 100 = 5.000000000000004.
    tail_mass = round((1.0 - alpha) * n, 9)
    full = int(np.floor(tail_mass))
    fraction = tail_mass - full

    # After partitioning, the `full` largest losses sit at the end and the
    # next-largest loss sits immediately before them.
    pivot = n - full - 1
    partitioned = np.partition(losses, pivot)
    total = partitioned[pivot + 1 :].sum()
    if fraction > 0:
        total += fraction * partitioned[pivot]
    return float(total / tail_mass)
