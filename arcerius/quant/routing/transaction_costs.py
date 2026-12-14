"""Transaction friction and the no-trade region (Framework III).

Costs are in currency units, yields are annualised and horizons are in years.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def leg_costs(
    amounts,
    fixed,
    proportional,
    impact_coefficient,
    impact_exponent,
    fixed_multiplier: float = 1.0,
    min_trade: float = 0.0,
    include_fixed: bool = True,
):
    """``C(q) = g * 1{q > 0} + f * q + eta * q**beta`` for each leg.

    ``amounts`` are unsigned trade sizes. Legs no larger than ``min_trade`` are
    treated as not traded and cost nothing. ``fixed_multiplier`` scales the
    fixed (gas) component only.
    """
    q = np.abs(np.asarray(amounts, dtype=float))
    traded = q > min_trade
    variable = proportional * q + impact_coefficient * np.power(q, impact_exponent)
    total = np.where(traded, variable, 0.0)
    if include_fixed:
        total = total + np.where(
            traded, np.asarray(fixed, dtype=float) * fixed_multiplier, 0.0
        )
    return total


@dataclass(frozen=True)
class CostModel:
    """Cost of moving capital into or out of one venue."""

    fixed: float = 0.0
    proportional: float = 0.0
    impact_coefficient: float = 0.0
    impact_exponent: float = 1.5

    def __post_init__(self) -> None:
        if min(self.fixed, self.proportional, self.impact_coefficient) < 0:
            raise ValueError("cost parameters cannot be negative")
        if self.impact_exponent < 1.0:
            raise ValueError("impact_exponent must be at least 1")

    def cost(self, amount, fixed_multiplier: float = 1.0):
        return leg_costs(
            amount,
            self.fixed,
            self.proportional,
            self.impact_coefficient,
            self.impact_exponent,
            fixed_multiplier=fixed_multiplier,
        )


def rebalance_value(
    amount: float, yield_spread: float, horizon_years: float, cost: float
) -> float:
    """Net value ``q * dy * H - C`` of relocating ``amount`` (no compounding)."""
    return amount * yield_spread * horizon_years - cost


def break_even_horizon(amount: float, yield_spread: float, cost: float) -> float:
    """Holding period in years after which the relocation has paid for itself."""
    if cost <= 0:
        return 0.0
    if amount <= 0 or yield_spread <= 0:
        return float("inf")
    return cost / (amount * yield_spread)


def required_spread(
    amount: float, horizon_years: float, cost: float, margin: float = 0.0
) -> float:
    """Smallest yield advantage ``(C + M) / (q * H)`` that justifies the move."""
    if amount <= 0 or horizon_years <= 0:
        return float("inf")
    return (cost + margin) / (amount * horizon_years)


def should_rebalance(
    amount: float,
    yield_spread: float,
    horizon_years: float,
    cost: float,
    margin: float = 0.0,
) -> bool:
    """True when the yield advantage lies outside the no-trade region."""
    return yield_spread > required_spread(amount, horizon_years, cost, margin)
