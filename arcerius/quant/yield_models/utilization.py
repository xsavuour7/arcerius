"""Kinked utilisation rate model and capital-dependent supply yield (Framework II).

All rates are annualised. Borrowing demand is held fixed when capital is added,
which is the short-horizon assumption of the theory: a deposit ``q`` lowers
utilisation to ``B / (S + q)`` and therefore dilutes the yield it earns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def utilization(borrowed, supplied):
    """``U = B / S`` capped at 1. A pool with no supply has zero utilisation."""
    borrowed = np.asarray(borrowed, dtype=float)
    supplied = np.asarray(supplied, dtype=float)
    safe_supply = np.where(supplied > 0, supplied, 1.0)
    return np.where(supplied > 0, np.minimum(borrowed / safe_supply, 1.0), 0.0)


def borrow_rate(u, base_rate, slope_low, slope_high, kink):
    """Kinked borrow rate: slope ``slope_low`` up to the kink, ``slope_high`` above it."""
    u = np.asarray(u, dtype=float)
    return (
        base_rate
        + slope_low * np.minimum(u, kink)
        + slope_high * np.maximum(u - kink, 0.0)
    )


def supply_yield(
    u, base_rate, slope_low, slope_high, kink, reserve_factor, incentive=0.0
):
    """Lender yield ``(1 - f_r) * U * r_b(U) + incentive``."""
    u = np.asarray(u, dtype=float)
    return (1.0 - reserve_factor) * u * borrow_rate(
        u, base_rate, slope_low, slope_high, kink
    ) + incentive


@dataclass(frozen=True)
class KinkedRateModel:
    """Interest-rate parameters of one lending venue."""

    base_rate: float
    slope_low: float
    slope_high: float
    kink: float
    reserve_factor: float = 0.0
    incentive: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.kink < 1.0:
            raise ValueError("kink must lie strictly between 0 and 1")
        if self.slope_low < 0 or self.slope_high < self.slope_low:
            raise ValueError("slopes must satisfy 0 <= slope_low <= slope_high")
        if not 0.0 <= self.reserve_factor < 1.0:
            raise ValueError("reserve_factor must lie in [0, 1)")

    def borrow_rate(self, u):
        return borrow_rate(
            u, self.base_rate, self.slope_low, self.slope_high, self.kink
        )

    def supply_yield(self, u):
        return supply_yield(
            u,
            self.base_rate,
            self.slope_low,
            self.slope_high,
            self.kink,
            self.reserve_factor,
            self.incentive,
        )

    def yield_after_deposit(self, borrowed, supplied, deposit):
        """Supply yield ``y(q)`` once ``deposit`` has been added to the pool."""
        return self.supply_yield(
            utilization(borrowed, np.asarray(supplied, dtype=float) + deposit)
        )

    def income(self, borrowed, supplied, deposit):
        """Annual income ``F(q) = q * y(q)`` earned by the deposit."""
        return deposit * self.yield_after_deposit(borrowed, supplied, deposit)

    def marginal_yield(self, borrowed, supplied, deposit):
        """``dy/dq``: change in the supply yield per unit of extra deposit.

        At the kink the derivative is taken in the direction of a larger
        deposit (lower utilisation). It is zero while the pool is fully
        utilised, because the cap on ``U`` hides the dilution.
        """
        borrowed = np.asarray(borrowed, dtype=float)
        total = np.asarray(supplied, dtype=float) + deposit
        u = utilization(borrowed, total)
        slope = np.where(u > self.kink, self.slope_high, self.slope_low)
        dy_du = (1.0 - self.reserve_factor) * (self.borrow_rate(u) + u * slope)
        safe_total = np.where(total > 0, total, 1.0)
        du_dq = np.where(
            (total > 0) & (borrowed < total), -borrowed / safe_total**2, 0.0
        )
        return dy_du * du_dq

    def marginal_productivity(self, borrowed, supplied, deposit):
        """``F'(q) = y(q) + q * y'(q)``: income earned by the next unit of capital."""
        return self.yield_after_deposit(
            borrowed, supplied, deposit
        ) + deposit * self.marginal_yield(borrowed, supplied, deposit)
