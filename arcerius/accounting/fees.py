"""Management and high-watermark performance fees (Framework IX).

Rates are annual and time is in years. The watermark is per share, so deposits
and withdrawals are never mistaken for investment profit.

Not handled in v0.1: investors who enter at different times all share one
watermark. Fair treatment of each investor needs equalisation or share series.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeeSchedule:
    management_rate: float = 0.01
    performance_rate: float = 0.10
    hurdle_rate: float = 0.0
    crystallisation_days: int = 30

    def __post_init__(self) -> None:
        if self.management_rate < 0 or not 0.0 <= self.performance_rate < 1.0:
            raise ValueError(
                "management_rate must be >= 0 and performance_rate in [0, 1)"
            )
        if self.hurdle_rate <= -1.0 or self.crystallisation_days < 1:
            raise ValueError(
                "hurdle_rate must exceed -1 and crystallisation_days must be >= 1"
            )


def management_fee(nav: float, rate: float, dt_years: float) -> float:
    """Fee accrued over ``dt_years`` on the given NAV: ``m * NAV * dt``."""
    return max(nav, 0.0) * rate * dt_years


@dataclass(frozen=True)
class PerformanceFee:
    """Result of one crystallisation."""

    fee: float
    price_after: float
    hurdle_price: float
    high_watermark: float


def performance_fee(
    price_before: float,
    high_watermark: float,
    shares: float,
    rate: float,
    hurdle_rate: float = 0.0,
    dt_years: float = 0.0,
) -> PerformanceFee:
    """Crystallise the performance fee on gains above the watermark.

    ``price_before`` is the share price after management fees and before this
    fee. The benchmark is the watermark grown at the hurdle rate since the last
    crystallisation, ``B = H * (1 + r_B)^dt``, and the fee is
    ``p * S * max(P - B, 0)``.

    The new watermark is ``max(B, P_after)``: after a fee it is the post-fee
    price, and after a shortfall the hurdle keeps accruing, so underperformance
    against the hurdle is carried forward. With no hurdle this is the usual
    ``max(H, P_after)``.
    """
    hurdle_price = high_watermark * (1.0 + hurdle_rate) ** dt_years
    fee_per_share = rate * max(price_before - hurdle_price, 0.0)
    price_after = price_before - fee_per_share
    return PerformanceFee(
        fee=fee_per_share * shares,
        price_after=price_after,
        hurdle_price=hurdle_price,
        high_watermark=max(hurdle_price, price_after),
    )


@dataclass(frozen=True)
class PeriodFees:
    management_fee: float
    performance_fee: float
    investor_nav: float

    @property
    def total(self) -> float:
        return self.management_fee + self.performance_fee


def single_period_fees(
    initial_nav: float,
    gross_return: float,
    schedule: FeeSchedule,
    years: float = 1.0,
) -> PeriodFees:
    """Fees for one period that starts at the watermark with no capital flows.

    A simplification for quick economics: the management fee is charged on the
    opening NAV and both fees are taken once at the end of the period.
    """
    management = management_fee(initial_nav, schedule.management_rate, years)
    gross_nav = initial_nav * (1.0 + gross_return)
    price_before = (gross_nav - management) / initial_nav
    performance = performance_fee(
        price_before,
        high_watermark=1.0,
        shares=initial_nav,
        rate=schedule.performance_rate,
        hurdle_rate=schedule.hurdle_rate,
        dt_years=years,
    )
    return PeriodFees(
        management, performance.fee, gross_nav - management - performance.fee
    )
