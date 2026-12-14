"""The v0.1 synthetic economy and its named stress scenarios.

Every number here is an assumption chosen to be plausible, not a calibration to
any real protocol. Scenario events happen in the realised economy only:
planning models are built from ``Scenario.params`` and never see ``events``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arcerius.policy.constraints import ExposureGroup, HardConstraints
from arcerius.quant.routing.transaction_costs import CostModel
from arcerius.quant.simulation.environment import (
    EconomyParams,
    Event,
    EventKind,
    VenueParams,
)
from arcerius.quant.yield_models.utilization import KinkedRateModel

ALPHA, BETA, GAMMA = 0, 1, 2


def base_params() -> EconomyParams:
    """Three stablecoin lending venues of decreasing size and increasing risk.

    Shared risk factors: an oracle used by ``beta`` and ``gamma``, and a
    collateral asset to which all three are exposed to different degrees.
    """
    alpha = VenueParams(
        name="alpha",
        rate_model=KinkedRateModel(0.01, 0.06, 0.80, kink=0.80, reserve_factor=0.10),
        cost_model=CostModel(fixed=5.0, proportional=0.0001),
        borrow_mean=45_000_000.0,
        supply_mean=60_000_000.0,
        borrow_vol=0.4,
        loss_intensity=0.005,
        loss_severity=0.30,
    )
    beta = VenueParams(
        name="beta",
        rate_model=KinkedRateModel(0.02, 0.10, 1.00, kink=0.80, reserve_factor=0.10),
        cost_model=CostModel(fixed=5.0, proportional=0.0002),
        borrow_mean=19_000_000.0,
        supply_mean=25_000_000.0,
        borrow_vol=0.5,
        loss_intensity=0.02,
        loss_severity=0.50,
    )
    gamma = VenueParams(
        name="gamma",
        rate_model=KinkedRateModel(
            0.03, 0.12, 1.50, kink=0.85, reserve_factor=0.15, incentive=0.01
        ),
        cost_model=CostModel(
            fixed=10.0,
            proportional=0.0005,
            impact_coefficient=1e-7,
            impact_exponent=1.5,
        ),
        borrow_mean=6_400_000.0,
        supply_mean=8_000_000.0,
        borrow_vol=0.6,
        loss_intensity=0.05,
        loss_severity=0.60,
    )
    return EconomyParams(
        venues=(alpha, beta, gamma),
        # columns: shared oracle, shared collateral asset
        dependency=np.array([[0.0, 0.3], [1.0, 0.5], [1.0, 1.0]]),
        factor_intensity=np.array([0.01, 0.01]),
        factor_severity=np.array([0.20, 0.20]),
    )


def base_constraints() -> HardConstraints:
    """Guardrails: 50% per venue, 60% across the shared oracle, 5% idle reserve."""
    return HardConstraints.uniform(
        3,
        max_venue_weight=0.50,
        min_reserve=0.05,
        groups=(ExposureGroup("shared_oracle", (1 + BETA, 1 + GAMMA), 0.60),),
    )


@dataclass(frozen=True, eq=False)
class Scenario:
    """A realised economy: believed parameters plus unforeseen events."""

    name: str
    description: str
    params: EconomyParams
    constraints: HardConstraints
    events: tuple[Event, ...] = ()
    initial_wealth: float = 5_000_000.0
    n_days: int = 180

    def events_on(self, day: int) -> tuple[Event, ...]:
        return tuple(e for e in self.events if e.day == day)


def _scenario(name: str, description: str, events: tuple[Event, ...] = ()) -> Scenario:
    return Scenario(name, description, base_params(), base_constraints(), events)


def stable() -> Scenario:
    return _scenario("stable", "No scheduled events: ordinary yield optimisation.")


def borrowing_growth() -> Scenario:
    return _scenario(
        "borrowing_growth",
        "Long-run borrowing demand rises 25% on alpha (day 30) and 20% on beta (day 60).",
        (
            Event(30, EventKind.BORROW_MEAN_SCALE, 1.25, ALPHA),
            Event(60, EventKind.BORROW_MEAN_SCALE, 1.20, BETA),
        ),
    )


def liquidity_withdrawal() -> Scenario:
    return _scenario(
        "liquidity_withdrawal",
        "Outside suppliers pull 60% of beta's liquidity on day 60, blocking exits; "
        "beta then loses 15% of supplied capital on day 75.",
        (
            Event(60, EventKind.SUPPLY_SCALE, 0.40, BETA),
            Event(75, EventKind.LOSS, 0.15, BETA),
        ),
    )


def protocol_insolvency() -> Scenario:
    return _scenario(
        "protocol_insolvency",
        "Gamma loses 60% of supplied capital on day 90 with no warning.",
        (Event(90, EventKind.LOSS, 0.60, GAMMA),),
    )


def gas_spike() -> Scenario:
    return _scenario(
        "gas_spike",
        "Fixed transaction costs are 200 times higher from day 30 to day 120.",
        (Event(30, EventKind.GAS, 200.0), Event(120, EventKind.GAS, 1.0)),
    )


def large_deposit() -> Scenario:
    return _scenario(
        "large_deposit",
        "Investors add $45m on day 60, taking the vault from about $5m to about $50m.",
        (Event(60, EventKind.DEPOSIT, 45_000_000.0),),
    )


SCENARIOS = {
    "stable": stable,
    "borrowing_growth": borrowing_growth,
    "liquidity_withdrawal": liquidity_withdrawal,
    "protocol_insolvency": protocol_insolvency,
    "gas_spike": gas_spike,
    "large_deposit": large_deposit,
}


def build_scenario(name: str) -> Scenario:
    try:
        return SCENARIOS[name]()
    except KeyError:
        raise ValueError(
            f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}"
        ) from None
