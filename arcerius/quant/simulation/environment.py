"""A small simulated lending economy (Frameworks I and II).

The vault holds an idle reserve plus positions in ``N`` lending venues. Each
venue has outside suppliers, borrowing demand and a kinked rate model, so the
vault's own deposits dilute the yield it earns.

Conventions
-----------
* Rates are annualised and one step is ``dt`` years (one day by default).
* Weight vectors have length ``N + 1``; index 0 is the idle reserve.
* Within a day the order is: events, rebalance, interest accrual, losses, then
  the move of borrowing demand and outside supply to the next day.

Modelling assumptions (limitations of v0.1)
-------------------------------------------
* Borrowing demand is exogenous: it does not respond to the borrow rate.
* Loss events cut every supplier's claim on a venue by the same fraction.
* The reserve earns nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cached_property

import numpy as np

from arcerius.quant.routing.transaction_costs import CostModel, leg_costs
from arcerius.quant.yield_models.utilization import KinkedRateModel, supply_yield

DAYS_PER_YEAR = 365
MAX_LOSS = 0.999
RESERVE = 0


@dataclass(frozen=True)
class VenueParams:
    """One lending venue: rates, costs, demand and supply dynamics, loss risk.

    Borrowing demand and outside supply follow mean-reverting processes in
    logs. ``loss_intensity`` is the annual rate of venue-specific loss events
    and ``loss_severity`` the fraction of supplied capital lost in one.
    """

    name: str
    rate_model: KinkedRateModel
    cost_model: CostModel
    borrow_mean: float
    supply_mean: float
    borrow_reversion: float = 8.0
    borrow_vol: float = 0.4
    supply_reversion: float = 8.0
    supply_vol: float = 0.1
    loss_intensity: float = 0.0
    loss_severity: float = 0.0

    def __post_init__(self) -> None:
        if self.borrow_mean <= 0 or self.supply_mean <= 0:
            raise ValueError("borrow_mean and supply_mean must be positive")
        if self.loss_intensity < 0 or not 0.0 <= self.loss_severity <= 1.0:
            raise ValueError("loss_intensity must be >= 0 and loss_severity in [0, 1]")


@dataclass(frozen=True)
class VenueArrays:
    """Venue parameters stacked into arrays of length ``N`` for vector maths."""

    base_rate: np.ndarray
    slope_low: np.ndarray
    slope_high: np.ndarray
    kink: np.ndarray
    reserve_factor: np.ndarray
    incentive: np.ndarray
    borrow_mean: np.ndarray
    supply_mean: np.ndarray
    borrow_reversion: np.ndarray
    borrow_vol: np.ndarray
    supply_reversion: np.ndarray
    supply_vol: np.ndarray
    loss_intensity: np.ndarray
    loss_severity: np.ndarray
    cost_fixed: np.ndarray
    cost_proportional: np.ndarray
    cost_impact: np.ndarray
    cost_exponent: np.ndarray


@dataclass(frozen=True, eq=False)
class EconomyParams:
    """Parameters of the whole economy.

    ``dependency[i, k]`` is venue ``i``'s exposure to shared risk factor ``k``.
    When factor ``k`` fires (annual rate ``factor_intensity[k]``), venue ``i``
    loses ``dependency[i, k] * factor_severity[k]`` of its supplied capital.
    """

    venues: tuple[VenueParams, ...]
    dependency: np.ndarray | None = None
    factor_intensity: np.ndarray | None = None
    factor_severity: np.ndarray | None = None
    dt: float = 1.0 / DAYS_PER_YEAR

    def __post_init__(self) -> None:
        n = len(self.venues)
        if n == 0:
            raise ValueError("at least one venue is required")
        dependency = (
            np.zeros((n, 0))
            if self.dependency is None
            else np.asarray(self.dependency, dtype=float)
        )
        if dependency.ndim != 2 or dependency.shape[0] != n:
            raise ValueError("dependency must have shape (n_venues, n_factors)")
        k = dependency.shape[1]
        intensity = (
            np.zeros(k)
            if self.factor_intensity is None
            else np.asarray(self.factor_intensity, dtype=float)
        )
        severity = (
            np.zeros(k)
            if self.factor_severity is None
            else np.asarray(self.factor_severity, dtype=float)
        )
        if intensity.shape != (k,) or severity.shape != (k,):
            raise ValueError(
                "factor_intensity and factor_severity need one entry per factor"
            )
        if np.any(dependency < 0) or np.any(dependency > 1) or np.any(intensity < 0):
            raise ValueError(
                "dependency must lie in [0, 1] and intensities must be >= 0"
            )
        if np.any(severity < 0) or np.any(severity > 1):
            raise ValueError("factor_severity must lie in [0, 1]")
        object.__setattr__(self, "venues", tuple(self.venues))
        object.__setattr__(self, "dependency", dependency)
        object.__setattr__(self, "factor_intensity", intensity)
        object.__setattr__(self, "factor_severity", severity)

    @property
    def n_venues(self) -> int:
        return len(self.venues)

    @property
    def n_factors(self) -> int:
        return self.dependency.shape[1]

    @cached_property
    def arrays(self) -> VenueArrays:
        def stack(getter) -> np.ndarray:
            return np.array([getter(v) for v in self.venues], dtype=float)

        return VenueArrays(
            base_rate=stack(lambda v: v.rate_model.base_rate),
            slope_low=stack(lambda v: v.rate_model.slope_low),
            slope_high=stack(lambda v: v.rate_model.slope_high),
            kink=stack(lambda v: v.rate_model.kink),
            reserve_factor=stack(lambda v: v.rate_model.reserve_factor),
            incentive=stack(lambda v: v.rate_model.incentive),
            borrow_mean=stack(lambda v: v.borrow_mean),
            supply_mean=stack(lambda v: v.supply_mean),
            borrow_reversion=stack(lambda v: v.borrow_reversion),
            borrow_vol=stack(lambda v: v.borrow_vol),
            supply_reversion=stack(lambda v: v.supply_reversion),
            supply_vol=stack(lambda v: v.supply_vol),
            loss_intensity=stack(lambda v: v.loss_intensity),
            loss_severity=stack(lambda v: v.loss_severity),
            cost_fixed=stack(lambda v: v.cost_model.fixed),
            cost_proportional=stack(lambda v: v.cost_model.proportional),
            cost_impact=stack(lambda v: v.cost_model.impact_coefficient),
            cost_exponent=stack(lambda v: v.cost_model.impact_exponent),
        )

    @cached_property
    def source_intensities(self) -> np.ndarray:
        """Annual event rate of every loss source: ``N`` venues then ``K`` factors."""
        return np.concatenate([self.arrays.loss_intensity, self.factor_intensity])

    @cached_property
    def source_losses(self) -> np.ndarray:
        """``(N + K, N)`` loss fraction each source inflicts on each venue."""
        venue_part = np.diag(self.arrays.loss_severity)
        factor_part = (self.dependency * self.factor_severity).T
        return np.minimum(np.vstack([venue_part, factor_part]), MAX_LOSS)

    @cached_property
    def expected_loss_rates(self) -> np.ndarray:
        """Expected annual loss rate of capital supplied to each venue, from all sources."""
        return self.source_intensities @ self.source_losses

    @cached_property
    def factor_covariance(self) -> np.ndarray:
        """Annualised variance of each factor's loss, ``diag(lambda_k * severity_k^2)``."""
        return np.diag(self.factor_intensity * self.factor_severity**2)

    def yields(self, borrowed, total_supply) -> np.ndarray:
        """Supply yield of each venue at the given borrowing and total supply."""
        a = self.arrays
        u = np.minimum(
            np.asarray(borrowed, dtype=float) / np.asarray(total_supply, dtype=float),
            1.0,
        )
        return supply_yield(
            u,
            a.base_rate,
            a.slope_low,
            a.slope_high,
            a.kink,
            a.reserve_factor,
            a.incentive,
        )


def loss_fractions(u_venue, u_factor, params: EconomyParams) -> np.ndarray:
    """Fraction of each venue's supplied capital lost in one step.

    ``u_venue`` (..., N) and ``u_factor`` (..., K) are uniform draws; an event
    fires when the draw falls below the per-step event probability.
    """
    a = params.arrays
    venue_probability = -np.expm1(-a.loss_intensity * params.dt)
    survive = 1.0 - np.where(
        np.asarray(u_venue) < venue_probability, a.loss_severity, 0.0
    )
    if params.n_factors:
        factor_probability = -np.expm1(-params.factor_intensity * params.dt)
        fired = np.asarray(u_factor) < factor_probability
        hit = fired[..., None, :] * (params.dependency * params.factor_severity)
        survive = survive * np.prod(1.0 - hit, axis=-1)
    return np.minimum(1.0 - survive, MAX_LOSS)


def exogenous_step(
    borrow_demand,
    external_supply,
    z_borrow,
    z_supply,
    loss,
    params: EconomyParams,
    borrow_mean=None,
    supply_mean=None,
):
    """Advance borrowing demand and outside supply by one step.

    Both follow ``d log X = kappa * (log mean - log X) dt + sigma dW``. Outside
    suppliers first absorb this step's loss fraction.
    """
    a = params.arrays
    dt = params.dt
    borrow_mean = a.borrow_mean if borrow_mean is None else borrow_mean
    supply_mean = a.supply_mean if supply_mean is None else supply_mean
    sqrt_dt = np.sqrt(dt)

    log_demand = np.log(borrow_demand)
    log_demand = (
        log_demand
        + a.borrow_reversion * dt * (np.log(borrow_mean) - log_demand)
        + a.borrow_vol * sqrt_dt * z_borrow
    )
    log_supply = np.log(external_supply * (1.0 - loss))
    log_supply = (
        log_supply
        + a.supply_reversion * dt * (np.log(supply_mean) - log_supply)
        + a.supply_vol * sqrt_dt * z_supply
    )
    return np.exp(log_demand), np.exp(log_supply)


class EventKind(str, Enum):
    """Scheduled changes to the realised economy that planners do not foresee."""

    BORROW_MEAN_SCALE = (
        "borrow_mean_scale"  # long-run borrowing demand of a venue is multiplied
    )
    SUPPLY_SCALE = (
        "supply_scale"  # outside supply of a venue (level and mean) is multiplied
    )
    LOSS = "loss"  # a venue loses this fraction of supplied capital today
    GAS = "gas"  # fixed transaction costs are multiplied by this value from today
    DEPOSIT = "deposit"  # investors add this much capital to the vault (handled by the runner)


@dataclass(frozen=True)
class Event:
    day: int
    kind: EventKind
    value: float
    venue: int | None = None


@dataclass(frozen=True)
class RebalanceResult:
    """Outcome of a rebalance. ``transfers`` are signed: positive into a venue."""

    transfers: np.ndarray
    costs: np.ndarray
    shortfall: np.ndarray

    @property
    def total_cost(self) -> float:
        return float(self.costs.sum())

    @property
    def traded(self) -> bool:
        return bool(np.any(self.transfers != 0.0))


@dataclass(frozen=True)
class DayResult:
    """Cash-flow breakdown of one day for each venue."""

    yields: np.ndarray
    interest: np.ndarray
    losses: np.ndarray
    loss_fraction: np.ndarray


class LendingEconomy:
    """Step-by-step realisation of the economy for a single path."""

    def __init__(
        self, params: EconomyParams, borrow_demand=None, external_supply=None
    ) -> None:
        a = params.arrays
        n = params.n_venues
        self.params = params
        self.day = 0
        self.borrow_demand = np.array(
            a.borrow_mean if borrow_demand is None else borrow_demand, dtype=float
        )
        self.external_supply = np.array(
            a.supply_mean if external_supply is None else external_supply, dtype=float
        )
        if self.borrow_demand.shape != (n,) or self.external_supply.shape != (n,):
            raise ValueError(
                "borrow_demand and external_supply need one entry per venue"
            )
        self.borrow_mean = a.borrow_mean.copy()
        self.supply_mean = a.supply_mean.copy()
        self.positions = np.zeros(n)
        self.reserve = 0.0
        self.gas_multiplier = 1.0
        self._forced_loss = np.zeros(n)

    # ----- observable state -------------------------------------------------

    @property
    def n_venues(self) -> int:
        return self.params.n_venues

    @property
    def wealth(self) -> float:
        return float(self.reserve + self.positions.sum())

    @property
    def weights(self) -> np.ndarray:
        wealth = self.wealth
        if wealth <= 0:
            return np.concatenate([[1.0], np.zeros(self.n_venues)])
        return np.concatenate([[self.reserve], self.positions]) / wealth

    @property
    def total_supply(self) -> np.ndarray:
        return self.external_supply + self.positions

    @property
    def borrowed(self) -> np.ndarray:
        """Borrowing actually drawn: demand, limited by what is supplied."""
        return np.minimum(self.borrow_demand, self.total_supply)

    @property
    def utilization(self) -> np.ndarray:
        return self.borrowed / self.total_supply

    @property
    def supply_yields(self) -> np.ndarray:
        """Current advertised supply yield of each venue."""
        return self.params.yields(self.borrowed, self.total_supply)

    @property
    def available_liquidity(self) -> np.ndarray:
        """Largest amount the vault could withdraw from each venue right now."""
        unborrowed = np.maximum(self.total_supply - self.borrowed, 0.0)
        return np.minimum(self.positions, unborrowed)

    # ----- actions ----------------------------------------------------------

    def deposit(self, amount: float) -> None:
        """Investor capital arrives in the reserve."""
        if amount < 0:
            raise ValueError("deposit cannot be negative")
        self.reserve += float(amount)

    def pay(self, amount: float) -> None:
        """Pay an amount out of the reserve (fees, redemptions)."""
        if amount < 0 or amount > self.reserve + 1e-9:
            raise ValueError("payment must be between zero and the reserve balance")
        self.reserve = max(self.reserve - float(amount), 0.0)

    def trade_costs(self, amounts) -> np.ndarray:
        """Cost of trading the given unsigned amount at each venue."""
        a = self.params.arrays
        return leg_costs(
            amounts,
            a.cost_fixed,
            a.cost_proportional,
            a.cost_impact,
            a.cost_exponent,
            fixed_multiplier=self.gas_multiplier,
        )

    def rebalance(self, target_weights, min_trade: float = 1.0) -> RebalanceResult:
        """Move towards ``target_weights`` as far as liquidity allows.

        Withdrawals are capped by each venue's available liquidity. If they
        fall short, deposits are scaled down so the reserve target is kept.
        Costs are paid from the reserve. Legs smaller than ``min_trade`` are
        skipped.
        """
        target = np.asarray(target_weights, dtype=float)
        if target.shape != (self.n_venues + 1,):
            raise ValueError(
                "target_weights must have one entry per venue plus the reserve"
            )
        if (
            not np.all(np.isfinite(target))
            or np.any(target < -1e-9)
            or abs(target.sum() - 1.0) > 1e-6
        ):
            raise ValueError("target_weights must be finite, non-negative and sum to 1")

        wealth = self.wealth
        desired = target[1:] * wealth - self.positions
        desired = np.where(np.abs(desired) < min_trade, 0.0, desired)

        wanted_out = np.maximum(-desired, 0.0)
        withdraw = np.minimum(wanted_out, self.available_liquidity)
        deposit = np.maximum(desired, 0.0)

        total_deposit = deposit.sum()
        if total_deposit > 0:
            budget = self.reserve + withdraw.sum() - target[RESERVE] * wealth
            deposit = deposit * min(1.0, max(budget, 0.0) / total_deposit)

        costs = self.trade_costs(withdraw + deposit)
        reserve_after = self.reserve + withdraw.sum() - deposit.sum() - costs.sum()
        if reserve_after < 0:
            # Costs exceed the cash left over: fund them by depositing less.
            deficit = -reserve_after
            if deposit.sum() < deficit:
                raise RuntimeError("insufficient cash to pay execution costs")
            deposit = deposit * (1.0 - deficit / deposit.sum())
            reserve_after = self.reserve + withdraw.sum() - deposit.sum() - costs.sum()

        transfers = deposit - withdraw
        self.positions = self.positions + transfers
        self.reserve = max(reserve_after, 0.0)
        return RebalanceResult(
            transfers=transfers, costs=costs, shortfall=wanted_out - withdraw
        )

    # ----- time -------------------------------------------------------------

    def apply_event(self, event: Event) -> None:
        """Apply a scheduled event at the start of the day."""
        if event.kind is EventKind.GAS:
            self.gas_multiplier = float(event.value)
            return
        if event.venue is None or not 0 <= event.venue < self.n_venues:
            raise ValueError(f"event {event.kind.value} needs a valid venue index")
        if event.kind is EventKind.BORROW_MEAN_SCALE:
            self.borrow_mean[event.venue] *= event.value
        elif event.kind is EventKind.SUPPLY_SCALE:
            self.external_supply[event.venue] *= event.value
            self.supply_mean[event.venue] *= event.value
        elif event.kind is EventKind.LOSS:
            survive = (1.0 - self._forced_loss[event.venue]) * (1.0 - event.value)
            self._forced_loss[event.venue] = min(1.0 - survive, MAX_LOSS)
        else:
            raise ValueError(f"event {event.kind.value} is not handled by the economy")

    def step_day(self, u_venue, u_factor, z_borrow, z_supply) -> DayResult:
        """Accrue one day of interest, apply losses and move to the next day."""
        yields = self.supply_yields
        interest = self.positions * yields * self.params.dt
        self.positions = self.positions + interest

        random_loss = loss_fractions(u_venue, u_factor, self.params)
        loss_fraction = np.minimum(
            1.0 - (1.0 - random_loss) * (1.0 - self._forced_loss), MAX_LOSS
        )
        losses = self.positions * loss_fraction
        self.positions = self.positions - losses
        self._forced_loss = np.zeros(self.n_venues)

        self.borrow_demand, self.external_supply = exogenous_step(
            self.borrow_demand,
            self.external_supply,
            np.asarray(z_borrow, dtype=float),
            np.asarray(z_supply, dtype=float),
            loss_fraction,
            self.params,
            borrow_mean=self.borrow_mean,
            supply_mean=self.supply_mean,
        )
        self.day += 1
        return DayResult(
            yields=yields, interest=interest, losses=losses, loss_fraction=loss_fraction
        )
