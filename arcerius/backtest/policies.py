"""Benchmark hierarchy B0-B3.

Each policy sees the same observation and returns target weights (length
``N + 1``, index 0 the reserve) or ``None`` to leave the book alone.

* B0 ``PassiveLending``: everything in one predefined venue.
* B1 ``HighestApy``: chase the highest advertised yield, ignoring costs.
* B2 ``CostAware``: B1's target, but only when the move clears the no-trade region.
* B3 ``OptimizedAllocation``: maximise the allocation objective on a receding horizon.

No policy sees the future. B3 simulates its own scenarios from the believed
parameters; those never include a scenario's scheduled events.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from arcerius.policy.constraints import HardConstraints
from arcerius.quant.allocation.objective import AllocationObjective, ObjectiveConfig
from arcerius.quant.allocation.optimizer import (
    AllocationResult,
    OptimizerConfig,
    optimize_allocation,
)
from arcerius.quant.risk.adversarial import BASE_CASE, StressCase, build_model_family
from arcerius.quant.routing.transaction_costs import should_rebalance
from arcerius.quant.simulation.environment import EconomyParams
from arcerius.quant.simulation.monte_carlo import Shocks, generate_shocks


@dataclass(frozen=True, eq=False)
class Observation:
    """What a policy can see at a decision time: current on-chain state only."""

    day: int
    wealth: float
    weights: np.ndarray
    positions: np.ndarray
    yields: np.ndarray
    borrow_demand: np.ndarray
    external_supply: np.ndarray
    available_liquidity: np.ndarray
    gas_multiplier: float
    params: EconomyParams
    constraints: HardConstraints


class Policy:
    """Base class. ``enforce_constraints`` False exempts a policy from the hard limits."""

    name: str = "policy"
    enforce_constraints: bool = True

    def decide(self, obs: Observation) -> np.ndarray | None:
        raise NotImplementedError


def fill_by_rank(order: Sequence[int], constraints: HardConstraints) -> np.ndarray:
    """Fill venues in the given order up to their caps, group caps and the reserve floor."""
    n = constraints.n_venues
    weights = np.zeros(n + 1)
    remaining = 1.0 - constraints.min_reserve
    for venue in order:
        index = venue + 1
        room = min(constraints.max_venue_weight[venue], remaining)
        for group in constraints.groups:
            if index in group.members:
                room = min(room, group.cap - weights[list(group.members)].sum())
        weights[index] = max(room, 0.0)
        remaining -= weights[index]
    weights[0] = 1.0 - weights[1:].sum()
    return weights


class PassiveLending(Policy):
    """B0: hold one predefined venue. Not subject to the exposure caps.

    This is the unmanaged reference an investor could run alone, so it keeps
    only the reserve floor and ignores the per-venue cap.
    """

    enforce_constraints = False

    def __init__(
        self, venue: int = 0, redeploy_threshold: float = 0.01, name: str = "B0 passive"
    ) -> None:
        self.venue = venue
        self.redeploy_threshold = redeploy_threshold
        self.name = name

    def decide(self, obs: Observation) -> np.ndarray | None:
        reserve = obs.constraints.min_reserve
        if obs.weights[0] <= reserve + self.redeploy_threshold:
            return None
        target = np.zeros(obs.weights.size)
        target[0] = reserve
        target[self.venue + 1] = 1.0 - reserve
        return target


class HighestApy(Policy):
    """B1: fill venues in order of advertised yield at every decision, whatever it costs."""

    def __init__(self, name: str = "B1 highest APY") -> None:
        self.name = name

    def decide(self, obs: Observation) -> np.ndarray | None:
        return fill_by_rank(np.argsort(-obs.yields, kind="stable"), obs.constraints)


class CostAware(Policy):
    """B2: B1's target, taken only when it clears the no-trade region.

    The move is made when the extra income expected over ``horizon_days`` at
    today's advertised yields exceeds its cost plus a safety margin of
    ``margin_multiple`` times the cost. Still unaware of capacity and risk.
    """

    def __init__(
        self,
        horizon_days: int = 28,
        margin_multiple: float = 1.0,
        name: str = "B2 cost-aware",
    ) -> None:
        self.horizon_days = horizon_days
        self.margin_multiple = margin_multiple
        self.name = name

    def decide(self, obs: Observation) -> np.ndarray | None:
        target = fill_by_rank(np.argsort(-obs.yields, kind="stable"), obs.constraints)
        trades = (target - obs.weights)[1:] * obs.wealth
        amount = float(np.abs(trades).sum())
        if amount <= 0:
            return None
        cost = float(
            sum(
                venue.cost_model.cost(abs(trade), fixed_multiplier=obs.gas_multiplier)
                for venue, trade in zip(obs.params.venues, trades)
            )
        )
        extra_income_rate = float(
            trades @ obs.yields
        )  # per year; the reserve earns nothing
        horizon_years = self.horizon_days * obs.params.dt
        if should_rebalance(
            amount,
            extra_income_rate / amount,
            horizon_years,
            cost,
            self.margin_multiple * cost,
        ):
            return target
        return None


class OptimizedAllocation(Policy):
    """B3: re-solve the allocation objective from the current state at every decision.

    Planning shocks are drawn once from ``seed`` and reused at every decision
    and for every candidate allocation. They are independent of the realised
    path as long as ``seed`` differs from the seed of the realised shocks.
    """

    def __init__(
        self,
        objective_config: ObjectiveConfig | None = None,
        optimizer_config: OptimizerConfig | None = None,
        horizon_days: int = 28,
        n_paths: int = 64,
        stride: int = 7,
        stress_cases: Sequence[StressCase] = (BASE_CASE,),
        seed: int = 987_654_321,
        name: str = "B3 optimiser",
    ) -> None:
        self.objective_config = objective_config or ObjectiveConfig()
        self.optimizer_config = optimizer_config or OptimizerConfig(n_starts=3)
        self.horizon_days = horizon_days
        self.n_paths = n_paths
        self.stride = stride
        self.stress_cases = tuple(stress_cases)
        self.seed = seed
        self.name = name
        self._shocks: Shocks | None = None
        self.last_result: AllocationResult | None = None

    def _planning_shocks(self, params: EconomyParams) -> Shocks:
        if self._shocks is None:
            self._shocks = generate_shocks(
                self.n_paths,
                self.horizon_days,
                params.n_venues,
                params.n_factors,
                self.seed,
            )
        return self._shocks

    def build_objective(self, obs: Observation) -> AllocationObjective:
        models = build_model_family(
            obs.params,
            obs.borrow_demand,
            obs.external_supply,
            self._planning_shocks(obs.params),
            self.horizon_days,
            self.stress_cases,
            stride=self.stride,
        )
        return AllocationObjective(
            models,
            obs.wealth,
            obs.positions,
            self.objective_config,
            gas_multiplier=obs.gas_multiplier,
        )

    def decide(self, obs: Observation) -> np.ndarray | None:
        objective = self.build_objective(obs)
        # Capital that cannot be withdrawn today cannot be planned away.
        trapped = np.maximum(obs.positions - obs.available_liquidity, 0.0) / obs.wealth
        result = optimize_allocation(
            objective,
            obs.constraints,
            min_weights=np.concatenate([[0.0], trapped]),
            config=self.optimizer_config,
        )
        self.last_result = result
        return result.weights if result.traded else None


def default_policies() -> list[Policy]:
    """B0 to B3 with default settings."""
    return [PassiveLending(), HighestApy(), CostAware(), OptimizedAllocation()]
