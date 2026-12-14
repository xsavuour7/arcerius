"""Seeded scenario generation and the planning model built from it.

Shocks are drawn once and reused for every candidate allocation (common random
numbers), so differences between candidates are not sampling noise.

The planning model answers one question quickly: if the vault holds fixed
positions for ``H`` days, what is each venue's growth factor on each scenario?
Because borrowing demand, outside supply and loss events do not depend on the
vault's allocation, they are simulated once; only the yield, which depends on
the vault's own size through utilisation, is recomputed per candidate.

Approximations in the planning model (the step-by-step economy has neither):
* Interest is not compounded into the position size used for utilisation.
* With ``stride > 1`` yields are sampled at the midpoint of each block of days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arcerius.quant.simulation.environment import (
    EconomyParams,
    exogenous_step,
    loss_fractions,
)
from arcerius.quant.yield_models.utilization import supply_yield

# Stratified jump sampling keeps at most one loss event per scenario, which is
# only accurate while events over the horizon are rare.
MAX_STRATIFIED_EVENT_MASS = 0.25


@dataclass(frozen=True, eq=False)
class Shocks:
    """Standardised random draws with shape ``(paths, steps, venues or factors)``."""

    z_borrow: np.ndarray
    z_supply: np.ndarray
    u_venue: np.ndarray
    u_factor: np.ndarray

    @property
    def n_paths(self) -> int:
        return self.z_borrow.shape[0]

    @property
    def n_steps(self) -> int:
        return self.z_borrow.shape[1]

    def window(self, n_steps: int) -> Shocks:
        """The first ``n_steps`` steps of every path."""
        if n_steps > self.n_steps:
            raise ValueError(f"shocks cover {self.n_steps} steps, {n_steps} requested")
        return Shocks(
            self.z_borrow[:, :n_steps],
            self.z_supply[:, :n_steps],
            self.u_venue[:, :n_steps],
            self.u_factor[:, :n_steps],
        )


def generate_shocks(
    n_paths: int, n_steps: int, n_venues: int, n_factors: int, seed: int
) -> Shocks:
    """Draw every random number a simulation needs from one seed."""
    rng = np.random.default_rng(seed)
    return Shocks(
        z_borrow=rng.standard_normal((n_paths, n_steps, n_venues)),
        z_supply=rng.standard_normal((n_paths, n_steps, n_venues)),
        u_venue=rng.random((n_paths, n_steps, n_venues)),
        u_factor=rng.random((n_paths, n_steps, n_factors)),
    )


@dataclass(frozen=True, eq=False)
class ExogenousPaths:
    """Allocation-independent paths, indexed ``[path, day, venue]``.

    ``borrow_demand`` and ``external_supply`` are the values at the start of
    each day; ``loss`` is the fraction of supplied capital lost on that day.
    """

    borrow_demand: np.ndarray
    external_supply: np.ndarray
    loss: np.ndarray


def simulate_exogenous(
    params: EconomyParams,
    borrow_demand,
    external_supply,
    z_borrow: np.ndarray,
    z_supply: np.ndarray,
    loss: np.ndarray,
) -> ExogenousPaths:
    """Simulate demand and outside supply for given diffusion shocks and losses."""
    n_paths, n_steps, n_venues = loss.shape
    demand = np.empty((n_paths, n_steps, n_venues))
    supply = np.empty((n_paths, n_steps, n_venues))
    d = np.broadcast_to(np.asarray(borrow_demand, dtype=float), (n_paths, n_venues))
    e = np.broadcast_to(np.asarray(external_supply, dtype=float), (n_paths, n_venues))
    for t in range(n_steps):
        demand[:, t] = d
        supply[:, t] = e
        d, e = exogenous_step(d, e, z_borrow[:, t], z_supply[:, t], loss[:, t], params)
    return ExogenousPaths(borrow_demand=demand, external_supply=supply, loss=loss)


@dataclass(frozen=True, eq=False)
class PlanningModel:
    """Scenario set over a holding horizon under one parameter set.

    ``demand``, ``supply`` and ``survival`` have shape ``(scenarios, samples,
    venues)`` at the sampled days; ``survival`` is the fraction of a position
    still standing at the start of that day. ``probabilities`` sum to 1.
    """

    name: str
    params: EconomyParams
    horizon_days: int
    demand: np.ndarray
    supply: np.ndarray
    survival: np.ndarray
    total_survival: np.ndarray
    step_weights: np.ndarray
    probabilities: np.ndarray

    @property
    def horizon_years(self) -> float:
        return self.horizon_days * self.params.dt

    @property
    def n_scenarios(self) -> int:
        return self.probabilities.shape[0]

    def growth_factors(self, positions) -> np.ndarray:
        """``(scenarios, venues)`` value at the horizon of 1 unit held in each venue.

        ``positions`` are the vault's holdings in currency units; they set the
        utilisation, and therefore the yield, that the vault's own capital earns.
        """
        a = self.params.arrays
        positions = np.asarray(positions, dtype=float)
        total = self.supply + positions * self.survival
        u = np.minimum(self.demand / total, 1.0)
        y = supply_yield(
            u,
            a.base_rate,
            a.slope_low,
            a.slope_high,
            a.kink,
            a.reserve_factor,
            a.incentive,
        )
        log_carry = np.einsum(
            "mtn,t->mn", np.log1p(y * self.params.dt), self.step_weights
        )
        return np.exp(log_carry) * self.total_survival


def build_planning_model(
    params: EconomyParams,
    borrow_demand,
    external_supply,
    shocks: Shocks,
    horizon_days: int,
    stride: int = 1,
    jump_sampling: str = "stratified",
    name: str = "base",
) -> PlanningModel:
    """Build the scenario set for a ``horizon_days`` hold from the current state.

    ``jump_sampling`` selects how loss events enter:

    * ``"sampled"``: events are drawn from the shocks' uniforms, exactly as in
      the step-by-step economy. Every path has probability ``1 / paths``.
    * ``"stratified"``: every diffusion path is combined with "no event" and
      with one event from each loss source, and each combination carries its
      exact probability. This removes sampling noise from rare events, which
      otherwise dominates tail estimates. Scenarios with two or more events
      are not represented; their probability is added to the single-event
      scenarios.
    """
    if horizon_days < 1 or stride < 1:
        raise ValueError("horizon_days and stride must be at least 1")
    window = shocks.window(horizon_days)
    n_paths = window.n_paths
    n_venues = params.n_venues

    if jump_sampling == "sampled":
        loss = loss_fractions(window.u_venue, window.u_factor, params)
        z_borrow, z_supply = window.z_borrow, window.z_supply
        probabilities = np.full(n_paths, 1.0 / n_paths)
    elif jump_sampling == "stratified":
        event_mass = params.source_intensities * horizon_days * params.dt
        total_mass = float(event_mass.sum())
        if total_mass > MAX_STRATIFIED_EVENT_MASS:
            raise ValueError(
                "loss events are too frequent over this horizon for stratified sampling; "
                "use jump_sampling='sampled'"
            )
        sources = np.flatnonzero(event_mass > 0)
        n_classes = 1 + sources.size
        loss = np.zeros((n_classes, n_paths, horizon_days, n_venues))
        # Spread event days evenly over the horizon across diffusion paths.
        event_day = (np.arange(n_paths) * horizon_days) // n_paths
        path_index = np.arange(n_paths)
        for c, source in enumerate(sources, start=1):
            loss[c, path_index, event_day, :] = params.source_losses[source]
        loss = loss.reshape(n_classes * n_paths, horizon_days, n_venues)
        z_borrow = np.tile(window.z_borrow, (n_classes, 1, 1))
        z_supply = np.tile(window.z_supply, (n_classes, 1, 1))

        p_none = float(np.exp(-total_mass))
        class_probability = np.empty(n_classes)
        class_probability[0] = p_none
        if sources.size:
            class_probability[1:] = (1.0 - p_none) * event_mass[sources] / total_mass
        probabilities = np.repeat(class_probability / n_paths, n_paths)
    else:
        raise ValueError("jump_sampling must be 'stratified' or 'sampled'")

    paths = simulate_exogenous(
        params, borrow_demand, external_supply, z_borrow, z_supply, loss
    )

    keep = 1.0 - paths.loss
    survival_after = np.cumprod(keep, axis=1)
    survival_before = np.concatenate(
        [np.ones_like(keep[:, :1]), survival_after[:, :-1]], axis=1
    )

    starts = np.arange(0, horizon_days, stride)
    lengths = np.minimum(stride, horizon_days - starts)
    sample_days = starts + (lengths - 1) // 2

    return PlanningModel(
        name=name,
        params=params,
        horizon_days=horizon_days,
        demand=np.ascontiguousarray(paths.borrow_demand[:, sample_days]),
        supply=np.ascontiguousarray(paths.external_supply[:, sample_days]),
        survival=np.ascontiguousarray(survival_before[:, sample_days]),
        total_survival=survival_after[:, -1],
        step_weights=lengths.astype(float),
        probabilities=probabilities,
    )
