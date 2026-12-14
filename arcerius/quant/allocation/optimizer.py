"""Constrained maximisation of the allocation objective.

Endogenous yields make the objective non-concave near utilisation kinks, and
fixed transaction costs make it discontinuous, so no convex solver applies.
The approach here is:

1. Maximise the objective without fixed costs by SLSQP from several starting
   points (the problem is smooth almost everywhere once fixed costs are out).
2. Score the candidates with fixed costs included and keep the best.
3. Cancel individual trades whose fixed cost is not worth paying.
4. Compare with not trading at all, which gives the no-trade region.

Steps 3 and 4 are a heuristic for what is strictly a mixed-integer problem.
The result is a good feasible allocation, not a certified global optimum.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from arcerius.policy.constraints import HardConstraints
from arcerius.quant.allocation.objective import AllocationObjective, ObjectiveTerms

_TOL = 1e-9


@dataclass(frozen=True)
class OptimizerConfig:
    n_starts: int = 5
    max_iterations: int = 100
    ftol: float = 1e-10
    seed: int = 0
    # Not trading is allowed while existing breaches of the hard limits (from
    # market drift) stay within this weight. Beyond it a trade is forced.
    hold_tolerance: float = 0.01


@dataclass(frozen=True)
class AllocationResult:
    """Chosen allocation. ``traded`` is False when holding the current book is best."""

    weights: np.ndarray
    terms: ObjectiveTerms
    traded: bool
    hold_terms: ObjectiveTerms
    n_evaluations: int


class _Feasible:
    """Bounds and group caps for one solve, relaxed only where capital is trapped."""

    def __init__(self, constraints: HardConstraints, min_weights) -> None:
        n = constraints.n_venues + 1
        lower = np.concatenate([[constraints.min_reserve], np.zeros(n - 1)])
        upper = np.concatenate([[1.0], constraints.venue_caps])
        if min_weights is not None:
            trapped = np.clip(np.asarray(min_weights, dtype=float), 0.0, 1.0)
            if trapped.shape != (n,):
                raise ValueError(
                    "min_weights must have one entry per venue plus the reserve"
                )
            lower[1:] = np.maximum(lower[1:], trapped[1:])
            upper = np.maximum(upper, lower)
            # Trapped capital can make the reserve floor unreachable for now.
            lower[0] = max(min(lower[0], 1.0 - lower[1:].sum()), 0.0)
        self.lower = lower
        self.upper = upper
        self.groups = [
            (list(g.members), max(g.cap, float(lower[list(g.members)].sum())))
            for g in constraints.groups
        ]

    def contains(self, w: np.ndarray, tol: float = _TOL) -> bool:
        if (
            abs(w.sum() - 1.0) > tol
            or np.any(w < self.lower - tol)
            or np.any(w > self.upper + tol)
        ):
            return False
        return all(w[members].sum() <= cap + tol for members, cap in self.groups)

    def clean(self, x: np.ndarray) -> np.ndarray:
        """Remove solver tolerance: clip to bounds and shrink towards the lower bounds."""
        venues = np.clip(x[1:], self.lower[1:], self.upper[1:])
        floor = self.lower[1:]

        def shrink(index, excess: float) -> None:
            free = venues[index] - floor[index]
            if excess > 0 and free.sum() > 0:
                venues[index] -= free * min(1.0, excess / free.sum())

        for members, cap in self.groups:
            index = [m - 1 for m in members]
            shrink(index, venues[index].sum() - cap)
        shrink(slice(None), venues.sum() - (1.0 - self.lower[0]))
        return np.concatenate([[1.0 - venues.sum()], venues])

    def scipy_constraints(self) -> list[dict]:
        n = self.lower.size
        constraints = [
            {"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones(n)}
        ]
        for members, cap in self.groups:
            gradient = np.zeros(n)
            gradient[members] = -1.0
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda x, m=members, c=cap: c - x[m].sum(),
                    "jac": lambda x, g=gradient: g,
                }
            )
        return constraints


def _starting_points(
    feasible: _Feasible, current, n_starts: int, seed: int
) -> list[np.ndarray]:
    n = feasible.lower.size
    starts: list[np.ndarray] = [current]
    spread = np.concatenate(
        [[feasible.lower[0]], np.full(n - 1, (1.0 - feasible.lower[0]) / (n - 1))]
    )
    starts.append(spread)
    for i in range(1, n):
        corner = np.zeros(n)
        corner[0] = feasible.lower[0]
        corner[i] = 1.0 - feasible.lower[0]
        starts.append(corner)
    rng = np.random.default_rng(seed)
    while len(starts) < n_starts:
        draw = rng.dirichlet(np.ones(n))
        starts.append(draw)
    return [feasible.clean(s) for s in starts[:n_starts]]


def _cancel_unprofitable_trades(
    weights: np.ndarray,
    value: float,
    current: np.ndarray,
    objective: AllocationObjective,
    feasible: _Feasible,
) -> tuple[np.ndarray, float]:
    """Greedily cancel single venue trades while doing so raises the objective."""
    min_weight_change = objective.config.min_trade / objective.wealth
    while True:
        best_candidate, best_value = None, value
        for i in range(1, weights.size):
            if abs(weights[i] - current[i]) <= min_weight_change:
                continue
            candidate = weights.copy()
            candidate[0] += candidate[i] - current[i]
            candidate[i] = current[i]
            if not feasible.contains(candidate):
                continue
            candidate_value = objective.evaluate(candidate).total
            if candidate_value > best_value:
                best_candidate, best_value = candidate, candidate_value
        if best_candidate is None:
            return weights, value
        weights, value = best_candidate, best_value


def optimize_allocation(
    objective: AllocationObjective,
    constraints: HardConstraints,
    min_weights=None,
    config: OptimizerConfig = OptimizerConfig(),
) -> AllocationResult:
    """Best allocation found within the hard limits.

    The current book is taken from the objective, so "do not trade" is always
    one of the options compared. ``min_weights`` are weights that cannot be
    reduced right now (capital that cannot be withdrawn); limits they breach
    are relaxed to the trapped amount.
    """
    feasible = _Feasible(constraints, min_weights)
    current = objective.current_weights
    scale = (
        1.0 / objective.horizon_years
    )  # annualise so tolerances are horizon-independent

    def negative_smooth_objective(x: np.ndarray) -> float:
        return -scale * objective.evaluate(x, include_fixed=False).total

    bounds = list(zip(feasible.lower, feasible.upper))
    scipy_constraints = feasible.scipy_constraints()

    best_weights, best_value = None, -np.inf
    for start in _starting_points(feasible, current, config.n_starts, config.seed):
        with warnings.catch_warnings():
            # SLSQP may step marginally outside the bounds and clip; that is harmless here.
            warnings.filterwarnings("ignore", message="Values in x were outside bounds")
            result = minimize(
                negative_smooth_objective,
                start,
                method="SLSQP",
                bounds=bounds,
                constraints=scipy_constraints,
                options={"ftol": config.ftol, "maxiter": config.max_iterations},
            )
        for point in (result.x, start):
            if not np.all(np.isfinite(point)):
                continue
            candidate = feasible.clean(point)
            if not feasible.contains(candidate):
                continue
            value = objective.evaluate(candidate).total
            if value > best_value:
                best_weights, best_value = candidate, value

    if best_weights is None:
        raise RuntimeError("no feasible allocation found")

    best_weights, best_value = _cancel_unprofitable_trades(
        best_weights, best_value, current, objective, feasible
    )
    # Trades below the minimum size are never executed, so they are not trades.
    dust = (
        np.abs(best_weights - current) * objective.wealth <= objective.config.min_trade
    )
    dust[0] = False
    if dust[1:].any():
        best_weights = best_weights.copy()
        best_weights[dust] = current[dust]
        best_weights[0] = 1.0 - best_weights[1:].sum()
        best_value = objective.evaluate(best_weights).total
    nothing_to_trade = bool(dust[1:].all())

    hold_terms = objective.evaluate(current)
    hold_allowed = constraints.max_violation(current) <= config.hold_tolerance
    if nothing_to_trade or (hold_allowed and hold_terms.total >= best_value):
        return AllocationResult(
            current.copy(), hold_terms, False, hold_terms, objective.n_evaluations
        )

    return AllocationResult(
        weights=best_weights,
        terms=objective.evaluate(best_weights),
        traded=True,
        hold_terms=hold_terms,
        n_evaluations=objective.n_evaluations,
    )
