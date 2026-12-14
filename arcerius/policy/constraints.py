"""Hard allocation limits, checked separately from any objective (Framework VII).

These are the guardrails a user sets once: a cap per venue, caps on groups of
venues that share a dependency, and a minimum idle reserve. They are
deterministic functions of the weights, so they can be verified without a
model. Estimated quantities such as drawdown or CVaR are not hard constraints.

Weight vectors have length ``N + 1``; index 0 is the idle reserve, which is the
fallback asset and is never capped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

RESERVE = 0


@dataclass(frozen=True)
class ExposureGroup:
    """A cap on the combined weight of venues that share a dependency."""

    name: str
    members: tuple[int, ...]
    cap: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "members", tuple(int(m) for m in self.members))
        if not self.members or min(self.members) < 1:
            raise ValueError("group members must be venue indices (1 or greater)")
        if len(set(self.members)) != len(self.members):
            raise ValueError("group members must be distinct")
        if not 0.0 <= self.cap <= 1.0:
            raise ValueError("group cap must lie in [0, 1]")


@dataclass(frozen=True)
class HardConstraints:
    """Per-venue caps, group caps and a reserve floor.

    ``max_venue_weight`` has one entry per venue (reserve excluded).
    """

    max_venue_weight: tuple[float, ...]
    min_reserve: float = 0.0
    groups: tuple[ExposureGroup, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_venue_weight", tuple(float(c) for c in self.max_venue_weight)
        )
        object.__setattr__(self, "groups", tuple(self.groups))
        if not self.max_venue_weight:
            raise ValueError("at least one venue cap is required")
        if any(not 0.0 <= c <= 1.0 for c in self.max_venue_weight):
            raise ValueError("venue caps must lie in [0, 1]")
        if not 0.0 <= self.min_reserve <= 1.0:
            raise ValueError("min_reserve must lie in [0, 1]")
        for group in self.groups:
            if max(group.members) > self.n_venues:
                raise ValueError(
                    f"group {group.name!r} refers to a venue that does not exist"
                )

    @classmethod
    def uniform(
        cls,
        n_venues: int,
        max_venue_weight: float = 1.0,
        min_reserve: float = 0.0,
        groups: tuple[ExposureGroup, ...] = (),
    ) -> HardConstraints:
        return cls((max_venue_weight,) * n_venues, min_reserve, groups)

    @property
    def n_venues(self) -> int:
        return len(self.max_venue_weight)

    @property
    def venue_caps(self) -> np.ndarray:
        return np.array(self.max_venue_weight)

    def _check_shape(self, weights) -> np.ndarray:
        w = np.asarray(weights, dtype=float)
        if w.shape != (self.n_venues + 1,):
            raise ValueError(f"weights must have length {self.n_venues + 1}")
        if not np.all(np.isfinite(w)):
            raise ValueError("weights must be finite")
        return w

    def breaches(self, weights) -> dict[str, float]:
        """Amount by which each limit is exceeded (only limits that are)."""
        w = self._check_shape(weights)
        found: dict[str, float] = {}

        def record(name: str, excess: float) -> None:
            if excess > 0:
                found[name] = float(excess)

        record("weights sum to 1", abs(w.sum() - 1.0))
        record("no negative weights", float(np.max(-w)))
        record("reserve floor", self.min_reserve - w[RESERVE])
        for i, cap in enumerate(self.max_venue_weight, start=1):
            record(f"venue {i} cap", w[i] - cap)
        for group in self.groups:
            record(f"group {group.name} cap", w[list(group.members)].sum() - group.cap)
        return found

    def max_violation(self, weights) -> float:
        return max(self.breaches(weights).values(), default=0.0)

    def is_feasible(self, weights, tol: float = 1e-9) -> bool:
        return self.max_violation(weights) <= tol

    def repair(self, weights) -> np.ndarray:
        """Deterministically shrink venue weights until every limit holds.

        Venues are clipped to their caps, over-limit groups and then the whole
        book are scaled down, and whatever is left goes to the reserve. The
        result is always feasible but is not the nearest feasible point.
        """
        w = self._check_shape(weights)
        venues = np.clip(w[1:], 0.0, self.venue_caps)
        for group in self.groups:
            members = [m - 1 for m in group.members]
            total = venues[members].sum()
            if total > group.cap:
                venues[members] *= group.cap / total
        investable = 1.0 - self.min_reserve
        total = venues.sum()
        if total > investable:
            venues *= investable / total
        return np.concatenate([[1.0 - venues.sum()], venues])

    def project(self, weights) -> np.ndarray:
        """Closest allocation that satisfies every limit (Euclidean distance).

        Solves ``min ||a - a_proposed||^2`` over the feasible set, then applies
        ``repair`` so the result holds the limits to floating-point precision
        rather than to solver tolerance. Raises ``ValueError`` for non-finite
        input: such a proposal is rejected, not repaired.
        """
        w = self._check_shape(weights)
        if self.is_feasible(w, tol=1e-12):
            return w.copy()

        start = self.repair(w)
        bounds = [(self.min_reserve, 1.0)] + [
            (0.0, cap) for cap in self.max_venue_weight
        ]
        constraints = [
            {
                "type": "eq",
                "fun": lambda x: x.sum() - 1.0,
                "jac": lambda x: np.ones_like(x),
            }
        ]
        for group in self.groups:
            members = list(group.members)
            gradient = np.zeros(self.n_venues + 1)
            gradient[members] = -1.0
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda x, m=members, cap=group.cap: cap - x[m].sum(),
                    "jac": lambda x, g=gradient: g,
                }
            )
        result = minimize(
            lambda x: 0.5 * np.sum((x - w) ** 2),
            start,
            jac=lambda x: x - w,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 200},
        )
        if not result.success or not np.all(np.isfinite(result.x)):
            return start
        candidate = self.repair(result.x)
        # Keep whichever feasible point is closer to the proposal.
        if np.sum((candidate - w) ** 2) <= np.sum((start - w) ** 2):
            return candidate
        return start
