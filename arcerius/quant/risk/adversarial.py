"""Adversarial evaluation over a finite family of stressed models (Framework IV).

The theory asks for the worst case over a Wasserstein ball of distributions.
v0.1 replaces that ball with a short, named list of stressed parameter sets:
loss events more frequent, losses more severe, borrowing demand lower, markets
more volatile. The worst case is then a minimum over the list.

This is a deliberate simplification. It only protects against the stresses
that are listed, and the list is a judgement, not an estimate of plausible
model error.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from arcerius.quant.allocation.objective import AllocationObjective, CaseTerms
from arcerius.quant.simulation.environment import EconomyParams
from arcerius.quant.simulation.monte_carlo import (
    PlanningModel,
    Shocks,
    build_planning_model,
)


@dataclass(frozen=True)
class StressCase:
    """Multipliers applied to the believed parameters to form one adverse model."""

    name: str
    loss_intensity_scale: float = 1.0
    loss_severity_scale: float = 1.0
    borrow_scale: float = 1.0
    volatility_scale: float = 1.0

    def apply(self, params: EconomyParams) -> EconomyParams:
        venues = tuple(
            replace(
                v,
                loss_intensity=v.loss_intensity * self.loss_intensity_scale,
                loss_severity=min(v.loss_severity * self.loss_severity_scale, 1.0),
                borrow_mean=v.borrow_mean * self.borrow_scale,
                borrow_vol=v.borrow_vol * self.volatility_scale,
                supply_vol=v.supply_vol * self.volatility_scale,
            )
            for v in params.venues
        )
        return EconomyParams(
            venues=venues,
            dependency=params.dependency,
            factor_intensity=params.factor_intensity * self.loss_intensity_scale,
            factor_severity=np.minimum(
                params.factor_severity * self.loss_severity_scale, 1.0
            ),
            dt=params.dt,
        )


BASE_CASE = StressCase("base")


def default_stress_family() -> tuple[StressCase, ...]:
    """The base model followed by four single-factor stresses."""
    return (
        BASE_CASE,
        StressCase("loss_events_x3", loss_intensity_scale=3.0),
        StressCase("losses_x1.5_severity", loss_severity_scale=1.5),
        StressCase("borrow_demand_-25%", borrow_scale=0.75),
        StressCase("volatility_x2", volatility_scale=2.0),
    )


def build_model_family(
    params: EconomyParams,
    borrow_demand,
    external_supply,
    shocks: Shocks,
    horizon_days: int,
    cases: Sequence[StressCase] = (BASE_CASE,),
    stride: int = 1,
    jump_sampling: str = "stratified",
) -> list[PlanningModel]:
    """One planning model per stress case, all driven by the same shocks.

    A borrowing-demand stress applies to today's demand as well as its
    long-run mean, so it bites over a short horizon.
    """
    if not cases:
        raise ValueError("at least one case is required")
    borrow_demand = np.asarray(borrow_demand, dtype=float)
    return [
        build_planning_model(
            case.apply(params),
            borrow_demand * case.borrow_scale,
            external_supply,
            shocks,
            horizon_days,
            stride=stride,
            jump_sampling=jump_sampling,
            name=case.name,
        )
        for case in cases
    ]


@dataclass(frozen=True)
class AdversarialReport:
    """What the stress family says about one proposed allocation."""

    cases: tuple[CaseTerms, ...]
    worst_growth_case: str
    worst_cvar_case: str
    robust_growth: float
    robust_cvar: float
    cvar_limit: float | None
    approved: bool


def adversarial_review(
    weights,
    objective: AllocationObjective,
    cvar_limit: float | None = None,
) -> AdversarialReport:
    """Search the objective's model family for the cases in which ``weights`` fares worst.

    With ``cvar_limit`` set, the proposal is approved only if the worst-case
    tail loss stays within it: ``max_f CVaR_f(L(w)) <= limit``. This is a
    model-based estimate, not a guarantee.
    """
    cases = objective.case_terms(weights)
    worst_growth = min(cases, key=lambda c: c.growth)
    worst_cvar = max(cases, key=lambda c: c.cvar)
    approved = cvar_limit is None or worst_cvar.cvar <= cvar_limit
    return AdversarialReport(
        cases=cases,
        worst_growth_case=worst_growth.name,
        worst_cvar_case=worst_cvar.name,
        robust_growth=worst_growth.growth,
        robust_cvar=worst_cvar.cvar,
        cvar_limit=cvar_limit,
        approved=approved,
    )
