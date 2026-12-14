"""First-generation Arcerius Capital Allocation Functional (Frameworks I and IV).

For an allocation ``w`` held over the planning horizon::

    J(w) = min_f E_f[log(1 + R(w))]          expected log growth, worst model
           - lam_cvar     * max_f CVaR_f(-R(w))   tail loss, worst model
           - lam_systemic * e(w)' Omega e(w) * H  shared-dependency concentration
           - lam_model    * std_f E_f[log(1 + R(w))]   disagreement between models

``f`` ranges over the planning models supplied (one model means no robustness
and no model-uncertainty term). ``R(w)`` is recomputed for every ``w``: the
vault's own capital moves utilisation, so scenario returns are not a fixed
input. The cost of trading from the current positions to ``w`` is netted off
inside ``R(w)``.

The penalties overlap: simulated loss events already reduce expected log
growth and raise CVaR, and factor events also drive the systemic term. The
weights must be calibrated with that in mind.

Hard limits are not part of this objective; see ``arcerius.policy.constraints``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from arcerius.quant.risk.cvar import weighted_tail_mean
from arcerius.quant.risk.dependencies import systemic_penalty
from arcerius.quant.routing.transaction_costs import leg_costs
from arcerius.quant.simulation.monte_carlo import PlanningModel


@dataclass(frozen=True)
class ObjectiveConfig:
    alpha: float = 0.95
    lam_cvar: float = 0.1
    lam_systemic: float = 0.0
    lam_model: float = 0.0
    min_trade: float = 1.0


@dataclass(frozen=True)
class CaseTerms:
    """Expected log growth and CVaR of the horizon loss under one model."""

    name: str
    growth: float
    cvar: float


@dataclass(frozen=True)
class ObjectiveTerms:
    """Breakdown of ``J(w)``. Growth and risk terms are over the horizon; cost is in currency."""

    total: float
    growth: float
    cvar: float
    systemic: float
    model_uncertainty: float
    cost: float


class AllocationObjective:
    """``J(w)`` for one decision: fixed state, fixed scenarios, varying weights.

    ``models[0]`` is the base model; its parameters supply trading costs and
    the dependency structure. All models must share one horizon.
    """

    def __init__(
        self,
        models: Sequence[PlanningModel],
        wealth: float,
        current_positions,
        config: ObjectiveConfig = ObjectiveConfig(),
        gas_multiplier: float = 1.0,
    ) -> None:
        if not models:
            raise ValueError("at least one planning model is required")
        if wealth <= 0:
            raise ValueError("wealth must be positive")
        if len({m.horizon_days for m in models}) != 1:
            raise ValueError("all planning models must share one horizon")
        self.models = tuple(models)
        self.params = self.models[0].params
        self.wealth = float(wealth)
        self.current_positions = np.asarray(current_positions, dtype=float)
        if self.current_positions.shape != (self.params.n_venues,):
            raise ValueError("current_positions needs one entry per venue")
        if not 0.0 < config.alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.config = config
        self.gas_multiplier = float(gas_multiplier)
        self.n_evaluations = 0

    @property
    def horizon_years(self) -> float:
        return self.models[0].horizon_years

    @property
    def current_weights(self) -> np.ndarray:
        venues = self.current_positions / self.wealth
        return np.concatenate([[1.0 - venues.sum()], venues])

    def trade_cost(self, weights, include_fixed: bool = True) -> float:
        """Cost in currency of trading from the current positions to ``weights``."""
        a = self.params.arrays
        trades = (
            np.asarray(weights, dtype=float)[1:] * self.wealth - self.current_positions
        )
        return float(
            leg_costs(
                trades,
                a.cost_fixed,
                a.cost_proportional,
                a.cost_impact,
                a.cost_exponent,
                fixed_multiplier=self.gas_multiplier,
                min_trade=self.config.min_trade,
                include_fixed=include_fixed,
            ).sum()
        )

    def scenario_returns(
        self, weights, model: PlanningModel, include_fixed: bool = True
    ) -> np.ndarray:
        """Horizon return of the vault on every scenario of ``model``, net of trading costs."""
        return self._returns(
            np.asarray(weights, dtype=float),
            model,
            self.trade_cost(weights, include_fixed),
        )

    def _returns(self, w: np.ndarray, model: PlanningModel, cost: float) -> np.ndarray:
        growth = model.growth_factors(w[1:] * self.wealth)
        return w[0] + growth @ w[1:] - cost / self.wealth - 1.0

    def case_terms(self, weights, include_fixed: bool = True) -> tuple[CaseTerms, ...]:
        """Growth and tail loss under each planning model."""
        return self._case_terms(
            np.asarray(weights, dtype=float), self.trade_cost(weights, include_fixed)
        )

    def _case_terms(self, w: np.ndarray, cost: float) -> tuple[CaseTerms, ...]:
        terms = []
        for model in self.models:
            returns = self._returns(w, model, cost)
            growth = float(
                model.probabilities @ np.log1p(np.maximum(returns, -1.0 + 1e-12))
            )
            tail = weighted_tail_mean(-returns, model.probabilities, self.config.alpha)
            terms.append(CaseTerms(model.name, growth, tail))
        return tuple(terms)

    def evaluate(self, weights, include_fixed: bool = True) -> ObjectiveTerms:
        self.n_evaluations += 1
        w = np.asarray(weights, dtype=float)
        cost = self.trade_cost(w, include_fixed)
        cases = self._case_terms(w, cost)
        growths = np.array([c.growth for c in cases])
        growth = float(growths.min())
        tail = max(c.cvar for c in cases)
        disagreement = float(growths.std()) if len(cases) > 1 else 0.0

        config = self.config
        systemic = 0.0
        if config.lam_systemic and self.params.n_factors:
            systemic = (
                systemic_penalty(
                    w[1:], self.params.dependency, self.params.factor_covariance
                )
                * self.horizon_years
            )
        total = (
            growth
            - config.lam_cvar * tail
            - config.lam_systemic * systemic
            - config.lam_model * disagreement
        )
        return ObjectiveTerms(
            total=total,
            growth=growth,
            cvar=tail,
            systemic=systemic,
            model_uncertainty=disagreement,
            cost=cost,
        )

    def __call__(self, weights) -> float:
        return self.evaluate(weights).total
