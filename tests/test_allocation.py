import numpy as np
import pytest

from arcerius.policy.constraints import ExposureGroup, HardConstraints
from arcerius.quant.allocation.objective import AllocationObjective, ObjectiveConfig
from arcerius.quant.allocation.optimizer import OptimizerConfig, optimize_allocation
from arcerius.quant.risk.adversarial import (
    BASE_CASE,
    StressCase,
    adversarial_review,
    build_model_family,
    default_stress_family,
)
from arcerius.quant.routing.transaction_costs import CostModel
from arcerius.quant.simulation.environment import EconomyParams, VenueParams
from arcerius.quant.simulation.monte_carlo import build_planning_model, generate_shocks
from arcerius.quant.simulation.scenarios import GAMMA, base_constraints, base_params
from arcerius.quant.yield_models.utilization import KinkedRateModel

PARAMS = base_params()
LIMITS = base_constraints()
N, K = PARAMS.n_venues, PARAMS.n_factors
WEALTH = 5_000_000.0
HORIZON = 28


def base_state():
    return PARAMS.arrays.borrow_mean, PARAMS.arrays.supply_mean


def make_objective(
    config=None, positions=None, cases=(BASE_CASE,), wealth=WEALTH, gas=1.0, paths=64
):
    config = config or ObjectiveConfig()
    shocks = generate_shocks(paths, HORIZON, N, K, seed=7)
    models = build_model_family(PARAMS, *base_state(), shocks, HORIZON, cases, stride=7)
    positions = np.zeros(N) if positions is None else positions
    return AllocationObjective(models, wealth, positions, config, gas_multiplier=gas)


def deterministic_economy() -> EconomyParams:
    """Three venues below their kinks, with no noise, no losses and no costs."""

    def venue(name, base, slope, borrow, supply):
        return VenueParams(
            name=name,
            rate_model=KinkedRateModel(
                base, slope, 1.0, kink=0.90, reserve_factor=0.10
            ),
            cost_model=CostModel(),
            borrow_mean=borrow,
            supply_mean=supply,
            borrow_vol=0.0,
            supply_vol=0.0,
        )

    return EconomyParams(
        venues=(
            venue("a", 0.01, 0.06, 45_000_000.0, 60_000_000.0),
            venue("b", 0.02, 0.10, 14_000_000.0, 25_000_000.0),
            venue("c", 0.03, 0.12, 4_000_000.0, 8_000_000.0),
        )
    )


def test_optimum_equalises_marginal_productivity():
    """Deterministic, cost-free case: G_i'(q_i) = nu at every interior venue."""
    params = deterministic_economy()
    wealth = 20_000_000.0
    borrow, supply = params.arrays.borrow_mean, params.arrays.supply_mean
    shocks = generate_shocks(1, 1, 3, 0, seed=0)
    model = build_planning_model(params, borrow, supply, shocks, horizon_days=1)
    objective = AllocationObjective(
        [model], wealth, np.zeros(3), ObjectiveConfig(lam_cvar=0.0)
    )

    result = optimize_allocation(objective, HardConstraints.uniform(3))
    positions = result.weights[1:] * wealth

    assert result.traded
    assert np.all(result.weights[1:] > 0.05), "every venue should be interior"
    assert result.weights[0] == pytest.approx(0.0, abs=1e-6)
    marginal = np.array(
        [
            float(
                v.rate_model.marginal_productivity(borrow[i], supply[i], positions[i])
            )
            for i, v in enumerate(params.venues)
        ]
    )
    average = np.array(
        [
            float(v.rate_model.yield_after_deposit(borrow[i], supply[i], positions[i]))
            for i, v in enumerate(params.venues)
        ]
    )
    np.testing.assert_allclose(marginal, marginal.mean(), rtol=1e-3)
    # Average yields are not equalised: ranking by APY is a different rule.
    assert np.ptp(average) > 10 * np.ptp(marginal)


def test_returns_are_recomputed_for_the_vaults_own_size():
    weights = np.array([0.05, 0.15, 0.40, 0.40])
    small = make_objective(wealth=100_000.0).evaluate(weights)
    large = make_objective(wealth=50_000_000.0).evaluate(weights)
    assert large.growth < small.growth


def test_objective_terms_and_penalties():
    weights = np.array([0.05, 0.35, 0.30, 0.30])
    plain = make_objective(ObjectiveConfig(lam_cvar=0.0)).evaluate(weights)
    assert plain.total == pytest.approx(plain.growth)
    assert plain.cvar > 0 and plain.cost > 0

    risk_averse = make_objective(
        ObjectiveConfig(lam_cvar=0.5, lam_systemic=2.0)
    ).evaluate(weights)
    assert risk_averse.systemic > 0
    assert risk_averse.total == pytest.approx(
        risk_averse.growth - 0.5 * risk_averse.cvar - 2.0 * risk_averse.systemic
    )
    # All reserve: no return, no risk, no cost.
    idle = make_objective().evaluate(np.array([1.0, 0.0, 0.0, 0.0]))
    assert idle.total == pytest.approx(0.0, abs=1e-12)
    assert idle.cost == 0.0


def test_trading_costs_are_netted_from_returns():
    weights = np.array([0.05, 0.35, 0.30, 0.30])
    already_there = make_objective(positions=weights[1:] * WEALTH)
    from_cash = make_objective()
    assert already_there.trade_cost(weights) == 0.0
    cost = from_cash.trade_cost(weights)
    expected = sum(
        float(v.cost_model.cost(w * WEALTH)) for v, w in zip(PARAMS.venues, weights[1:])
    )
    assert cost == pytest.approx(expected)
    gap = already_there.evaluate(weights).growth - from_cash.evaluate(weights).growth
    assert gap == pytest.approx(cost / WEALTH, rel=1e-2)
    assert from_cash.trade_cost(weights, include_fixed=False) == pytest.approx(
        cost - 20.0
    )


def test_optimiser_respects_hard_limits_and_beats_simple_allocations():
    objective = make_objective()
    result = optimize_allocation(objective, LIMITS)

    assert LIMITS.is_feasible(result.weights)
    assert result.traded
    for simple in (
        [0.05, 0.50, 0.45, 0.00],
        [0.05, 0.35, 0.30, 0.30],
        [0.05, 0.35, 0.10, 0.50],
    ):
        assert LIMITS.is_feasible(simple)
        assert result.terms.total >= objective(np.array(simple)) - 1e-9


def test_higher_tail_aversion_reduces_exposure_to_the_riskiest_venue():
    bold = optimize_allocation(make_objective(ObjectiveConfig(lam_cvar=0.0)), LIMITS)
    cautious = optimize_allocation(
        make_objective(ObjectiveConfig(lam_cvar=0.5)), LIMITS
    )
    assert cautious.weights[1 + GAMMA] < bold.weights[1 + GAMMA]
    assert cautious.terms.cvar < bold.terms.cvar


def test_binding_group_cap_is_respected():
    tight = HardConstraints.uniform(
        3, 0.50, 0.05, (ExposureGroup("shared_oracle", (2, 3), 0.20),)
    )
    result = optimize_allocation(make_objective(ObjectiveConfig(lam_cvar=0.0)), tight)
    assert tight.is_feasible(result.weights)
    assert result.weights[2] + result.weights[3] == pytest.approx(0.20, abs=1e-6)


def test_no_trade_when_costs_outweigh_the_improvement():
    config = ObjectiveConfig()
    first = optimize_allocation(make_objective(config), LIMITS)
    # Start a little away from the optimum.
    nearby = LIMITS.project(first.weights + np.array([0.0, 0.01, -0.01, 0.0]))
    positions = nearby[1:] * WEALTH

    cheap = optimize_allocation(make_objective(config, positions), LIMITS)
    assert cheap.traded

    expensive = optimize_allocation(
        make_objective(config, positions, gas=10_000.0), LIMITS
    )
    assert not expensive.traded
    np.testing.assert_allclose(expensive.weights, nearby, atol=1e-12)
    assert expensive.terms.cost == 0.0


def test_breach_beyond_tolerance_forces_a_trade_even_when_costly():
    positions = np.array([0.20, 0.10, 0.65]) * WEALTH  # gamma far above its 50% cap
    result = optimize_allocation(
        make_objective(positions=positions, gas=10_000.0), LIMITS
    )
    assert result.traded
    assert LIMITS.is_feasible(result.weights)


def test_trapped_capital_relaxes_only_the_limit_it_breaches():
    positions = np.array([0.20, 0.10, 0.65]) * WEALTH
    trapped = np.array([0.0, 0.0, 0.0, 0.60])  # only 5% of NAV can leave gamma today
    result = optimize_allocation(
        make_objective(positions=positions), LIMITS, min_weights=trapped
    )
    assert result.weights[3] == pytest.approx(0.60, abs=1e-6)
    assert result.weights[0] >= LIMITS.min_reserve - 1e-9
    assert result.weights[1] <= 0.50 + 1e-9


def test_optimiser_is_deterministic():
    a = optimize_allocation(make_objective(), LIMITS, config=OptimizerConfig(seed=1))
    b = optimize_allocation(make_objective(), LIMITS, config=OptimizerConfig(seed=1))
    np.testing.assert_array_equal(a.weights, b.weights)


def test_stress_cases_transform_parameters():
    stressed = StressCase(
        "s",
        loss_intensity_scale=3.0,
        loss_severity_scale=2.0,
        borrow_scale=0.5,
        volatility_scale=2.0,
    ).apply(PARAMS)
    np.testing.assert_allclose(
        stressed.arrays.loss_intensity, 3 * PARAMS.arrays.loss_intensity
    )
    np.testing.assert_allclose(stressed.factor_intensity, 3 * PARAMS.factor_intensity)
    np.testing.assert_allclose(
        stressed.arrays.loss_severity, np.minimum(2 * PARAMS.arrays.loss_severity, 1.0)
    )
    np.testing.assert_allclose(
        stressed.arrays.borrow_mean, 0.5 * PARAMS.arrays.borrow_mean
    )
    np.testing.assert_allclose(stressed.arrays.borrow_vol, 2 * PARAMS.arrays.borrow_vol)
    # The original parameters are untouched.
    assert PARAMS.venues[0].loss_intensity == 0.005


def test_robust_objective_is_the_worst_case_over_the_family():
    weights = np.array([0.05, 0.35, 0.30, 0.30])
    family = default_stress_family()
    robust = make_objective(ObjectiveConfig(lam_cvar=0.1, lam_model=1.0), cases=family)
    terms = robust.evaluate(weights)
    cases = robust.case_terms(weights)

    assert [c.name for c in cases] == [c.name for c in family]
    assert terms.growth == pytest.approx(min(c.growth for c in cases))
    assert terms.cvar == pytest.approx(max(c.cvar for c in cases))
    assert terms.model_uncertainty == pytest.approx(np.std([c.growth for c in cases]))

    base = make_objective(ObjectiveConfig(lam_cvar=0.1)).evaluate(weights)
    assert cases[0].growth == pytest.approx(base.growth)
    assert terms.growth <= base.growth
    assert terms.cvar >= base.cvar
    assert terms.total < base.total


def test_adversarial_review_names_the_worst_cases_and_applies_the_limit():
    weights = np.array([0.05, 0.35, 0.30, 0.30])
    objective = make_objective(cases=default_stress_family())

    report = adversarial_review(weights, objective)
    assert report.approved and report.cvar_limit is None
    assert report.worst_growth_case != "base"
    assert report.worst_cvar_case in {"loss_events_x3", "losses_x1.5_severity"}
    assert report.robust_cvar == pytest.approx(max(c.cvar for c in report.cases))

    base_cvar = report.cases[0].cvar
    assert report.robust_cvar > base_cvar
    # A limit the base model passes but the stressed models do not.
    limit = 0.5 * (base_cvar + report.robust_cvar)
    assert not adversarial_review(weights, objective, cvar_limit=limit).approved
    assert adversarial_review(
        weights, objective, cvar_limit=report.robust_cvar * 1.01
    ).approved

    idle = adversarial_review(
        np.array([1.0, 0.0, 0.0, 0.0]), objective, cvar_limit=1e-9
    )
    assert idle.approved


def test_objective_rejects_inconsistent_inputs():
    shocks = generate_shocks(8, HORIZON, N, K, seed=0)
    short = build_planning_model(PARAMS, *base_state(), shocks, 14)
    long = build_planning_model(PARAMS, *base_state(), shocks, 28)
    with pytest.raises(ValueError):
        AllocationObjective([short, long], WEALTH, np.zeros(N))
    with pytest.raises(ValueError):
        AllocationObjective([], WEALTH, np.zeros(N))
    with pytest.raises(ValueError):
        AllocationObjective([short], 0.0, np.zeros(N))
