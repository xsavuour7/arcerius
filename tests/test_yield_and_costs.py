import numpy as np
import pytest

from arcerius.quant.routing.transaction_costs import (
    CostModel,
    break_even_horizon,
    leg_costs,
    rebalance_value,
    required_spread,
    should_rebalance,
)
from arcerius.quant.yield_models.utilization import KinkedRateModel, utilization

# The theory document's illustrative market: 10% reserve factor, 80% kink.
MODEL = KinkedRateModel(
    base_rate=0.02, slope_low=0.10, slope_high=1.00, kink=0.80, reserve_factor=0.10
)
SUPPLY = 10_000_000.0
BORROW = 8_000_000.0


def test_yield_compression_worked_example():
    before = float(MODEL.yield_after_deposit(BORROW, SUPPLY, 0.0))
    after = float(MODEL.yield_after_deposit(BORROW, SUPPLY, 2_000_000.0))
    income = float(MODEL.income(BORROW, SUPPLY, 2_000_000.0))

    assert before == pytest.approx(0.0720, abs=1e-12)
    assert after == pytest.approx(0.0520, abs=1e-12)
    assert income == pytest.approx(104_000.0, abs=1e-6)


def test_borrow_rate_is_continuous_and_steeper_above_kink():
    eps = 1e-9
    below = float(MODEL.borrow_rate(MODEL.kink - eps))
    above = float(MODEL.borrow_rate(MODEL.kink + eps))
    assert above == pytest.approx(below, abs=1e-6)
    assert float(MODEL.borrow_rate(0.9)) == pytest.approx(
        0.02 + 0.10 * 0.8 + 1.00 * 0.1
    )


def test_utilization_is_capped_and_handles_empty_pool():
    assert float(utilization(12.0, 10.0)) == 1.0
    assert float(utilization(5.0, 0.0)) == 0.0
    np.testing.assert_allclose(utilization([1.0, 3.0], [2.0, 4.0]), [0.5, 0.75])


@pytest.mark.parametrize("deposit", [0.0, 500_000.0, 2_000_000.0, 6_000_000.0])
@pytest.mark.parametrize("borrow", [6_000_000.0, 8_000_000.0, 9_500_000.0])
def test_marginal_productivity_matches_numerical_derivative(deposit, borrow):
    step = 1.0
    numeric = (
        float(MODEL.income(borrow, SUPPLY, deposit + step))
        - float(MODEL.income(borrow, SUPPLY, deposit))
    ) / step
    analytic = float(MODEL.marginal_productivity(borrow, SUPPLY, deposit + step / 2))
    assert analytic == pytest.approx(numeric, rel=1e-5)


def test_marginal_yield_is_below_average_yield_and_yield_falls_with_size():
    deposits = np.linspace(100_000.0, 5_000_000.0, 20)
    average = MODEL.yield_after_deposit(BORROW, SUPPLY, deposits)
    marginal = MODEL.marginal_productivity(BORROW, SUPPLY, deposits)
    assert np.all(marginal < average)
    assert np.all(np.diff(average) < 0)


def test_rate_model_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        KinkedRateModel(0.0, 0.1, 0.05, 0.8)
    with pytest.raises(ValueError):
        KinkedRateModel(0.0, 0.1, 0.5, 1.2)


def test_rebalancing_worked_example():
    horizon = 14 / 365
    net = rebalance_value(100_000.0, 0.03, horizon, 100.0)
    break_even_days = break_even_horizon(100_000.0, 0.03, 100.0) * 365

    assert net == pytest.approx(15.07, abs=0.005)
    assert break_even_days == pytest.approx(12.2, abs=0.05)
    assert should_rebalance(100_000.0, 0.03, horizon, 100.0)


def test_no_trade_region():
    horizon = 14 / 365
    threshold = required_spread(100_000.0, horizon, 100.0)
    assert threshold == pytest.approx(100.0 / (100_000.0 * horizon))
    assert not should_rebalance(100_000.0, threshold * 0.99, horizon, 100.0)
    assert should_rebalance(100_000.0, threshold * 1.01, horizon, 100.0)
    # A safety margin widens the no-trade region.
    assert not should_rebalance(
        100_000.0, threshold * 1.01, horizon, 100.0, margin=50.0
    )
    assert break_even_horizon(100_000.0, -0.01, 100.0) == float("inf")


def test_cost_model_components():
    model = CostModel(
        fixed=5.0, proportional=0.0002, impact_coefficient=1e-7, impact_exponent=1.5
    )
    assert float(model.cost(0.0)) == 0.0
    assert float(model.cost(1_000_000.0)) == pytest.approx(5.0 + 200.0 + 100.0)
    assert float(model.cost(1_000_000.0, fixed_multiplier=10.0)) == pytest.approx(
        50.0 + 200.0 + 100.0
    )


def test_leg_costs_skip_dust_and_can_exclude_fixed():
    costs = leg_costs(
        [0.5, -1_000.0],
        fixed=5.0,
        proportional=0.001,
        impact_coefficient=0.0,
        impact_exponent=1.5,
        min_trade=1.0,
    )
    np.testing.assert_allclose(costs, [0.0, 6.0])
    smooth = leg_costs([1_000.0], 5.0, 0.001, 0.0, 1.5, include_fixed=False)
    np.testing.assert_allclose(smooth, [1.0])
