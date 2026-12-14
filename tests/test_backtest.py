import numpy as np
import pytest

from arcerius.accounting.fees import FeeSchedule
from arcerius.accounting.ledger import AccountType, from_units
from arcerius.accounting.nav import nav_units
from arcerius.backtest.metrics import (
    annualized_return,
    compare,
    max_drawdown,
    paired_block_bootstrap,
    sharpe_ratio,
    sortino_ratio,
    summarize,
)
from arcerius.backtest.policies import (
    CostAware,
    HighestApy,
    Observation,
    OptimizedAllocation,
    PassiveLending,
    Policy,
    default_policies,
    fill_by_rank,
)
from arcerius.backtest.runner import (
    EXECUTION_COSTS,
    INVESTOR_CAPITAL,
    MANAGEMENT_FEES,
    PERFORMANCE_FEES,
    PROTOCOL_LOSSES,
    YIELD_INCOME,
    BacktestConfig,
    apply_safety_kernel,
    run_backtest,
)
from arcerius.quant.simulation.environment import Event, EventKind
from arcerius.quant.simulation.monte_carlo import generate_shocks
from arcerius.quant.simulation.scenarios import (
    ALPHA,
    BETA,
    GAMMA,
    Scenario,
    base_constraints,
    base_params,
    build_scenario,
)

PARAMS = base_params()
LIMITS = base_constraints()
N, K = PARAMS.n_venues, PARAMS.n_factors


def short_scenario(name: str = "stable", n_days: int = 45, events=None) -> Scenario:
    base = build_scenario(name)
    return Scenario(
        base.name,
        base.description,
        base.params,
        base.constraints,
        tuple(e for e in base.events if e.day < n_days)
        if events is None
        else tuple(events),
        base.initial_wealth,
        n_days,
    )


def quiet_shocks(n_days: int, seed: int = 3, n_paths: int = 1):
    """Shocks with diffusion but no random loss events."""
    shocks = generate_shocks(n_paths, n_days, N, K, seed)
    shocks.u_venue[:] = 1.0
    shocks.u_factor[:] = 1.0
    return shocks


def observation(weights, yields, wealth=5_000_000.0, gas=1.0) -> Observation:
    weights = np.asarray(weights, dtype=float)
    positions = weights[1:] * wealth
    return Observation(
        day=0,
        wealth=wealth,
        weights=weights,
        positions=positions,
        yields=np.asarray(yields, dtype=float),
        borrow_demand=PARAMS.arrays.borrow_mean,
        external_supply=PARAMS.arrays.supply_mean,
        available_liquidity=positions,
        gas_multiplier=gas,
        params=PARAMS,
        constraints=LIMITS,
    )


ALL_CASH = [1.0, 0.0, 0.0, 0.0]


# ----- policies ---------------------------------------------------------------


def test_fill_by_rank_respects_caps_groups_and_reserve():
    # gamma first: 50% cap; beta is then limited by the 60% shared-oracle cap.
    np.testing.assert_allclose(
        fill_by_rank([GAMMA, BETA, ALPHA], LIMITS), [0.05, 0.35, 0.10, 0.50]
    )
    np.testing.assert_allclose(
        fill_by_rank([ALPHA, BETA, GAMMA], LIMITS), [0.05, 0.50, 0.45, 0.00]
    )
    for order in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
        assert LIMITS.is_feasible(fill_by_rank(order, LIMITS))


def test_passive_policy_deploys_once_and_ignores_caps():
    policy = PassiveLending(venue=ALPHA)
    assert not policy.enforce_constraints
    np.testing.assert_allclose(
        policy.decide(observation(ALL_CASH, [0.04, 0.07, 0.10])), [0.05, 0.95, 0.0, 0.0]
    )
    assert (
        policy.decide(observation([0.05, 0.95, 0.0, 0.0], [0.04, 0.07, 0.10])) is None
    )


def test_highest_apy_follows_the_advertised_ranking():
    policy = HighestApy()
    np.testing.assert_allclose(
        policy.decide(observation(ALL_CASH, [0.04, 0.07, 0.10])),
        [0.05, 0.35, 0.10, 0.50],
    )
    np.testing.assert_allclose(
        policy.decide(observation(ALL_CASH, [0.04, 0.10, 0.07])),
        [0.05, 0.35, 0.50, 0.10],
    )


def test_cost_aware_policy_has_a_no_trade_region():
    policy = CostAware(horizon_days=28, margin_multiple=1.0)
    held = [0.05, 0.35, 0.50, 0.10]  # what the ranking beta > gamma > alpha gives
    # A clear yield advantage for gamma justifies the switch.
    assert policy.decide(observation(held, [0.04, 0.07, 0.12])) is not None
    # A marginal advantage does not cover costs plus margin.
    assert policy.decide(observation(held, [0.04, 0.0700, 0.0705])) is None
    # A gas spike widens the no-trade region.
    modest = [0.04, 0.07, 0.11]
    assert policy.decide(observation(held, modest, wealth=100_000.0)) is not None
    assert policy.decide(observation(held, modest, wealth=100_000.0, gas=200.0)) is None
    # Already at target: nothing to do.
    assert policy.decide(observation(held, [0.04, 0.10, 0.07])) is None


def test_optimised_policy_returns_feasible_targets_and_can_hold():
    policy = OptimizedAllocation(n_paths=32)
    target = policy.decide(observation(ALL_CASH, [0.04, 0.07, 0.10]))
    assert target is not None and LIMITS.is_feasible(target)
    assert policy.last_result.traded
    # Re-deciding from the chosen book with very expensive gas: stay put.
    assert policy.decide(observation(target, [0.04, 0.07, 0.10], gas=10_000.0)) is None
    assert not policy.last_result.traded


def test_optimised_policy_plans_around_trapped_capital():
    policy = OptimizedAllocation(n_paths=32)
    obs = observation([0.05, 0.25, 0.10, 0.60], [0.04, 0.07, 0.10])
    stuck = Observation(
        **{**obs.__dict__, "available_liquidity": np.array([1e9, 1e9, 0.0])}
    )
    target = policy.decide(stuck)
    assert target is None or target[1 + GAMMA] >= 0.60 - 1e-6


# ----- safety kernel ----------------------------------------------------------


class Reckless(Policy):
    name = "reckless"

    def decide(self, obs):
        return np.array([0.0, 0.0, 0.0, 1.0])


def test_safety_kernel_projects_proposals_and_corrects_drift():
    scenario = short_scenario()
    feasible = np.array([0.05, 0.40, 0.30, 0.25])

    action, changed = apply_safety_kernel(
        np.array([0.0, 0.0, 0.0, 1.0]), feasible, scenario, Reckless(), 0.01
    )
    assert changed and LIMITS.is_feasible(action)

    action, changed = apply_safety_kernel(
        feasible, feasible, scenario, Reckless(), 0.01
    )
    assert not changed
    np.testing.assert_array_equal(action, feasible)

    # Holding is accepted within the drift tolerance and overridden beyond it.
    assert apply_safety_kernel(
        None, np.array([0.05, 0.505, 0.30, 0.145]), scenario, Reckless(), 0.01
    ) == (None, False)
    action, changed = apply_safety_kernel(
        None, np.array([0.05, 0.60, 0.20, 0.15]), scenario, Reckless(), 0.01
    )
    assert changed and LIMITS.is_feasible(action)

    # Exempt policies pass through untouched.
    wild = np.array([0.0, 1.0, 0.0, 0.0])
    action, changed = apply_safety_kernel(
        wild, feasible, scenario, PassiveLending(), 0.01
    )
    assert not changed and action is wild


def test_reckless_policy_never_breaches_limits_after_execution():
    scenario = short_scenario(n_days=30)
    result = run_backtest(scenario, Reckless(), quiet_shocks(30))
    assert result.kernel_interventions > 0
    # Weights can drift between decisions, but only within the tolerance.
    assert max(LIMITS.max_violation(w) for w in result.weights) < 0.01


# ----- accounting through a backtest -------------------------------------------


@pytest.mark.parametrize("policy", default_policies(), ids=lambda p: p.name)
@pytest.mark.parametrize(
    "scenario_name", ["stable", "liquidity_withdrawal", "large_deposit"]
)
def test_ledger_reconciles_and_balances(policy, scenario_name):
    scenario = short_scenario(scenario_name, n_days=90)
    shocks = generate_shocks(1, 90, N, K, seed=1)
    shocks.u_venue[0, 40, GAMMA] = 0.0  # make sure a loss event is journalled too
    # run_backtest raises ReconciliationError if the ledger ever drifts from the economy.
    result = run_backtest(scenario, policy, shocks)
    ledger = result.ledger

    assert ledger.trial_balance() == 0
    assert result.max_reconciliation_error < 1e-3
    assert from_units(nav_units(ledger)) == pytest.approx(result.nav[-1])

    # NAV equals capital paid in plus income minus every expense.
    paid_in = -ledger.balance(INVESTOR_CAPITAL)
    income = -ledger.balance(YIELD_INCOME)
    expenses = ledger.total(AccountType.EXPENSE)
    assert nav_units(ledger) == paid_in + income - expenses

    assert from_units(income) == pytest.approx(result.yield_income, abs=1e-3)
    assert from_units(ledger.balance(EXECUTION_COSTS)) == pytest.approx(
        result.execution_costs, abs=1e-3
    )
    assert from_units(ledger.balance(PROTOCOL_LOSSES)) == pytest.approx(
        result.protocol_losses, abs=1e-3
    )
    assert from_units(ledger.balance(MANAGEMENT_FEES)) == pytest.approx(
        result.management_fees
    )
    assert from_units(ledger.balance(PERFORMANCE_FEES)) == pytest.approx(
        result.performance_fees
    )
    assert result.protocol_losses > 0 or policy.name == "B0 passive"


def test_backtest_is_reproducible():
    scenario = short_scenario(n_days=45)
    shocks = generate_shocks(2, 45, N, K, seed=9)
    for policy_factory in (HighestApy, lambda: OptimizedAllocation(n_paths=32)):
        a = run_backtest(scenario, policy_factory(), shocks, path=1)
        b = run_backtest(
            scenario, policy_factory(), generate_shocks(2, 45, N, K, seed=9), path=1
        )
        np.testing.assert_array_equal(a.share_price, b.share_price)
        np.testing.assert_array_equal(a.weights, b.weights)
    other = run_backtest(scenario, HighestApy(), shocks, path=0)
    assert not np.array_equal(other.share_price, a.share_price)


def test_fees_reduce_investor_returns_but_not_strategy_returns():
    scenario = short_scenario(n_days=60)
    shocks = quiet_shocks(60)
    with_fees = run_backtest(
        scenario,
        HighestApy(),
        shocks,
        config=BacktestConfig(fees=FeeSchedule(0.01, 0.10)),
    )
    without = run_backtest(
        scenario, HighestApy(), shocks, config=BacktestConfig(fees=None)
    )

    assert without.management_fees == 0.0 and without.performance_fees == 0.0
    np.testing.assert_allclose(without.gross_returns, without.net_returns, atol=1e-12)
    assert with_fees.management_fees > 0 and with_fees.performance_fees > 0
    assert np.all(with_fees.net_returns <= with_fees.gross_returns + 1e-12)
    assert with_fees.share_price[-1] < without.share_price[-1]
    # Before-fee performance is the same strategy either way (fees shrink the reserve slightly).
    assert annualized_return(with_fees.gross_returns) == pytest.approx(
        annualized_return(without.gross_returns), abs=1e-4
    )

    # Management fee is about 1% a year of NAV; performance fee about 10% of the gain after it.
    assert with_fees.management_fees == pytest.approx(
        0.01 * with_fees.nav.mean() * 60 / 365, rel=1e-3
    )
    gain_before_performance_fee = (
        with_fees.nav[-1] - with_fees.nav[0] + with_fees.performance_fees
    )
    assert with_fees.performance_fees == pytest.approx(
        0.10 * gain_before_performance_fee, rel=1e-3
    )


def test_no_performance_fee_while_below_the_watermark():
    # A loss in the first month, then recovery that stays below the starting price.
    scenario = short_scenario(
        n_days=90, events=[Event(10, EventKind.LOSS, 0.50, ALPHA)]
    )
    result = run_backtest(scenario, PassiveLending(venue=ALPHA), quiet_shocks(90))
    assert result.share_price[-1] < 1.0
    assert result.performance_fees == 0.0
    assert result.management_fees > 0


def test_mid_run_deposit_does_not_move_the_share_price():
    events = [Event(20, EventKind.DEPOSIT, 45_000_000.0)]
    scenario = short_scenario(n_days=40, events=events)
    shocks = quiet_shocks(40)
    result = run_backtest(
        scenario, PassiveLending(), shocks, config=BacktestConfig(fees=None)
    )

    assert result.nav[21] / result.nav[20] == pytest.approx(10.0, rel=0.01)
    daily = np.diff(result.share_price) / result.share_price[:-1]
    # The deposit day looks like any other day apart from the cost of deploying the cash.
    assert abs(daily[20]) < 1.2e-4
    assert result.ledger.balance(INVESTOR_CAPITAL) == -50_000_000_000_000


def test_all_policies_see_identical_realised_paths():
    scenario = short_scenario(n_days=30)
    shocks = generate_shocks(1, 30, N, K, seed=4)
    shocks.u_venue[0, 12, BETA] = 0.0
    results = [run_backtest(scenario, p, shocks) for p in (HighestApy(), CostAware())]
    # Both hold beta on day 12 and both take the same fractional hit on it.
    for r in results:
        assert r.protocol_losses > 0
        assert np.argmin(r.gross_returns) == 12


def test_backtest_validates_shocks():
    scenario = short_scenario(n_days=30)
    with pytest.raises(ValueError):
        run_backtest(scenario, HighestApy(), generate_shocks(1, 10, N, K, seed=0))
    with pytest.raises(ValueError):
        run_backtest(
            scenario, HighestApy(), generate_shocks(1, 30, N, K, seed=0), path=3
        )


# ----- metrics ----------------------------------------------------------------


def test_return_and_drawdown_metrics():
    assert annualized_return(np.full(365, 0.0001)) == pytest.approx(1.0001**365 - 1)
    assert max_drawdown([1.0, 1.2, 0.9, 1.1, 1.3]) == pytest.approx(0.25)
    assert max_drawdown([1.0, 1.1, 1.2]) == 0.0


def test_sharpe_and_sortino():
    returns = np.array([0.01, -0.01, 0.02, 0.00, 0.01])
    assert sharpe_ratio(returns) == pytest.approx(
        returns.mean() / returns.std(ddof=1) * np.sqrt(365)
    )
    downside = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))
    assert sortino_ratio(returns) == pytest.approx(
        returns.mean() / downside * np.sqrt(365)
    )
    assert sortino_ratio(np.array([0.01, 0.02])) == float("inf")
    assert np.isnan(sharpe_ratio(np.array([0.01, 0.01])))
    # A higher risk-free rate lowers the ratio.
    assert sharpe_ratio(returns, risk_free_rate=0.05) < sharpe_ratio(returns)


def test_bootstrap_detects_a_real_difference_and_not_a_spurious_one():
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.001, size=(8, 180))

    real = paired_block_bootstrap(noise + 0.0005, seed=1)
    assert real.lower > 0 and real.p_value < 0.01
    assert real.lower < 0.0005 * 365 < real.upper
    assert real.mean == pytest.approx((noise + 0.0005).mean() * 365)

    null = paired_block_bootstrap(noise, seed=1)
    assert null.lower < 0 < null.upper
    assert 0.02 < null.p_value < 0.98


def test_bootstrap_interval_widens_with_serial_correlation():
    rng = np.random.default_rng(1)
    shocks = rng.normal(0.0, 0.001, size=(1, 400))
    persistent = np.cumsum(shocks, axis=1) * 0.1 + shocks  # strongly autocorrelated
    short_blocks = paired_block_bootstrap(persistent, block_length=1, seed=2)
    long_blocks = paired_block_bootstrap(persistent, block_length=40, seed=2)
    assert (long_blocks.upper - long_blocks.lower) > (
        short_blocks.upper - short_blocks.lower
    )


def test_bootstrap_is_reproducible_and_validates_input():
    data = np.random.default_rng(3).normal(size=(2, 50))
    assert paired_block_bootstrap(data, seed=5) == paired_block_bootstrap(data, seed=5)
    with pytest.raises(ValueError):
        paired_block_bootstrap(data, block_length=51)
    with pytest.raises(ValueError):
        paired_block_bootstrap(data, confidence=1.0)


def test_summary_and_comparison_across_paths():
    scenario = short_scenario(n_days=60)
    shocks = quiet_shocks(60, n_paths=3)
    passive = [
        run_backtest(scenario, PassiveLending(), shocks, path=p) for p in range(3)
    ]
    chaser = [run_backtest(scenario, HighestApy(), shocks, path=p) for p in range(3)]

    summary = summarize(chaser)
    assert summary.policy == "B1 highest APY" and summary.n_paths == 3
    assert summary.return_after_fees < summary.return_before_fees
    assert summary.loss_bps == 0.0
    assert summary.turnover > summarize(passive).turnover
    assert summary.cost_bps > summarize(passive).cost_bps
    # B1 fills gamma, beta and alpha to their caps, so its modelled loss is the weighted loss rate.
    assert summary.modelled_loss_bps > summarize(passive).modelled_loss_bps > 0

    interval = compare(chaser, passive, n_resamples=500)
    expected = (
        np.mean([c.gross_returns - p.gross_returns for c, p in zip(chaser, passive)])
        * 365
    )
    assert interval.mean == pytest.approx(expected)
    assert interval.lower <= interval.mean <= interval.upper

    after_fees = compare(chaser, passive, candidate_after_fees=True, n_resamples=500)
    assert after_fees.mean < interval.mean
    with pytest.raises(ValueError):
        compare(chaser, passive[:2])
    with pytest.raises(ValueError):
        summarize([])
