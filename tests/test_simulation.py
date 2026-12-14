import numpy as np
import pytest

from arcerius.quant.simulation.environment import (
    Event,
    EventKind,
    LendingEconomy,
    loss_fractions,
)
from arcerius.quant.simulation.monte_carlo import build_planning_model, generate_shocks
from arcerius.quant.simulation.scenarios import (
    ALPHA,
    BETA,
    GAMMA,
    SCENARIOS,
    base_params,
    build_scenario,
)

PARAMS = base_params()
N, K = PARAMS.n_venues, PARAMS.n_factors
NO_EVENT_U = np.ones(N), np.ones(K)


def quiet_step(env: LendingEconomy):
    """One day with no diffusion and no loss events."""
    return env.step_day(*NO_EVENT_U, np.zeros(N), np.zeros(N))


def funded_economy(wealth: float = 5_000_000.0) -> LendingEconomy:
    env = LendingEconomy(PARAMS)
    env.deposit(wealth)
    return env


def test_shocks_are_reproducible_and_seed_dependent():
    a = generate_shocks(4, 10, N, K, seed=3)
    b = generate_shocks(4, 10, N, K, seed=3)
    c = generate_shocks(4, 10, N, K, seed=4)
    np.testing.assert_array_equal(a.z_borrow, b.z_borrow)
    np.testing.assert_array_equal(a.u_factor, b.u_factor)
    assert not np.array_equal(a.z_borrow, c.z_borrow)
    assert a.window(5).n_steps == 5
    with pytest.raises(ValueError):
        a.window(11)


def test_initial_yields_match_the_rate_models():
    env = LendingEconomy(PARAMS)
    for i, venue in enumerate(PARAMS.venues):
        expected = float(
            venue.rate_model.supply_yield(venue.borrow_mean / venue.supply_mean)
        )
        assert env.supply_yields[i] == pytest.approx(expected)


def test_own_deposit_dilutes_the_yield():
    env = funded_economy()
    before = env.supply_yields.copy()
    env.rebalance([0.05, 0.15, 0.40, 0.40])
    after = env.supply_yields
    assert np.all(after < before)
    expected = float(
        PARAMS.venues[GAMMA].rate_model.yield_after_deposit(
            PARAMS.venues[GAMMA].borrow_mean,
            PARAMS.venues[GAMMA].supply_mean,
            env.positions[GAMMA],
        )
    )
    assert after[GAMMA] == pytest.approx(expected)


def test_rebalance_conserves_wealth_net_of_costs():
    env = funded_economy()
    result = env.rebalance([0.10, 0.30, 0.30, 0.30])
    assert result.total_cost > 0
    assert env.wealth == pytest.approx(5_000_000.0 - result.total_cost)
    np.testing.assert_allclose(env.positions, [1_500_000.0] * 3)
    assert env.reserve == pytest.approx(500_000.0 - result.total_cost)
    np.testing.assert_allclose(result.costs, env.trade_costs(np.abs(result.transfers)))


def test_daily_step_accounts_for_interest_and_losses():
    env = funded_economy()
    env.rebalance([0.10, 0.30, 0.30, 0.30])
    wealth = env.wealth
    yields = env.supply_yields.copy()
    positions = env.positions.copy()

    day = quiet_step(env)
    np.testing.assert_allclose(day.interest, positions * yields / 365)
    assert env.wealth == pytest.approx(wealth + day.interest.sum())
    assert day.losses.sum() == 0.0

    # A draw of zero always falls below the event probability.
    wealth = env.wealth
    day = env.step_day(np.array([1.0, 1.0, 0.0]), np.ones(K), np.zeros(N), np.zeros(N))
    assert day.loss_fraction[GAMMA] == pytest.approx(PARAMS.venues[GAMMA].loss_severity)
    assert env.wealth == pytest.approx(wealth + day.interest.sum() - day.losses.sum())


def test_factor_event_hits_venues_in_proportion_to_dependency():
    loss = loss_fractions(np.ones(N), np.array([0.0, 1.0]), PARAMS)  # oracle fires
    np.testing.assert_allclose(
        loss, PARAMS.dependency[:, 0] * PARAMS.factor_severity[0]
    )
    both = loss_fractions(np.ones(N), np.zeros(K), PARAMS)
    expected = 1 - np.prod(1 - PARAMS.dependency * PARAMS.factor_severity, axis=1)
    np.testing.assert_allclose(both, expected)


def test_withdrawals_are_limited_by_available_liquidity():
    env = funded_economy()
    env.rebalance([0.10, 0.10, 0.40, 0.40])
    # Outside suppliers leave beta: almost everything left is borrowed.
    env.apply_event(Event(0, EventKind.SUPPLY_SCALE, 0.70, BETA))
    available = env.available_liquidity[BETA]
    assert available < env.positions[BETA]

    held = env.positions[BETA]
    reserve_target = 0.50 * env.wealth
    result = env.rebalance([0.50, 0.10, 0.00, 0.40])
    assert -result.transfers[BETA] == pytest.approx(available)
    assert result.shortfall[BETA] == pytest.approx(held - available)
    assert env.positions[BETA] == pytest.approx(held - available)
    # The cash that did come out went to the reserve, which stays below target.
    assert env.reserve < reserve_target
    assert env.utilization[BETA] == pytest.approx(1.0)


def test_withdrawal_shortfall_scales_down_deposits_to_protect_the_reserve():
    env = funded_economy()
    env.rebalance([0.10, 0.10, 0.40, 0.40])
    env.apply_event(Event(0, EventKind.SUPPLY_SCALE, 0.70, BETA))
    wealth = env.wealth
    # Ask to move all of beta into alpha; only part of beta can be withdrawn.
    result = env.rebalance([0.10, 0.50, 0.00, 0.40])
    assert result.transfers[ALPHA] < 0.40 * wealth
    assert env.reserve == pytest.approx(0.10 * wealth - result.total_cost)


def test_scheduled_events_change_the_economy():
    env = funded_economy()
    env.apply_event(Event(0, EventKind.GAS, 200.0))
    assert env.trade_costs(np.array([1.0, 0.0, 0.0]))[0] == pytest.approx(
        200 * PARAMS.venues[0].cost_model.fixed
        + PARAMS.venues[0].cost_model.proportional
    )
    env.apply_event(Event(0, EventKind.BORROW_MEAN_SCALE, 1.25, ALPHA))
    assert env.borrow_mean[ALPHA] == pytest.approx(
        1.25 * PARAMS.venues[ALPHA].borrow_mean
    )

    env.rebalance([0.10, 0.30, 0.30, 0.30])
    env.apply_event(Event(0, EventKind.LOSS, 0.60, GAMMA))
    before = env.positions[GAMMA]
    day = quiet_step(env)
    assert day.losses[GAMMA] == pytest.approx(0.60 * (before + day.interest[GAMMA]))
    # The forced loss applies once only.
    assert quiet_step(env).losses.sum() == 0.0
    with pytest.raises(ValueError):
        env.apply_event(Event(0, EventKind.DEPOSIT, 1.0))


def test_rebalance_rejects_malformed_targets():
    env = funded_economy()
    for bad in (
        [0.5, 0.5],
        [0.5, 0.6, 0.0, 0.0],
        [1.2, -0.2, 0.0, 0.0],
        [np.nan, 0.5, 0.5, 0.0],
    ):
        with pytest.raises(ValueError):
            env.rebalance(bad)


def test_economy_is_reproducible_for_a_given_seed():
    def run(seed: int) -> np.ndarray:
        shocks = generate_shocks(1, 30, N, K, seed)
        env = funded_economy()
        env.rebalance([0.10, 0.30, 0.30, 0.30])
        wealth = []
        for t in range(30):
            env.step_day(
                shocks.u_venue[0, t],
                shocks.u_factor[0, t],
                shocks.z_borrow[0, t],
                shocks.z_supply[0, t],
            )
            wealth.append(env.wealth)
        return np.array(wealth)

    np.testing.assert_array_equal(run(11), run(11))
    assert not np.array_equal(run(11), run(12))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_planning_model_matches_step_by_step_economy(seed):
    """Held positions grow by the same factor in the planner and the economy."""
    horizon = 30
    shocks = generate_shocks(1, horizon, N, K, seed)
    # Force one loss event so the comparison covers losses too.
    shocks.u_venue[0, 12, BETA] = 0.0

    env = funded_economy()
    env.rebalance([0.10, 0.30, 0.30, 0.30])
    start = env.positions.copy()
    model = build_planning_model(
        PARAMS,
        env.borrow_demand,
        env.external_supply,
        shocks,
        horizon,
        stride=1,
        jump_sampling="sampled",
    )
    planned = model.growth_factors(start)[0]

    for t in range(horizon):
        env.step_day(
            shocks.u_venue[0, t],
            shocks.u_factor[0, t],
            shocks.z_borrow[0, t],
            shocks.z_supply[0, t],
        )
    realised = env.positions / start

    assert realised[BETA] < 0.6
    # The planner does not compound interest into the position size it uses
    # for utilisation, so agreement is close but not exact.
    np.testing.assert_allclose(planned, realised, rtol=1e-4)


def test_stratified_probabilities_are_exact():
    horizon = 28
    shocks = generate_shocks(64, horizon, N, K, seed=5)
    model = build_planning_model(
        PARAMS, PARAMS.arrays.borrow_mean, PARAMS.arrays.supply_mean, shocks, horizon
    )

    assert model.n_scenarios == 64 * (1 + N + K)
    assert model.probabilities.sum() == pytest.approx(1.0)
    event_mass = PARAMS.source_intensities.sum() * horizon / 365
    no_event = model.probabilities[:64].sum()
    assert no_event == pytest.approx(np.exp(-event_mass))
    # Scenarios in the first block have no loss at all.
    np.testing.assert_array_equal(model.total_survival[:64], 1.0)
    # The gamma-specific block loses exactly gamma's severity, on gamma only.
    gamma_block = model.total_survival[64 * (1 + GAMMA) : 64 * (2 + GAMMA)]
    np.testing.assert_allclose(
        gamma_block[:, GAMMA], 1 - PARAMS.venues[GAMMA].loss_severity
    )
    np.testing.assert_array_equal(gamma_block[:, :GAMMA], 1.0)


def test_stratified_and_sampled_jumps_agree_on_expected_growth():
    horizon = 28
    positions = np.array([1_500_000.0, 1_500_000.0, 1_500_000.0])
    state = PARAMS.arrays.borrow_mean, PARAMS.arrays.supply_mean

    stratified = build_planning_model(
        PARAMS, *state, generate_shocks(256, horizon, N, K, 1), horizon
    )
    sampled = build_planning_model(
        PARAMS,
        *state,
        generate_shocks(50_000, horizon, N, K, 2),
        horizon,
        stride=7,
        jump_sampling="sampled",
    )
    mean_stratified = stratified.probabilities @ stratified.growth_factors(positions)
    mean_sampled = sampled.probabilities @ sampled.growth_factors(positions)

    # Expected loss over the horizon, per venue, from the model parameters.
    expected_loss = (
        (PARAMS.source_intensities[:, None] * PARAMS.source_losses).sum(axis=0)
        * horizon
        / 365
    )
    assert np.all(expected_loss > 1e-4)
    # One standard error of the 50,000-path estimate is about 1.7e-4 for gamma.
    np.testing.assert_allclose(mean_stratified, mean_sampled, atol=6e-4)
    # The stratified estimate carries the exact expected loss.
    no_loss = (
        stratified.probabilities[:256]
        @ stratified.growth_factors(positions)[:256]
        / stratified.probabilities[:256].sum()
    )
    np.testing.assert_allclose(1 - mean_stratified / no_loss, expected_loss, rtol=0.02)


def test_coarser_stride_changes_expected_growth_only_slightly():
    horizon = 28
    shocks = generate_shocks(256, horizon, N, K, seed=9)
    state = PARAMS.arrays.borrow_mean, PARAMS.arrays.supply_mean
    positions = np.array([1_000_000.0, 2_000_000.0, 1_500_000.0])
    fine = build_planning_model(PARAMS, *state, shocks, horizon, stride=1)
    coarse = build_planning_model(PARAMS, *state, shocks, horizon, stride=7)
    np.testing.assert_allclose(
        coarse.probabilities @ coarse.growth_factors(positions),
        fine.probabilities @ fine.growth_factors(positions),
        atol=1e-4,
    )


def test_stratified_sampling_refuses_frequent_events():
    shocks = generate_shocks(8, 3650, N, K, seed=0)
    with pytest.raises(ValueError, match="too frequent"):
        build_planning_model(
            PARAMS, PARAMS.arrays.borrow_mean, PARAMS.arrays.supply_mean, shocks, 3650
        )


def test_every_named_scenario_builds():
    for name in SCENARIOS:
        scenario = build_scenario(name)
        assert scenario.name == name
        assert scenario.constraints.n_venues == scenario.params.n_venues
        assert all(0 <= e.day < scenario.n_days for e in scenario.events)
    with pytest.raises(ValueError):
        build_scenario("nope")
