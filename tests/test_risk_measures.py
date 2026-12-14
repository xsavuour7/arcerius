import numpy as np
import pytest

from arcerius.quant.risk.cvar import cvar
from arcerius.quant.risk.dependencies import dependency_exposure, systemic_penalty


def test_cvar_whole_number_tail():
    losses = np.arange(1.0, 101.0)  # 1..100
    # Worst 5% are 96..100.
    assert cvar(losses, 0.95) == pytest.approx(98.0)
    # Worst 10% are 91..100.
    assert cvar(losses, 0.90) == pytest.approx(95.5)


def test_cvar_fractional_tail():
    losses = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    # Tail mass is 0.25 * 10 = 2.5 scenarios: 10, 9 and half of 8.
    assert cvar(losses, 0.75) == pytest.approx((10.0 + 9.0 + 0.5 * 8.0) / 2.5)


def test_cvar_tail_smaller_than_one_scenario_is_the_maximum():
    losses = np.array([0.1, -0.2, 0.7, 0.3])
    assert cvar(losses, 0.99) == pytest.approx(0.7)


def test_cvar_is_order_invariant_and_at_least_the_mean():
    rng = np.random.default_rng(0)
    losses = rng.normal(size=1_000)
    assert cvar(losses, 0.9) == pytest.approx(cvar(rng.permutation(losses), 0.9))
    assert cvar(losses, 0.9) >= losses.mean()


def test_weighted_cvar_matches_equal_weight_version():
    rng = np.random.default_rng(1)
    losses = rng.normal(size=37)
    uniform = np.full(losses.size, 1.0 / losses.size)
    for alpha in (0.5, 0.9, 0.95, 0.99):
        assert cvar(losses, alpha, uniform) == pytest.approx(cvar(losses, alpha))


def test_weighted_cvar_hand_computed():
    losses = np.array([0.50, 0.10, -0.01])
    probabilities = np.array([0.01, 0.02, 0.97])
    # 5% tail: all of the 1% and 2% scenarios, plus 2% of the benign scenario.
    expected = (0.01 * 0.50 + 0.02 * 0.10 + 0.02 * -0.01) / 0.05
    assert cvar(losses, 0.95, probabilities) == pytest.approx(expected)


def test_cvar_rejects_bad_input():
    with pytest.raises(ValueError):
        cvar([], 0.95)
    with pytest.raises(ValueError):
        cvar([1.0], 1.0)
    with pytest.raises(ValueError):
        cvar([1.0, 2.0], 0.95, [0.6, 0.6])


def test_systemic_penalty_sees_through_protocol_diversification():
    # Two venues share one oracle; the third is independent.
    dependency = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    covariance = np.eye(2)
    concentrated = np.array([0.5, 0.5, 0.0])  # two protocols, one oracle
    diversified = np.array([0.5, 0.0, 0.5])  # two protocols, two oracles

    np.testing.assert_allclose(
        dependency_exposure(concentrated, dependency), [1.0, 0.0]
    )
    assert systemic_penalty(concentrated, dependency, covariance) == pytest.approx(1.0)
    assert systemic_penalty(diversified, dependency, covariance) == pytest.approx(0.5)


def test_systemic_penalty_validates_shapes():
    with pytest.raises(ValueError):
        dependency_exposure([0.5, 0.5], np.eye(3))
    with pytest.raises(ValueError):
        systemic_penalty([0.5, 0.5], np.eye(2), np.eye(3))
