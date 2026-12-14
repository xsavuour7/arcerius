import numpy as np
import pytest

from arcerius.policy.constraints import ExposureGroup, HardConstraints

LIMITS = HardConstraints.uniform(
    3,
    max_venue_weight=0.50,
    min_reserve=0.05,
    groups=(ExposureGroup("shared_oracle", (2, 3), 0.60),),
)


def test_feasible_allocation_has_no_breaches():
    w = [0.05, 0.40, 0.30, 0.25]
    assert LIMITS.breaches(w) == {}
    assert LIMITS.is_feasible(w)
    np.testing.assert_array_equal(LIMITS.project(w), w)


def test_each_limit_is_reported():
    assert "venue 1 cap" in LIMITS.breaches([0.05, 0.60, 0.20, 0.15])
    assert "group shared_oracle cap" in LIMITS.breaches([0.05, 0.25, 0.35, 0.35])
    assert "reserve floor" in LIMITS.breaches([0.01, 0.39, 0.30, 0.30])
    assert "weights sum to 1" in LIMITS.breaches([0.05, 0.30, 0.30, 0.30])
    assert "no negative weights" in LIMITS.breaches([0.25, 0.50, 0.50, -0.25])
    assert LIMITS.max_violation([0.05, 0.60, 0.20, 0.15]) == pytest.approx(0.10)


def test_projection_finds_the_nearest_feasible_point():
    # Only the venue-1 cap is breached; the excess is shared equally by the
    # other three weights, which is the Euclidean projection.
    limits = HardConstraints.uniform(3, max_venue_weight=0.50)
    projected = limits.project([0.10, 0.80, 0.05, 0.05])
    np.testing.assert_allclose(projected, [0.20, 0.50, 0.15, 0.15], atol=1e-7)


def test_projection_is_no_further_than_repair():
    rng = np.random.default_rng(3)
    for _ in range(50):
        w = rng.dirichlet(np.ones(4))
        projected, repaired = LIMITS.project(w), LIMITS.repair(w)
        assert np.linalg.norm(projected - w) <= np.linalg.norm(repaired - w) + 1e-12


def test_projected_allocations_always_satisfy_every_limit():
    rng = np.random.default_rng(42)
    for _ in range(300):
        n = int(rng.integers(1, 6))
        caps = rng.uniform(0.0, 1.0, size=n)
        groups = []
        if n >= 2:
            for g in range(int(rng.integers(0, 3))):
                size = int(rng.integers(2, n + 1))
                members = tuple(
                    int(m)
                    for m in rng.choice(np.arange(1, n + 1), size=size, replace=False)
                )
                groups.append(
                    ExposureGroup(f"g{g}", members, float(rng.uniform(0.0, 1.0)))
                )
        limits = HardConstraints(
            tuple(caps), float(rng.uniform(0.0, 0.5)), tuple(groups)
        )

        # Proposals are deliberately wild: negative, above 1, not normalised.
        proposal = rng.normal(0.3, 1.0, size=n + 1) * rng.choice([1.0, 10.0])
        projected = limits.project(proposal)

        assert limits.is_feasible(projected), limits.breaches(projected)
        assert projected.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.all(projected >= 0)


def test_all_reserve_is_always_feasible():
    limits = HardConstraints.uniform(3, max_venue_weight=0.0, min_reserve=0.5)
    np.testing.assert_allclose(
        limits.project([0.0, 0.5, 0.5, 0.0]), [1.0, 0.0, 0.0, 0.0]
    )


def test_non_finite_proposals_are_rejected():
    with pytest.raises(ValueError):
        LIMITS.project([np.nan, 0.5, 0.5, 0.0])
    with pytest.raises(ValueError):
        LIMITS.project([0.5, 0.5])


def test_invalid_limits_are_rejected():
    with pytest.raises(ValueError):
        HardConstraints((1.5,))
    with pytest.raises(ValueError):
        HardConstraints((0.5,), min_reserve=-0.1)
    with pytest.raises(ValueError):
        ExposureGroup("includes_reserve", (0, 1), 0.5)
    with pytest.raises(ValueError):
        HardConstraints((0.5, 0.5), groups=(ExposureGroup("missing", (1, 3), 0.5),))
