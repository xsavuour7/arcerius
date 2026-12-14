import numpy as np

from arcerius.experiments.baseline import build_policies, main, run_scenarios


def test_experiment_runs_every_policy_on_the_same_paths():
    results = run_scenarios(["stable", "gas_spike"], n_paths=2, seed=1, n_days=21)
    assert set(results) == {"stable", "gas_spike"}
    for by_policy in results.values():
        assert list(by_policy) == [
            "B0 passive",
            "B1 highest APY",
            "B2 cost-aware",
            "B3 optimiser",
        ]
        for runs in by_policy.values():
            assert [r.path for r in runs] == [0, 1]
            assert all(r.n_days == 21 for r in runs)
    # Before the gas spike begins (day 30) the two scenarios are the same economy.
    np.testing.assert_array_equal(
        results["stable"]["B3 optimiser"][0].share_price,
        results["gas_spike"]["B3 optimiser"][0].share_price,
    )


def test_experiment_is_reproducible():
    a = run_scenarios(["stable"], n_paths=1, seed=5, n_days=14)
    b = run_scenarios(["stable"], n_paths=1, seed=5, n_days=14)
    c = run_scenarios(["stable"], n_paths=1, seed=6, n_days=14)
    for policy in a["stable"]:
        np.testing.assert_array_equal(
            a["stable"][policy][0].share_price, b["stable"][policy][0].share_price
        )
    assert not np.array_equal(
        a["stable"]["B1 highest APY"][0].share_price,
        c["stable"]["B1 highest APY"][0].share_price,
    )


def test_robust_variant_is_available():
    assert [p.name for p in build_policies(robust=True)][-1] == "B3R robust"


def test_main_prints_a_comparison_for_each_scenario(capsys):
    main(
        [
            "--scenarios",
            "stable",
            "--paths",
            "2",
            "--days",
            "21",
            "--workers",
            "1",
            "--resamples",
            "50",
        ]
    )
    output = capsys.readouterr().out
    assert "== stable" in output
    for policy in ("B0 passive", "B1 highest APY", "B2 cost-aware", "B3 optimiser"):
        assert policy in output
    assert "vs B0 passive, both pre-fee" in output
    assert "post-fee vs B0 passive pre-fee" in output
    assert "Not evidence of real-market performance" in output
