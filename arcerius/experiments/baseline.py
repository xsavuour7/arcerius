"""Baseline experiment: B0-B3 on every named scenario.

Run with::

    uv run python -m arcerius.experiments.baseline

Every policy is run on the same realised paths, with the same hard limits
(except B0, the unmanaged passive reference) and the same fee schedule. The
tables report returns after execution costs and protocol losses, both before
and after vault fees.

These results come from a synthetic economy with assumed parameters. They show
how the mechanisms behave under those assumptions; they are not evidence of
performance on real markets.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from arcerius.backtest.metrics import (
    BootstrapInterval,
    PerformanceSummary,
    compare,
    summarize,
)
from arcerius.backtest.policies import OptimizedAllocation, Policy, default_policies
from arcerius.backtest.runner import BacktestConfig, BacktestResult, run_backtest
from arcerius.quant.allocation.objective import ObjectiveConfig
from arcerius.quant.risk.adversarial import default_stress_family
from arcerius.quant.simulation.monte_carlo import generate_shocks
from arcerius.quant.simulation.scenarios import SCENARIOS, Scenario, build_scenario

OPTIMISER = "B3 optimiser"
PASSIVE = "B0 passive"


def build_policies(robust: bool = False) -> list[Policy]:
    policies = default_policies()
    if robust:
        policies.append(
            OptimizedAllocation(
                objective_config=ObjectiveConfig(lam_model=1.0),
                stress_cases=default_stress_family(),
                name="B3R robust",
            )
        )
    return policies


def load_scenario(name: str, n_days: int | None) -> Scenario:
    scenario = build_scenario(name)
    return scenario if n_days is None else replace(scenario, n_days=n_days)


def run_path(job: tuple[str, int | None, int, int, int, bool]) -> list[BacktestResult]:
    """Run every policy on one realised path. Top-level so worker processes can call it."""
    scenario_name, n_days, n_paths, path, seed, robust = job
    scenario = load_scenario(scenario_name, n_days)
    params = scenario.params
    # The same seed gives the same realised paths in every scenario.
    shocks = generate_shocks(
        n_paths, scenario.n_days, params.n_venues, params.n_factors, seed
    )
    config = BacktestConfig(keep_ledger=False)
    return [
        run_backtest(scenario, policy, shocks, path, config)
        for policy in build_policies(robust)
    ]


def run_scenarios(
    names: Sequence[str],
    n_paths: int,
    seed: int,
    n_days: int | None = None,
    robust: bool = False,
    workers: int = 1,
) -> dict[str, dict[str, list[BacktestResult]]]:
    """Results as ``{scenario: {policy: [one result per path]}}``."""
    jobs = [
        (name, n_days, n_paths, path, seed, robust)
        for name in names
        for path in range(n_paths)
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(run_path, jobs))
    else:
        outputs = [run_path(job) for job in jobs]

    results: dict[str, dict[str, list[BacktestResult]]] = {name: {} for name in names}
    for job, output in zip(jobs, outputs):
        for result in output:
            results[job[0]].setdefault(result.policy, []).append(result)
    return results


def _pct(value: float, signed: bool = False) -> str:
    return f"{value:+.2%}" if signed else f"{value:.2%}"


def _ratio(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    if math.isinf(value):
        return "inf"
    return f"{value:.1f}"


def format_table(summaries: Sequence[PerformanceSummary]) -> str:
    header = (
        f"{'Policy':<16}{'Return':>9}{'Return':>9}{'Sharpe':>8}{'Sortino':>9}{'Max DD':>9}{'CVaR95':>9}"
        f"{'Losses':>9}{'Modelled':>10}{'Turnover':>10}{'Costs':>8}{'Trades':>8}{'Kernel':>8}\n"
        f"{'':<16}{'pre-fee':>9}{'post-fee':>9}{'':>8}{'':>9}{'worst':>9}{'daily':>9}"
        f"{'bps/yr':>9}{'bps/yr':>10}{'x NAV/yr':>10}{'bps/yr':>8}{'/path':>8}{'/path':>8}"
    )
    rows = [
        f"{s.policy:<16}{_pct(s.return_before_fees):>9}{_pct(s.return_after_fees):>9}{_ratio(s.sharpe):>8}"
        f"{_ratio(s.sortino):>9}{_pct(s.max_drawdown):>9}{_pct(s.daily_cvar_95):>9}{s.loss_bps:>9.0f}"
        f"{s.modelled_loss_bps:>10.0f}{s.turnover:>10.1f}{s.cost_bps:>8.1f}{s.rebalances:>8.1f}"
        f"{s.kernel_interventions:>8.1f}"
        for s in summaries
    ]
    return "\n".join([header, "-" * 122, *rows])


def _format_interval(label: str, interval: BootstrapInterval) -> str:
    return (
        f"  {label:<34}{_pct(interval.mean, signed=True):>8}  "
        f"[{_pct(interval.lower, signed=True)}, {_pct(interval.upper, signed=True)}]  p={interval.p_value:.3f}"
    )


def report_scenario(
    scenario: Scenario,
    by_policy: dict[str, list[BacktestResult]],
    n_resamples: int,
    seed: int,
) -> str:
    n_paths = len(next(iter(by_policy.values())))
    lines = [
        f"== {scenario.name}: {scenario.description}",
        f"   {n_paths} paths x {scenario.n_days} days, ${scenario.initial_wealth / 1e6:.1f}m initial NAV",
        "",
        format_table([summarize(results) for results in by_policy.values()]),
        "",
    ]
    options = {"n_resamples": n_resamples, "seed": seed}
    for candidate in [name for name in by_policy if name.startswith("B3")]:
        lines.append(
            f"{candidate} minus each alternative: annualised return difference, 95% interval, "
            "one-sided p for 'no better'"
        )
        for baseline, results in by_policy.items():
            if baseline == candidate:
                continue
            interval = compare(by_policy[candidate], results, **options)
            lines.append(_format_interval(f"vs {baseline}, both pre-fee", interval))
        if PASSIVE in by_policy:
            # What an investor compares: the managed vault after fees with passive lending done alone.
            interval = compare(
                by_policy[candidate],
                by_policy[PASSIVE],
                candidate_after_fees=True,
                **options,
            )
            lines.append(_format_interval(f"post-fee vs {PASSIVE} pre-fee", interval))
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run benchmarks B0-B3 on the named scenarios."
    )
    parser.add_argument(
        "--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS)
    )
    parser.add_argument(
        "--paths", type=int, default=16, help="realised paths per scenario"
    )
    parser.add_argument(
        "--days", type=int, default=None, help="override the scenario length in days"
    )
    parser.add_argument(
        "--seed", type=int, default=1, help="seed of the realised paths"
    )
    parser.add_argument(
        "--resamples", type=int, default=2000, help="bootstrap resamples"
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--robust",
        action="store_true",
        help="add B3R, the optimiser over the stress family",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    results = run_scenarios(
        args.scenarios, args.paths, args.seed, args.days, args.robust, args.workers
    )

    print("Arcerius Quantitative Research Engine v0.1: baseline experiment")
    print(
        "Synthetic economy with assumed parameters. Not evidence of real-market performance."
    )
    print(
        "Returns are annualised and net of execution costs and protocol losses; a one-off loss in a\n"
        "short run is annualised too, which overstates it. B0 is exempt from the exposure caps.\n"
        "Loss events are rare, so with few paths realised losses are mostly luck: compare the\n"
        "'Modelled' column, the loss rate the model parameters imply for the exposures held.\n"
    )
    for name in args.scenarios:
        print(
            report_scenario(
                load_scenario(name, args.days), results[name], args.resamples, args.seed
            )
        )
    print(f"Completed in {time.perf_counter() - started:.0f}s (seed {args.seed}).")


if __name__ == "__main__":
    main()
