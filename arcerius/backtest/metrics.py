"""Performance metrics and the paired block bootstrap.

All return series are daily. Sharpe and Sortino ratios are reported because the
PRD asks for them, but on short samples of a lending strategy they mostly
measure the absence of a loss event: read them alongside drawdown and CVaR.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from arcerius.backtest.runner import BacktestResult
from arcerius.quant.risk.cvar import cvar

DAYS_PER_YEAR = 365


def annualized_return(returns) -> float:
    """Compound the daily returns and annualise geometrically."""
    returns = np.asarray(returns, dtype=float)
    growth = float(np.prod(1.0 + returns))
    return growth ** (DAYS_PER_YEAR / returns.size) - 1.0


def sharpe_ratio(returns, risk_free_rate: float = 0.0) -> float:
    """Annualised mean excess return per unit of volatility. NaN if volatility is zero."""
    excess = np.asarray(returns, dtype=float) - risk_free_rate / DAYS_PER_YEAR
    volatility = excess.std(ddof=1)
    if volatility == 0:
        return float("nan")
    return float(excess.mean() / volatility * np.sqrt(DAYS_PER_YEAR))


def sortino_ratio(returns, minimum_acceptable_return: float = 0.0) -> float:
    """Annualised mean excess over the minimum acceptable return per unit of downside deviation.

    Infinite when there is excess return and no downside in the sample.
    """
    excess = (
        np.asarray(returns, dtype=float) - minimum_acceptable_return / DAYS_PER_YEAR
    )
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    if downside == 0:
        return float("inf") if excess.mean() > 0 else float("nan")
    return float(excess.mean() / downside * np.sqrt(DAYS_PER_YEAR))


def max_drawdown(prices) -> float:
    """Largest peak-to-trough fall of a price or NAV-per-share series, as a fraction."""
    prices = np.asarray(prices, dtype=float)
    peaks = np.maximum.accumulate(prices)
    return float(np.max(1.0 - prices / peaks))


@dataclass(frozen=True)
class PerformanceSummary:
    """Metrics for one policy, pooled over the simulated paths of one scenario."""

    policy: str
    n_paths: int
    return_before_fees: (
        float  # mean over paths of the annualised return, after costs and losses
    )
    return_after_fees: (
        float  # mean over paths of the annualised return an investor earns
    )
    sharpe: float  # pooled daily returns before fees
    sortino: float
    max_drawdown: float  # worst path, before fees
    daily_cvar_95: float  # pooled daily losses before fees
    turnover: float  # venue trades per year as a multiple of average NAV
    cost_bps: float  # execution costs per year in basis points of average NAV
    loss_bps: float  # realised protocol losses per year in basis points of average NAV
    modelled_loss_bps: (
        float  # losses per year the believed parameters imply for the exposures held
    )
    rebalances: float  # mean number of rebalances per path
    kernel_interventions: float  # mean number of safety-kernel changes per path


def summarize(
    results: Sequence[BacktestResult], risk_free_rate: float = 0.0
) -> PerformanceSummary:
    if not results:
        raise ValueError("no results to summarise")
    pooled = np.concatenate([r.gross_returns for r in results])
    years = sum(r.n_days for r in results) / DAYS_PER_YEAR
    average_nav = float(np.mean([r.nav.mean() for r in results]))
    nav_years = average_nav * years

    def gross_index(r: BacktestResult) -> np.ndarray:
        return np.concatenate([[1.0], np.cumprod(1.0 + r.gross_returns)])

    return PerformanceSummary(
        policy=results[0].policy,
        n_paths=len(results),
        return_before_fees=float(
            np.mean([annualized_return(r.gross_returns) for r in results])
        ),
        return_after_fees=float(
            np.mean([annualized_return(r.net_returns) for r in results])
        ),
        sharpe=sharpe_ratio(pooled, risk_free_rate),
        sortino=sortino_ratio(pooled, risk_free_rate),
        max_drawdown=max(max_drawdown(gross_index(r)) for r in results),
        daily_cvar_95=cvar(-pooled, 0.95),
        turnover=sum(r.traded_notional for r in results) / nav_years,
        cost_bps=1e4 * sum(r.execution_costs for r in results) / nav_years,
        loss_bps=1e4 * sum(r.protocol_losses for r in results) / nav_years,
        modelled_loss_bps=1e4 * float(np.mean([r.modelled_loss_rate for r in results])),
        rebalances=float(np.mean([r.n_rebalances for r in results])),
        kernel_interventions=float(np.mean([r.kernel_interventions for r in results])),
    )


@dataclass(frozen=True)
class BootstrapInterval:
    """Annualised mean daily return difference with a bootstrap confidence interval.

    ``p_value`` is the share of resamples with a mean at or below zero: a
    one-sided bootstrap test of "no outperformance".
    """

    mean: float
    lower: float
    upper: float
    p_value: float
    confidence: float


def paired_block_bootstrap(
    differences,
    block_length: int = 10,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapInterval:
    """Confidence interval for the mean of paired daily return differences.

    ``differences`` has shape ``(paths, days)``: policy A minus policy B on
    the same realised path, so shared market noise cancels. Each resample
    draws paths with replacement, then circular blocks of days within each
    drawn path, which preserves serial correlation up to ``block_length``.

    With few paths the between-path variation is poorly sampled. Rare loss
    events need many paths before this interval means much.
    """
    diff = np.atleast_2d(np.asarray(differences, dtype=float))
    n_paths, n_days = diff.shape
    if not 1 <= block_length <= n_days:
        raise ValueError("block_length must be between 1 and the number of days")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // block_length)
    offsets = np.arange(block_length)
    means = np.empty(n_resamples)
    for b in range(n_resamples):
        paths = rng.integers(0, n_paths, size=n_paths)
        starts = rng.integers(0, n_days, size=(n_paths, n_blocks))
        days = ((starts[:, :, None] + offsets) % n_days).reshape(n_paths, -1)[
            :, :n_days
        ]
        means[b] = diff[paths[:, None], days].mean()

    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [tail, 1.0 - tail])
    return BootstrapInterval(
        mean=float(diff.mean() * DAYS_PER_YEAR),
        lower=float(lower * DAYS_PER_YEAR),
        upper=float(upper * DAYS_PER_YEAR),
        p_value=float(np.mean(means <= 0.0)),
        confidence=confidence,
    )


def compare(
    candidate: Sequence[BacktestResult],
    baseline: Sequence[BacktestResult],
    candidate_after_fees: bool = False,
    baseline_after_fees: bool = False,
    **bootstrap_options,
) -> BootstrapInterval:
    """Bootstrap the return difference between two policies run on the same paths."""
    if [r.path for r in candidate] != [r.path for r in baseline]:
        raise ValueError("results must cover the same paths in the same order")

    def series(results: Sequence[BacktestResult], after_fees: bool) -> np.ndarray:
        return np.stack(
            [r.net_returns if after_fees else r.gross_returns for r in results]
        )

    differences = series(candidate, candidate_after_fees) - series(
        baseline, baseline_after_fees
    )
    return paired_block_bootstrap(differences, **bootstrap_options)
