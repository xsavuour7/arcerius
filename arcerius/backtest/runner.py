"""Run a policy through a scenario with full double-entry accounting.

Each day: scheduled events, the policy's decision (on decision days), the
safety kernel, execution, interest and losses, then fees. Every cash flow is
posted to the ledger in integer base units, and the ledger is reconciled with
the simulated economy every day; a mismatch stops the run.

Returns are reported two ways from the same run:

* ``gross_returns``: after execution costs and protocol losses, before vault
  fees. Use these to compare strategies.
* ``net_returns``: after vault fees. This is what an investor in the vault earns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from arcerius.accounting.fees import FeeSchedule, management_fee, performance_fee
from arcerius.accounting.ledger import (
    UNIT,
    AccountType,
    Ledger,
    credit,
    debit,
    from_units,
    to_units,
)
from arcerius.accounting.nav import ShareRegister, nav_units
from arcerius.backtest.policies import Observation, Policy
from arcerius.quant.simulation.environment import (
    DayResult,
    EventKind,
    LendingEconomy,
    RebalanceResult,
)
from arcerius.quant.simulation.monte_carlo import Shocks
from arcerius.quant.simulation.scenarios import Scenario

RESERVE_ACCOUNT = "reserve"
FEES_PAYABLE = "fees_payable"
INVESTOR_CAPITAL = "investor_capital"
YIELD_INCOME = "yield_income"
EXECUTION_COSTS = "execution_costs"
PROTOCOL_LOSSES = "protocol_losses"
MANAGEMENT_FEES = "management_fees"
PERFORMANCE_FEES = "performance_fees"


def venue_account(name: str) -> str:
    return f"venue:{name}"


class ReconciliationError(RuntimeError):
    """The ledger and the simulated economy disagree about a balance."""


@dataclass(frozen=True)
class BacktestConfig:
    decision_interval: int = 7
    fees: FeeSchedule | None = field(default_factory=FeeSchedule)
    # A policy may leave drifted breaches of the hard limits alone up to this
    # weight; beyond it the safety kernel forces the smallest correcting trade.
    drift_tolerance: float = 0.01
    reconciliation_tolerance: float = 0.01  # currency units
    keep_ledger: bool = True


@dataclass(eq=False)
class BacktestResult:
    policy: str
    scenario: str
    path: int
    share_price: np.ndarray  # length days + 1, after fees
    nav: np.ndarray  # length days + 1, currency units, after fees
    gross_returns: np.ndarray  # daily, before vault fees
    net_returns: np.ndarray  # daily, after vault fees
    weights: np.ndarray  # (days, N + 1), end of day
    traded_notional: float
    execution_costs: float
    yield_income: float
    protocol_losses: float
    modelled_loss_rate: (
        float  # time-average of weights x believed expected annual loss rates
    )
    management_fees: float
    performance_fees: float
    n_rebalances: int
    kernel_interventions: int
    max_reconciliation_error: float
    ledger: Ledger | None

    @property
    def n_days(self) -> int:
        return self.gross_returns.size


class _VaultBooks:
    """The vault's ledger and share register, with one method per kind of cash flow."""

    def __init__(self, venue_names: list[str]) -> None:
        self.ledger = Ledger()
        self.shares = ShareRegister()
        self.venues = [venue_account(name) for name in venue_names]
        self.ledger.open_account(RESERVE_ACCOUNT, AccountType.ASSET)
        for account in self.venues:
            self.ledger.open_account(account, AccountType.ASSET)
        self.ledger.open_account(FEES_PAYABLE, AccountType.LIABILITY)
        self.ledger.open_account(INVESTOR_CAPITAL, AccountType.EQUITY)
        self.ledger.open_account(YIELD_INCOME, AccountType.INCOME)
        for account in (
            EXECUTION_COSTS,
            PROTOCOL_LOSSES,
            MANAGEMENT_FEES,
            PERFORMANCE_FEES,
        ):
            self.ledger.open_account(account, AccountType.EXPENSE)

    @property
    def nav(self) -> int:
        return nav_units(self.ledger)

    @property
    def share_price(self) -> float:
        return self.shares.price(self.nav)

    def investor_deposit(self, day: int, amount: int) -> None:
        self.shares.mint_for_deposit(amount, self.nav)
        self.ledger.post(
            day,
            "investor deposit",
            [debit(RESERVE_ACCOUNT, amount), credit(INVESTOR_CAPITAL, amount)],
        )

    def rebalance(self, day: int, result: RebalanceResult) -> None:
        postings = []
        for account, transfer in zip(self.venues, result.transfers):
            amount = to_units(abs(float(transfer)))
            if transfer > 0:
                postings += [debit(account, amount), credit(RESERVE_ACCOUNT, amount)]
            elif transfer < 0:
                postings += [debit(RESERVE_ACCOUNT, amount), credit(account, amount)]
        self.ledger.post(day, "rebalance", postings)
        cost = to_units(result.total_cost)
        self.ledger.post(
            day,
            "execution costs",
            [debit(EXECUTION_COSTS, cost), credit(RESERVE_ACCOUNT, cost)],
        )

    def day_result(self, day: int, result: DayResult) -> None:
        interest = [to_units(float(x)) for x in result.interest]
        self.ledger.post(
            day,
            "interest",
            [debit(a, x) for a, x in zip(self.venues, interest)]
            + [credit(YIELD_INCOME, sum(interest))],
        )
        losses = [to_units(float(x)) for x in result.losses]
        self.ledger.post(
            day,
            "protocol losses",
            [credit(a, x) for a, x in zip(self.venues, losses)]
            + [debit(PROTOCOL_LOSSES, sum(losses))],
        )

    def accrue_fee(self, day: int, expense_account: str, amount: int) -> None:
        self.ledger.post(
            day,
            expense_account,
            [debit(expense_account, amount), credit(FEES_PAYABLE, amount)],
        )

    def settle_fees(self, day: int, env: LendingEconomy) -> None:
        """Pay accrued fees from the reserve, as far as the reserve allows."""
        payable = -self.ledger.balance(FEES_PAYABLE)
        cash = min(self.ledger.balance(RESERVE_ACCOUNT), int(env.reserve * UNIT))
        amount = max(min(payable, cash), 0)
        if amount:
            env.pay(from_units(amount))
            self.ledger.post(
                day,
                "fee payment",
                [debit(FEES_PAYABLE, amount), credit(RESERVE_ACCOUNT, amount)],
            )

    def reconciliation_error(self, env: LendingEconomy) -> float:
        """Largest gap between a ledger asset balance and the economy, in currency units."""
        gaps = [abs(from_units(self.ledger.balance(RESERVE_ACCOUNT)) - env.reserve)]
        gaps += [
            abs(from_units(self.ledger.balance(account)) - float(position))
            for account, position in zip(self.venues, env.positions)
        ]
        return max(gaps)


def observe(env: LendingEconomy, scenario: Scenario) -> Observation:
    return Observation(
        day=env.day,
        wealth=env.wealth,
        weights=env.weights,
        positions=env.positions.copy(),
        yields=env.supply_yields,
        borrow_demand=env.borrow_demand.copy(),
        external_supply=env.external_supply.copy(),
        available_liquidity=env.available_liquidity,
        gas_multiplier=env.gas_multiplier,
        params=scenario.params,
        constraints=scenario.constraints,
    )


def apply_safety_kernel(
    target: np.ndarray | None,
    current_weights: np.ndarray,
    scenario: Scenario,
    policy: Policy,
    drift_tolerance: float,
) -> tuple[np.ndarray | None, bool]:
    """Deterministic check between a policy's proposal and execution.

    Proposals are projected onto the hard limits. If the policy proposes
    nothing while the book has drifted beyond ``drift_tolerance``, the kernel
    substitutes the nearest allocation within the limits. Returns the action
    and whether the kernel changed it.
    """
    if not policy.enforce_constraints:
        return target, False
    constraints = scenario.constraints
    if target is None:
        if constraints.max_violation(current_weights) > drift_tolerance:
            return constraints.project(current_weights), True
        return None, False
    projected = constraints.project(target)
    return projected, bool(
        np.max(np.abs(projected - np.asarray(target, dtype=float))) > 1e-6
    )


def run_backtest(
    scenario: Scenario,
    policy: Policy,
    shocks: Shocks,
    path: int = 0,
    config: BacktestConfig = BacktestConfig(),
) -> BacktestResult:
    """Run one policy over one realised path of the scenario."""
    params = scenario.params
    n_days = scenario.n_days
    if shocks.n_steps < n_days or not 0 <= path < shocks.n_paths:
        raise ValueError("shocks do not cover the requested path and horizon")
    dt = params.dt
    fees = config.fees

    env = LendingEconomy(params)
    books = _VaultBooks([v.name for v in params.venues])

    def deposit(day: int, amount: float) -> None:
        units = to_units(amount)
        books.investor_deposit(day, units)
        env.deposit(from_units(units))

    deposit(0, scenario.initial_wealth)

    share_price = np.empty(n_days + 1)
    nav = np.empty(n_days + 1)
    gross_returns = np.empty(n_days)
    net_returns = np.empty(n_days)
    weights = np.empty((n_days, params.n_venues + 1))
    share_price[0] = books.share_price
    nav[0] = from_units(books.nav)

    high_watermark = share_price[0]
    last_crystallisation = 0
    totals = dict.fromkeys(
        ("traded", "costs", "income", "losses", "management", "performance"), 0.0
    )
    n_rebalances = 0
    kernel_interventions = 0
    max_error = 0.0
    modelled_loss = 0.0

    for day in range(n_days):
        decide = day % config.decision_interval == 0
        for event in scenario.events_on(day):
            if event.kind is EventKind.DEPOSIT:
                deposit(day, event.value)
                decide = True
            else:
                env.apply_event(event)
        price_before = books.share_price

        if decide:
            target = policy.decide(observe(env, scenario))
            target, intervened = apply_safety_kernel(
                target, env.weights, scenario, policy, config.drift_tolerance
            )
            kernel_interventions += intervened
            if target is not None:
                executed = env.rebalance(target)
                books.rebalance(day, executed)
                if executed.traded:
                    n_rebalances += 1
                    totals["traded"] += float(np.abs(executed.transfers).sum())
                    totals["costs"] += executed.total_cost

        modelled_loss += float(env.weights[1:] @ params.expected_loss_rates) / n_days
        result = env.step_day(
            shocks.u_venue[path, day],
            shocks.u_factor[path, day],
            shocks.z_borrow[path, day],
            shocks.z_supply[path, day],
        )
        books.day_result(day, result)
        totals["income"] += float(result.interest.sum())
        totals["losses"] += float(result.losses.sum())

        fees_today = 0
        if fees is not None:
            accrued = to_units(
                management_fee(from_units(books.nav), fees.management_rate, dt)
            )
            books.accrue_fee(day, MANAGEMENT_FEES, accrued)
            fees_today += accrued
            totals["management"] += from_units(accrued)

            last_day = day == n_days - 1
            if (day + 1) % fees.crystallisation_days == 0 or last_day:
                crystallised = performance_fee(
                    books.share_price,
                    high_watermark,
                    books.shares.total_shares,
                    fees.performance_rate,
                    fees.hurdle_rate,
                    (day + 1 - last_crystallisation) * dt,
                )
                charged = int(crystallised.fee)
                books.accrue_fee(day, PERFORMANCE_FEES, charged)
                fees_today += charged
                totals["performance"] += from_units(charged)
                high_watermark = max(crystallised.hurdle_price, books.share_price)
                last_crystallisation = day + 1
            books.settle_fees(day, env)

        error = books.reconciliation_error(env)
        max_error = max(max_error, error)
        if error > config.reconciliation_tolerance:
            raise ReconciliationError(
                f"day {day}: ledger and economy differ by {error:.6f}"
            )

        supply = books.shares.total_shares
        share_price[day + 1] = books.share_price
        nav[day + 1] = from_units(books.nav)
        net_returns[day] = share_price[day + 1] / price_before - 1.0
        gross_returns[day] = (books.nav + fees_today) / supply / price_before - 1.0
        weights[day] = env.weights

    return BacktestResult(
        policy=policy.name,
        scenario=scenario.name,
        path=path,
        share_price=share_price,
        nav=nav,
        gross_returns=gross_returns,
        net_returns=net_returns,
        weights=weights,
        traded_notional=totals["traded"],
        execution_costs=totals["costs"],
        yield_income=totals["income"],
        protocol_losses=totals["losses"],
        modelled_loss_rate=modelled_loss,
        management_fees=totals["management"],
        performance_fees=totals["performance"],
        n_rebalances=n_rebalances,
        kernel_interventions=kernel_interventions,
        max_reconciliation_error=max_error,
        ledger=books.ledger if config.keep_ledger else None,
    )
