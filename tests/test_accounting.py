import pytest

from arcerius.accounting.fees import (
    FeeSchedule,
    management_fee,
    performance_fee,
    single_period_fees,
)
from arcerius.accounting.ledger import (
    AccountType,
    Ledger,
    Posting,
    UnbalancedEntryError,
    credit,
    debit,
    from_units,
    to_units,
)
from arcerius.accounting.nav import (
    ShareRegister,
    assets_for_shares,
    nav_units,
    net_asset_value,
    shares_for_deposit,
)


def vault_ledger() -> Ledger:
    ledger = Ledger()
    ledger.open_account("reserve", AccountType.ASSET)
    ledger.open_account("venue:alpha", AccountType.ASSET)
    ledger.open_account("fees_payable", AccountType.LIABILITY)
    ledger.open_account("investor_capital", AccountType.EQUITY)
    ledger.open_account("yield_income", AccountType.INCOME)
    ledger.open_account("management_fees", AccountType.EXPENSE)
    return ledger


def test_unit_conversion_round_trips():
    assert to_units(1.5) == 1_500_000
    assert to_units(0.0000005) == 0  # half rounds to even
    assert from_units(to_units(123.456789)) == pytest.approx(123.456789)


def test_balanced_entries_update_balances():
    ledger = vault_ledger()
    ledger.post(
        0,
        "deposit",
        [debit("reserve", 1_000_000), credit("investor_capital", 1_000_000)],
    )
    ledger.post(
        0, "deploy", [debit("venue:alpha", 400_000), credit("reserve", 400_000)]
    )
    ledger.post(1, "interest", [debit("venue:alpha", 100), credit("yield_income", 100)])

    assert ledger.balance("reserve") == 600_000
    assert ledger.balance("venue:alpha") == 400_100
    assert ledger.balance("investor_capital") == -1_000_000
    assert ledger.total(AccountType.ASSET) == 1_000_100
    assert ledger.trial_balance() == 0
    assert len(ledger.entries) == 3


def test_unbalanced_entry_is_rejected_and_leaves_no_trace():
    ledger = vault_ledger()
    with pytest.raises(UnbalancedEntryError):
        ledger.post(0, "bad", [debit("reserve", 100), credit("investor_capital", 99)])
    assert ledger.balance("reserve") == 0
    assert ledger.entries == ()


def test_entries_must_balance_for_each_asset_separately():
    ledger = vault_ledger()
    with pytest.raises(UnbalancedEntryError):
        ledger.post(
            0,
            "cross-asset",
            [debit("reserve", 100, "USDC"), credit("investor_capital", 100, "USDT")],
        )
    ledger.post(
        0,
        "two assets",
        [
            debit("reserve", 100, "USDC"),
            credit("investor_capital", 100, "USDC"),
            debit("reserve", 70, "USDT"),
            credit("investor_capital", 70, "USDT"),
        ],
    )
    assert ledger.balance("reserve", "USDT") == 70
    assert ledger.trial_balance("USDT") == 0
    assert ledger.assets() == {"USDC", "USDT"}


def test_ledger_rejects_floats_unknown_accounts_and_negative_amounts():
    ledger = vault_ledger()
    with pytest.raises(TypeError):
        debit("reserve", 1.5)
    with pytest.raises(TypeError):
        ledger.post(
            0, "float", [Posting("reserve", 1.0), Posting("investor_capital", -1.0)]
        )
    with pytest.raises(ValueError):
        credit("reserve", -5)
    with pytest.raises(KeyError):
        ledger.post(0, "unknown", [debit("nowhere", 1), credit("reserve", 1)])
    with pytest.raises(ValueError):
        ledger.open_account("reserve", AccountType.ASSET)
    assert (
        ledger.post(0, "empty", [debit("reserve", 0), credit("investor_capital", 0)])
        is None
    )


def test_nav_is_assets_minus_liabilities():
    ledger = vault_ledger()
    ledger.post(
        0,
        "deposit",
        [debit("reserve", 1_000_000), credit("investor_capital", 1_000_000)],
    )
    ledger.post(
        1,
        "fee accrual",
        [debit("management_fees", 2_500), credit("fees_payable", 2_500)],
    )
    assert nav_units(ledger) == 997_500
    assert net_asset_value(ledger) == pytest.approx(997_500.0)

    ledger.post(
        2, "fee payment", [debit("fees_payable", 2_500), credit("reserve", 2_500)]
    )
    assert nav_units(ledger) == 997_500  # paying an accrued fee does not change NAV

    ledger.post(
        3,
        "second asset",
        [debit("reserve", 100, "USDT"), credit("investor_capital", 100, "USDT")],
    )
    assert net_asset_value(ledger, {"USDC": 1.0, "USDT": 0.5}) == pytest.approx(
        997_550.0
    )


def test_shares_are_issued_at_pre_deposit_nav():
    shares = ShareRegister()
    assert shares.price(0) == 1.0
    assert shares.mint_for_deposit(1_000_000, nav_before=0) == 1_000_000

    nav = 1_100_000  # the vault has earned 10%
    price = shares.price(nav)
    assert price == pytest.approx(1.10)

    minted = shares.mint_for_deposit(550_000, nav_before=nav)
    assert minted == 500_000
    # Existing holders' price is unchanged by the deposit.
    assert shares.price(nav + 550_000) == pytest.approx(price)


def test_share_rounding_never_dilutes_existing_holders():
    for deposit, nav, supply in [
        (1, 3, 2),
        (1_000_001, 3_333_333, 2_999_999),
        (7, 10**12 + 1, 10**12),
    ]:
        minted = shares_for_deposit(deposit, nav, supply)
        assert (nav + deposit) * supply >= nav * (supply + minted)
    for redeemed, nav, supply in [(1, 3, 2), (999_999, 3_333_333, 2_999_999)]:
        paid = assets_for_shares(redeemed, nav, supply)
        assert (nav - paid) * supply >= nav * (supply - redeemed)


def test_share_functions_reject_bad_input():
    with pytest.raises(ValueError):
        shares_for_deposit(-1, 10, 10)
    with pytest.raises(ValueError):
        shares_for_deposit(10, 0, 10)
    with pytest.raises(ValueError):
        assets_for_shares(11, 10, 10)
    register = ShareRegister(1_000)
    assert register.burn_for_assets(400, nav_before=2_000) == 800
    assert register.total_shares == 600


def test_fee_worked_example():
    """$1m, 12% gross, 5% hurdle, 1% management, 20% performance."""
    schedule = FeeSchedule(
        management_rate=0.01, performance_rate=0.20, hurdle_rate=0.05
    )
    fees = single_period_fees(1_000_000.0, 0.12, schedule)

    assert fees.management_fee == pytest.approx(10_000.0)
    assert fees.performance_fee == pytest.approx(12_000.0)
    assert fees.total == pytest.approx(22_000.0)
    assert fees.investor_nav / 1_000_000.0 - 1 == pytest.approx(0.0980)


def test_management_fee_accrual():
    assert management_fee(1_000_000.0, 0.01, 1 / 365) == pytest.approx(
        27.397260, abs=1e-6
    )
    assert management_fee(-5.0, 0.01, 1.0) == 0.0


def test_no_performance_fee_below_the_watermark():
    result = performance_fee(
        price_before=0.95, high_watermark=1.00, shares=1_000.0, rate=0.20
    )
    assert result.fee == 0.0
    assert result.price_after == 0.95
    assert result.high_watermark == 1.00

    # Recovering to the old watermark still earns nothing.
    result = performance_fee(1.00, result.high_watermark, 1_000.0, 0.20)
    assert result.fee == 0.0


def test_watermark_ratchets_up_after_a_fee():
    result = performance_fee(
        price_before=1.10, high_watermark=1.00, shares=1_000.0, rate=0.20
    )
    assert result.fee == pytest.approx(20.0)
    assert result.price_after == pytest.approx(1.08)
    assert result.high_watermark == pytest.approx(1.08)
    # No second fee on the same gain.
    assert performance_fee(1.08, result.high_watermark, 1_000.0, 0.20).fee == 0.0


def test_hurdle_shortfall_is_carried_forward():
    # Year 1: 2% return against a 5% hurdle: no fee, and the hurdle keeps accruing.
    year1 = performance_fee(1.02, 1.00, 1_000.0, 0.20, hurdle_rate=0.05, dt_years=1.0)
    assert year1.fee == 0.0
    assert year1.high_watermark == pytest.approx(1.05)
    # Year 2: the fee applies only above 1.05 * 1.05.
    year2 = performance_fee(
        1.20, year1.high_watermark, 1_000.0, 0.20, hurdle_rate=0.05, dt_years=1.0
    )
    assert year2.hurdle_price == pytest.approx(1.1025)
    assert year2.fee == pytest.approx(0.20 * (1.20 - 1.1025) * 1_000.0)


def test_fee_schedule_validation():
    with pytest.raises(ValueError):
        FeeSchedule(performance_rate=1.0)
    with pytest.raises(ValueError):
        FeeSchedule(crystallisation_days=0)
