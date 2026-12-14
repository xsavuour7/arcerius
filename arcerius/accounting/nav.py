"""Net asset value and vault share accounting (Framework VII, section 7.4).

NAV is assets minus liabilities, read from the ledger. Shares are issued and
redeemed at the NAV per share that held *before* the flow, so a deposit or
withdrawal never changes what existing holders own. Integer division rounds
against the party who is transacting.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from arcerius.accounting.ledger import DEFAULT_ASSET, AccountType, Ledger


def nav_units(ledger: Ledger, asset: str = DEFAULT_ASSET) -> int:
    """NAV in base units of one asset: asset balances minus liabilities."""
    # Liabilities carry credit (negative) balances, so adding them subtracts.
    return ledger.total(AccountType.ASSET, asset) + ledger.total(
        AccountType.LIABILITY, asset
    )


def net_asset_value(ledger: Ledger, prices: Mapping[str, float] | None = None) -> float:
    """NAV in units of the numeraire: ``sum_k P_k * (assets_k - liabilities_k)``.

    ``prices`` maps each asset to its price in base units of the numeraire per
    base unit of the asset. Assets missing from ``prices`` raise ``KeyError``
    unless there is only the default asset, which is priced at 1.
    """
    if prices is None:
        prices = {DEFAULT_ASSET: 1.0}
    return float(
        sum(prices[asset] * nav_units(ledger, asset) for asset in ledger.assets())
    )


def shares_for_deposit(amount: int, nav_before: int, supply: int) -> int:
    """Shares issued for a deposit: ``d * S / NAV``, rounded down.

    The first deposit sets the share price to 1.
    """
    if amount < 0:
        raise ValueError("deposit cannot be negative")
    if supply == 0:
        return amount
    if nav_before <= 0:
        raise ValueError("cannot issue shares against a vault with no value")
    return amount * supply // nav_before


def assets_for_shares(shares: int, nav_before: int, supply: int) -> int:
    """Assets paid for redeemed shares: ``shares * NAV / S``, rounded down."""
    if not 0 <= shares <= supply:
        raise ValueError("cannot redeem more shares than exist")
    if supply == 0:
        return 0
    return shares * nav_before // supply


@dataclass
class ShareRegister:
    """Total share supply of the vault, in base units."""

    total_shares: int = 0

    def price(self, nav: int) -> float:
        """NAV per share. An empty vault is priced at 1."""
        if self.total_shares == 0:
            return 1.0
        return nav / self.total_shares

    def mint_for_deposit(self, amount: int, nav_before: int) -> int:
        minted = shares_for_deposit(amount, nav_before, self.total_shares)
        self.total_shares += minted
        return minted

    def burn_for_assets(self, shares: int, nav_before: int) -> int:
        paid = assets_for_shares(shares, nav_before, self.total_shares)
        self.total_shares -= shares
        return paid
