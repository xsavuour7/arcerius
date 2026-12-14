"""Double-entry journal in integer base units (Framework VII, section 7.4).

Amounts are signed integers: a debit is positive, a credit is negative. Every
journal entry must sum to zero for each asset, so the books always balance and
no rounding can creep in. Floats are converted at the boundary with
``to_units``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

DECIMALS = 6
UNIT = 10**DECIMALS
DEFAULT_ASSET = "USDC"


def to_units(amount: float) -> int:
    """Convert a currency amount to integer base units (round half to even)."""
    return round(amount * UNIT)


def from_units(units: int) -> float:
    return units / UNIT


class AccountType(Enum):
    ASSET = "asset"
    LIABILITY = "liability"
    EQUITY = "equity"
    INCOME = "income"
    EXPENSE = "expense"


class UnbalancedEntryError(ValueError):
    """Raised when the postings of an entry do not sum to zero for an asset."""


@dataclass(frozen=True)
class Posting:
    account: str
    amount: int
    asset: str = DEFAULT_ASSET


def debit(account: str, amount: int, asset: str = DEFAULT_ASSET) -> Posting:
    return Posting(account, _require_amount(amount), asset)


def credit(account: str, amount: int, asset: str = DEFAULT_ASSET) -> Posting:
    return Posting(account, -_require_amount(amount), asset)


def _require_amount(amount: int) -> int:
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise TypeError("amounts must be integers in base units")
    if amount < 0:
        raise ValueError("debit and credit amounts cannot be negative")
    return amount


@dataclass(frozen=True)
class JournalEntry:
    time: int
    memo: str
    postings: tuple[Posting, ...]


class Ledger:
    """An append-only journal with running balances per account and asset."""

    def __init__(self) -> None:
        self._types: dict[str, AccountType] = {}
        self._balances: dict[tuple[str, str], int] = {}
        self._entries: list[JournalEntry] = []

    def open_account(self, name: str, account_type: AccountType) -> None:
        if name in self._types:
            raise ValueError(f"account {name!r} already exists")
        self._types[name] = account_type

    @property
    def entries(self) -> tuple[JournalEntry, ...]:
        return tuple(self._entries)

    def account_type(self, name: str) -> AccountType:
        return self._types[name]

    def post(
        self, time: int, memo: str, postings: Iterable[Posting]
    ) -> JournalEntry | None:
        """Record an entry, or raise ``UnbalancedEntryError`` and record nothing.

        Zero-amount postings are dropped; an entry with nothing left is not
        recorded and ``None`` is returned.
        """
        kept = []
        totals: dict[str, int] = {}
        for posting in postings:
            if isinstance(posting.amount, bool) or not isinstance(posting.amount, int):
                raise TypeError("amounts must be integers in base units")
            if posting.account not in self._types:
                raise KeyError(f"unknown account {posting.account!r}")
            totals[posting.asset] = totals.get(posting.asset, 0) + posting.amount
            if posting.amount != 0:
                kept.append(posting)

        unbalanced = {asset: total for asset, total in totals.items() if total != 0}
        if unbalanced:
            raise UnbalancedEntryError(f"entry {memo!r} does not balance: {unbalanced}")
        if not kept:
            return None

        entry = JournalEntry(time, memo, tuple(kept))
        for posting in kept:
            key = (posting.account, posting.asset)
            self._balances[key] = self._balances.get(key, 0) + posting.amount
        self._entries.append(entry)
        return entry

    def balance(self, account: str, asset: str = DEFAULT_ASSET) -> int:
        """Signed balance: positive is a net debit, negative a net credit."""
        if account not in self._types:
            raise KeyError(f"unknown account {account!r}")
        return self._balances.get((account, asset), 0)

    def total(self, account_type: AccountType, asset: str = DEFAULT_ASSET) -> int:
        """Sum of signed balances over all accounts of one type."""
        return sum(
            amount
            for (account, held), amount in self._balances.items()
            if held == asset and self._types[account] is account_type
        )

    def assets(self) -> set[str]:
        return {asset for (_, asset) in self._balances}

    def trial_balance(self, asset: str = DEFAULT_ASSET) -> int:
        """Sum of every balance for the asset. Always zero for a valid ledger."""
        return sum(
            amount for (_, held), amount in self._balances.items() if held == asset
        )
