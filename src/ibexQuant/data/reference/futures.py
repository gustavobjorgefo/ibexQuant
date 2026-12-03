# ibexQuant\src\ibexQuant\data\reference\futures.py

"""
Specifications of B3 futures and their contract codes (ADR 0019, I1.14).

Data source and provenance
--------------------------
``futures/contract_specs.yaml`` under the overrides root, kept by hand from B3's contract
specification pages. A product's specification is versioned by ``effective_from``, so a
change (a new multiplier, other contract months) keeps the history:

.. code-block:: yaml

    version: 1
    products:
      - product: WIN
        name: Futuro Mini de Ibovespa
        calendar: b3
        specs:
          - effective_from: 2026-01-01
            multiplier: 0.20
            tick_size: 5
            contract_months: [G, J, M, Q, V, Z]
            expiry_rule: wednesday_nearest_15th
            source: B3, especificação do Futuro Mini de Ibovespa

Contract
--------
- A contract code is the product, the month letter and the year's last two digits:
  ``WINZ26`` is the WIN of December 2026. Month letters follow the futures convention
  (``F`` January to ``Z`` December).
- The last trading day is the rule's day in the contract month, moved to the next session
  of the product's calendar when it is not a session. The specification in force on the
  first day of the contract month applies.
- ``wednesday_nearest_15th``: when the 15th is a Sunday, the Wednesdays before and after
  are equally near and B3 takes the later one (WING26 expired on 2026-02-18).

What does not belong here
-------------------------
- The registry of contracts actually listed and traded, joined with B3's daily
  ``InstrumentsDerivatives`` — see the registry build (ADR 0019, I1.14).
- Times of day of the last trading day — see ``IntradayCalendar``.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

import pandas as pd

from ibexQuant.data.calendars.holiday.calendar import HolidayCalendar
from ibexQuant.data.reference.documents import (
    check_keys,
    read_document,
    require_date,
    require_list,
    require_text,
)
from ibexQuant.data.reference.overrides import OverridesFormatError

SPECS_FILE: Final[Path] = Path("futures", "contract_specs.yaml")
MONTH_CODES: Final[dict[str, int]] = {
    "F": 1, "G": 2, "H": 3, "J": 4, "K": 5, "M": 6,
    "N": 7, "Q": 8, "U": 9, "V": 10, "X": 11, "Z": 12,
}  # fmt: skip

_MONTH_LETTERS: Final[dict[int, str]] = {month: code for code, month in MONTH_CODES.items()}
_SYMBOL_PATTERN: Final[re.Pattern[str]] = re.compile(r"^([A-Z0-9]{3})([FGHJKMNQUVXZ])(\d{2})$")
_TOP_KEYS: Final[frozenset[str]] = frozenset({"products"})
_PRODUCT_KEYS: Final[frozenset[str]] = frozenset({"product", "name", "calendar", "specs"})
_SPEC_KEYS: Final[frozenset[str]] = frozenset(
    {"effective_from", "multiplier", "tick_size", "contract_months", "expiry_rule", "source"}
)
_WEDNESDAY: Final[int] = 2
_RULE_DAY: Final[int] = 15


class ExpiryRule(StrEnum):
    """How the last trading day of a contract month is found."""

    WEDNESDAY_NEAREST_15TH = "wednesday_nearest_15th"


@dataclass(frozen=True, slots=True)
class ContractSpec:
    """
    A product's specification from ``effective_from`` on.

    Raises
    ------
    ValueError
        If the multiplier or tick size is not positive, or the contract months are empty,
        repeated or not months.
    """

    effective_from: pd.Timestamp
    multiplier: float
    tick_size: float
    contract_months: tuple[int, ...]
    expiry_rule: ExpiryRule
    source: str

    def __post_init__(self) -> None:
        if self.multiplier <= 0 or self.tick_size <= 0:
            raise ValueError("multiplier and tick_size must be positive.")
        months = self.contract_months
        if not months or len(set(months)) != len(months) or not set(months) <= set(range(1, 13)):
            raise ValueError(f"contract_months must be distinct months, got {months}.")


class ProductSpecs:
    """
    The specifications of one product, in time order.

    Raises
    ------
    ValueError
        If there is no specification, or they are out of order or start on the same day.
    """

    def __init__(
        self, product: str, name: str, calendar: str, specs: Sequence[ContractSpec]
    ) -> None:
        starts = pd.DatetimeIndex([spec.effective_from for spec in specs])
        if not len(starts) or not starts.is_monotonic_increasing or starts.has_duplicates:
            raise ValueError(
                f"Product '{product}': specs must be in order of effective_from, each once."
            )
        self.product: str = product
        self.name: str = name
        self.calendar: str = calendar
        self.specs: tuple[ContractSpec, ...] = tuple(specs)

    def in_force(self, day: pd.Timestamp) -> ContractSpec:
        """
        Return the specification in force on ``day``.

        Raises
        ------
        ValueError
            If ``day`` is before the first specification.
        """
        for spec in reversed(self.specs):
            if spec.effective_from <= day:
                return spec
        raise ValueError(f"Product '{self.product}' has no specification on {day.date()}.")

    def last_trading_date(self, year: int, month: int, calendar: HolidayCalendar) -> pd.Timestamp:
        """
        Return the last trading day of the contract of ``year`` and ``month``.

        Parameters
        ----------
        year, month : int
        calendar : HolidayCalendar
            The product's calendar; its name must be :attr:`calendar`.

        Raises
        ------
        ValueError
            If the calendar is another one, or ``month`` is not a contract month.
        CalendarCoverageError
            If the calendar's holiday list does not reach the day.
        """
        if calendar.name != self.calendar:
            raise ValueError(f"Product '{self.product}' uses calendar '{self.calendar}'.")
        spec = self.in_force(pd.Timestamp(year, month, 1))
        if month not in spec.contract_months:
            raise ValueError(f"{month} is not a contract month of '{self.product}'.")
        return calendar.session_on_or_after(expiry_anchor(year, month, spec.expiry_rule))


@dataclass(frozen=True, slots=True)
class FuturesSpecs:
    """The products of ``contract_specs.yaml`` and the hash of the file read."""

    products: dict[str, ProductSpecs]
    sha256: str | None = None

    def product(self, code: str) -> ProductSpecs:
        """
        Return the specifications of ``code``.

        Raises
        ------
        KeyError
            If the product is not in the file.
        """
        try:
            return self.products[code]
        except KeyError:
            raise KeyError(f"No specification for product '{code}'.") from None


# --- Contract codes and rules ---


def contract_symbol(product: str, year: int, month: int) -> str:
    """Return the code of the contract of ``product`` for ``year`` and ``month``."""
    return f"{product}{_MONTH_LETTERS[month]}{year % 100:02d}"


def parse_contract_symbol(symbol: str) -> tuple[str, int, int]:
    """
    Return ``(product, year, month)`` of a contract code such as ``WINZ26``.

    Years are read in the 2000s.

    Raises
    ------
    ValueError
        If ``symbol`` is not a product of three characters, a month letter and two digits.
    """
    match = _SYMBOL_PATTERN.match(symbol)
    if match is None:
        raise ValueError(f"{symbol!r} is not a futures contract code such as 'WINZ26'.")
    return match.group(1), 2000 + int(match.group(3)), MONTH_CODES[match.group(2)]


def expiry_anchor(year: int, month: int, rule: ExpiryRule) -> pd.Timestamp:
    """
    Return the calendar day a rule points to, before moving it to a session.

    For :attr:`ExpiryRule.WEDNESDAY_NEAREST_15TH`, the Wednesday at most three days from the
    15th; when the 15th is a Sunday, the later of the two.
    """
    fifteenth = dt.date(year, month, _RULE_DAY)
    # Offsets run from -3 to +3; a Sunday's tie (-4 or +3) resolves to +3, the later one.
    offset = (_WEDNESDAY - fifteenth.weekday() + 3) % 7 - 3
    return pd.Timestamp(fifteenth + dt.timedelta(days=offset))


# --- Loading ---


def load_futures_specs(root: Path) -> FuturesSpecs:
    """
    Read ``futures/contract_specs.yaml`` from the overrides root.

    Raises
    ------
    OverridesFormatError
        If the file is missing or breaks the schema or the contract above.
    """
    document = read_document(root / SPECS_FILE, required=_TOP_KEYS)
    where = str(document.path)
    products: dict[str, ProductSpecs] = {}
    for index, value in enumerate(require_list(document.content["products"], where)):
        at = f"{where}: products[{index}]"
        entry = check_keys(value, _PRODUCT_KEYS, frozenset(), at)
        code = require_text(entry["product"], f"{at}.product")
        if code in products:
            raise OverridesFormatError(f"{at}: product '{code}' appears twice.")
        specs = [
            _spec(item, f"{at}.specs[{position}]")
            for position, item in enumerate(require_list(entry["specs"], f"{at}.specs"))
        ]
        name = require_text(entry["name"], f"{at}.name")
        calendar = require_text(entry["calendar"], f"{at}.calendar")
        try:
            products[code] = ProductSpecs(product=code, name=name, calendar=calendar, specs=specs)
        except ValueError as error:
            raise OverridesFormatError(f"{at}: {error}") from error
    return FuturesSpecs(products=products, sha256=document.sha256)


def _spec(value: object, where: str) -> ContractSpec:
    entry = check_keys(value, _SPEC_KEYS, frozenset(), where)
    letters = require_list(entry["contract_months"], f"{where}.contract_months")
    if not all(isinstance(letter, str) and letter in MONTH_CODES for letter in letters):
        raise OverridesFormatError(
            f"{where}.contract_months must be month letters among {''.join(MONTH_CODES)}."
        )
    rule = require_text(entry["expiry_rule"], f"{where}.expiry_rule")
    if rule not in ExpiryRule:
        raise OverridesFormatError(
            f"{where}.expiry_rule must be one of {[item.value for item in ExpiryRule]}."
        )
    try:
        return ContractSpec(
            effective_from=require_date(entry["effective_from"], f"{where}.effective_from"),
            multiplier=_number(entry["multiplier"], f"{where}.multiplier"),
            tick_size=_number(entry["tick_size"], f"{where}.tick_size"),
            contract_months=tuple(MONTH_CODES[str(letter)] for letter in letters),
            expiry_rule=ExpiryRule(rule),
            source=require_text(entry["source"], f"{where}.source"),
        )
    except OverridesFormatError:
        raise
    except ValueError as error:
        raise OverridesFormatError(f"{where}: {error}") from error


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise OverridesFormatError(f"{where} must be a number.")
    return float(value)
