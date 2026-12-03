# ibexQuant\src\ibexQuant\data\calendars\intraday\hours.py

"""
Trading hours of B3 product groups, by period of validity (ADR 0019, I1.9 and I1.13).

Data source and provenance
--------------------------
``intraday/trading_hours.yaml`` under the overrides root, kept by hand from B3's
*Ofícios Circulares* of new trading hours (B3 changes them twice a year, following
daylight saving time in the United States and Europe). Each regime cites its *Ofício*;
a value B3 does not publish, such as the end of the closing call, says so in ``notes``.

.. code-block:: yaml

    version: 1
    calendar: b3
    groups:
      - group: index_futures
        products: [WIN, IND]
        regimes:
          - effective_from: 2026-11-03
            source: Ofício Circular 055/2026-VNC, Anexo 1
            pre_opening: "08:55"
            continuous_start: "09:00"
            continuous_end: "18:25"
            closing_call_end: "18:30"
            expiring_contract_end: "18:00"
            settlement_start: "18:00"
            settlement_end: "18:15"
        exceptions:
          - session: 2027-02-10
            source: Ofício Circular 057/2026-VNC (Quarta-feira de Cinzas)
            pre_opening: "12:55"
            continuous_start: "13:00"

Contract
--------
- A group's regimes are in order and back to back: each starts the calendar day after
  the previous one ends. Only the last may leave ``effective_to`` out, meaning "in force
  until B3 publishes the next change".
- An exception replaces some times of one session and keeps the regime's others; the
  result must still be in order.
- A product belongs to one group.

What does not belong here
-------------------------
- Which days are sessions — see ``ibexQuant.data.calendars.holiday``.
- Times as instants of a session, the bar grid — see ``IntradayCalendar``.
- Which contract expires on a session — see ``ibexQuant.data.reference.futures``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from ibexQuant.data.reference.documents import (
    check_keys,
    read_document,
    require_clock,
    require_date,
    require_list,
    require_text,
)
from ibexQuant.data.reference.overrides import OverridesFormatError

HOURS_FILE: Final[Path] = Path("intraday", "trading_hours.yaml")

TIME_FIELDS: Final[tuple[str, ...]] = (
    "pre_opening",
    "continuous_start",
    "continuous_end",
    "closing_call_end",
    "expiring_contract_end",
    "settlement_start",
    "settlement_end",
)

_TOP_KEYS: Final[frozenset[str]] = frozenset({"calendar", "groups"})
_GROUP_KEYS: Final[frozenset[str]] = frozenset({"group", "products", "regimes"})
_GROUP_OPTIONAL: Final[frozenset[str]] = frozenset({"exceptions"})
_REGIME_KEYS: Final[frozenset[str]] = frozenset({"effective_from", "source", *TIME_FIELDS})
_REGIME_OPTIONAL: Final[frozenset[str]] = frozenset({"effective_to", "notes"})
_EXCEPTION_KEYS: Final[frozenset[str]] = frozenset({"session", "source"})
_EXCEPTION_OPTIONAL: Final[frozenset[str]] = frozenset({*TIME_FIELDS, "notes"})
_ONE_DAY: Final[pd.Timedelta] = pd.Timedelta(days=1)


class UnknownProductError(KeyError):
    """A product that belongs to no group of the trading hours."""


@dataclass(frozen=True, slots=True)
class SessionTimes:
    """
    The times of day of one session's phases.

    Attributes
    ----------
    pre_opening : datetime.time
        Orders accepted, no trades.
    continuous_start, continuous_end : datetime.time
        Continuous trading; the opening call executes at its start.
    closing_call_end : datetime.time
        Nominal end of the closing call, which starts at ``continuous_end``.
    expiring_contract_end : datetime.time
        End of trading of the contract that expires on the session.
    settlement_start, settlement_end : datetime.time
        Window of the trades that set the settlement price.

    Raises
    ------
    ValueError
        If the times are out of order.
    """

    pre_opening: dt.time
    continuous_start: dt.time
    continuous_end: dt.time
    closing_call_end: dt.time
    expiring_contract_end: dt.time
    settlement_start: dt.time
    settlement_end: dt.time

    def __post_init__(self) -> None:
        if not (
            self.pre_opening < self.continuous_start < self.continuous_end
            and self.continuous_end <= self.closing_call_end
        ):
            raise ValueError(
                "Times must follow pre_opening < continuous_start < continuous_end "
                "<= closing_call_end."
            )
        if not self.continuous_start < self.expiring_contract_end <= self.continuous_end:
            raise ValueError("expiring_contract_end must fall within continuous trading.")
        if not self.settlement_start < self.settlement_end:
            raise ValueError("settlement_start must come before settlement_end.")


@dataclass(frozen=True, slots=True)
class Regime:
    """The times of a group in force from ``effective_from`` to ``effective_to``."""

    effective_from: pd.Timestamp
    effective_to: pd.Timestamp | None
    times: SessionTimes
    source: str
    notes: str | None = None

    def covers(self, session: pd.Timestamp) -> bool:
        """Return whether ``session`` falls in the regime's validity."""
        return self.effective_from <= session and (
            self.effective_to is None or session <= self.effective_to
        )


@dataclass(frozen=True, slots=True)
class SessionException:
    """Times of one session that differ from its regime (already merged with it)."""

    session: pd.Timestamp
    times: SessionTimes
    source: str
    notes: str | None = None


class ProductGroup:
    """
    Products that share trading hours, with their regimes and exceptions.

    Raises
    ------
    ValueError
        If there is no product or regime, the regimes are not back to back, an open-ended
        regime is not the last, an exception falls outside every regime, or a session has
        two exceptions.
    """

    def __init__(
        self,
        name: str,
        products: Sequence[str],
        regimes: Sequence[Regime],
        exceptions: Sequence[SessionException] = (),
    ) -> None:
        if not products or not regimes:
            raise ValueError(f"Group '{name}' needs at least one product and one regime.")
        for previous, current in zip(regimes, regimes[1:], strict=False):
            if previous.effective_to is None:
                raise ValueError(f"Group '{name}': only the last regime may be open-ended.")
            if current.effective_from != previous.effective_to + _ONE_DAY:
                raise ValueError(
                    f"Group '{name}': the regime from {current.effective_from.date()} does "
                    f"not start the day after the one ending {previous.effective_to.date()}."
                )
        for regime in regimes:
            if regime.effective_to is not None and regime.effective_to < regime.effective_from:
                raise ValueError(
                    f"Group '{name}': regime from {regime.effective_from.date()} ends "
                    "before it starts."
                )
        by_session: dict[pd.Timestamp, SessionException] = {}
        for exception in exceptions:
            if exception.session in by_session:
                raise ValueError(f"Group '{name}': two exceptions for {exception.session.date()}.")
            if not any(regime.covers(exception.session) for regime in regimes):
                raise ValueError(
                    f"Group '{name}': exception {exception.session.date()} is outside "
                    "every regime."
                )
            by_session[exception.session] = exception
        self.name: str = name
        self.products: tuple[str, ...] = tuple(products)
        self.regimes: tuple[Regime, ...] = tuple(regimes)
        self.exceptions: Mapping[pd.Timestamp, SessionException] = by_session

    def regime(self, session: pd.Timestamp) -> Regime:
        """
        Return the regime in force on ``session``.

        Raises
        ------
        ValueError
            If no regime covers it.
        """
        for regime in self.regimes:
            if regime.covers(session):
                return regime
        raise ValueError(f"Group '{self.name}' has no trading hours for {session.date()}.")

    def times(self, session: pd.Timestamp) -> tuple[SessionTimes, str]:
        """
        Return the times of ``session`` and the source they come from.

        Raises
        ------
        ValueError
            If no regime covers the session.
        """
        exception = self.exceptions.get(session)
        if exception is not None:
            return exception.times, exception.source
        regime = self.regime(session)
        return regime.times, regime.source


@dataclass(frozen=True, slots=True)
class TradingHours:
    """
    The groups of ``trading_hours.yaml``.

    Attributes
    ----------
    calendar : str
        Name of the holiday calendar whose sessions these hours apply to.
    groups : tuple[ProductGroup, ...]
    sha256 : str or None
        Hash of the file read.
    """

    calendar: str
    groups: tuple[ProductGroup, ...]
    sha256: str | None = None

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for group in self.groups:
            repeated = seen.intersection(group.products)
            if repeated:
                raise ValueError(f"Product(s) {sorted(repeated)} belong to two groups.")
            seen.update(group.products)

    def group(self, product: str) -> ProductGroup:
        """
        Return the group of ``product``.

        Raises
        ------
        UnknownProductError
            If no group lists it.
        """
        for group in self.groups:
            if product in group.products:
                return group
        raise UnknownProductError(f"No trading hours for product '{product}'.")


def load_trading_hours(root: Path) -> TradingHours:
    """
    Read ``intraday/trading_hours.yaml`` from the overrides root.

    Parameters
    ----------
    root : Path
        The overrides root (see ``resolve_overrides_root``).

    Returns
    -------
    TradingHours

    Raises
    ------
    OverridesFormatError
        If the file is missing or breaks the schema or the contract above.
    """
    document = read_document(root / HOURS_FILE, required=_TOP_KEYS)
    where = str(document.path)
    try:
        groups = tuple(
            _group(value, f"{where}: groups[{index}]")
            for index, value in enumerate(require_list(document.content["groups"], where))
        )
        return TradingHours(
            calendar=require_text(document.content["calendar"], f"{where}: calendar"),
            groups=groups,
            sha256=document.sha256,
        )
    except OverridesFormatError:
        raise
    except ValueError as error:
        raise OverridesFormatError(f"{where}: {error}") from error


def _group(value: object, where: str) -> ProductGroup:
    entry = check_keys(value, _GROUP_KEYS, _GROUP_OPTIONAL, where)
    products = [
        require_text(product, f"{where}.products[{index}]")
        for index, product in enumerate(require_list(entry["products"], f"{where}.products"))
    ]
    regimes = [
        _regime(item, f"{where}.regimes[{index}]")
        for index, item in enumerate(require_list(entry["regimes"], f"{where}.regimes"))
    ]
    exceptions = [
        _exception(item, regimes, f"{where}.exceptions[{index}]")
        for index, item in enumerate(
            require_list(entry["exceptions"], f"{where}.exceptions")
            if "exceptions" in entry
            else []
        )
    ]
    return ProductGroup(
        name=require_text(entry["group"], f"{where}.group"),
        products=products,
        regimes=regimes,
        exceptions=exceptions,
    )


def _regime(value: object, where: str) -> Regime:
    entry = check_keys(value, _REGIME_KEYS, _REGIME_OPTIONAL, where)
    return Regime(
        effective_from=require_date(entry["effective_from"], f"{where}.effective_from"),
        effective_to=require_date(entry["effective_to"], f"{where}.effective_to")
        if "effective_to" in entry
        else None,
        times=_times(entry, where),
        source=require_text(entry["source"], f"{where}.source"),
        notes=require_text(entry["notes"], f"{where}.notes") if "notes" in entry else None,
    )


def _exception(value: object, regimes: Sequence[Regime], where: str) -> SessionException:
    entry = check_keys(value, _EXCEPTION_KEYS, _EXCEPTION_OPTIONAL, where)
    session = require_date(entry["session"], f"{where}.session")
    changed = {
        field: require_clock(entry[field], f"{where}.{field}")
        for field in TIME_FIELDS
        if field in entry
    }
    if not changed:
        raise OverridesFormatError(f"{where}: an exception must change at least one time.")
    base = next((regime for regime in regimes if regime.covers(session)), None)
    if base is None:
        raise OverridesFormatError(f"{where}: {session.date()} is outside every regime.")
    try:
        times = dataclasses.replace(base.times, **changed)
    except ValueError as error:
        raise OverridesFormatError(f"{where}: {error}") from error
    return SessionException(
        session=session,
        times=times,
        source=require_text(entry["source"], f"{where}.source"),
        notes=require_text(entry["notes"], f"{where}.notes") if "notes" in entry else None,
    )


def _times(entry: Mapping[str, object], where: str) -> SessionTimes:
    clocks = {field: require_clock(entry[field], f"{where}.{field}") for field in TIME_FIELDS}
    try:
        return SessionTimes(**clocks)
    except ValueError as error:
        raise OverridesFormatError(f"{where}: {error}") from error
