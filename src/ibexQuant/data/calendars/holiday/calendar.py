# ibexQuant\src\ibexQuant\data\calendars\holiday\calendar.py

"""
TradingCalendar from a hand-kept list of holidays (ADR 0019, I1.13).

Data source and provenance
--------------------------
One YAML file per calendar, ``calendars/<name>.yaml`` under the overrides root, kept in
the private ``ibexquant-data-config`` repository. Each file names its source (B3's
*Ofícios Circulares* of the yearly holiday calendar; ANBIMA's list of national holidays)
and the range it is complete for. The format is the same for every calendar:

.. code-block:: yaml

    version: 1
    calendar: b3
    description: B3 trading days (equities and listed derivatives)
    source: B3, calendário de negociação
    complete_from: 2026-01-01
    complete_to: 2027-12-31
    holidays:
      - date: 2026-11-20
        name: Dia Nacional de Zumbi e da Consciência Negra
        source: Ofício Circular 054/2025-VNC  # optional; defaults to the file's source

Contract
--------
- A session is a weekday that is not a holiday. Holidays on weekends may be listed (ANBIMA
  lists them) and change nothing.
- The calendar answers only inside ``[complete_from, complete_to]``. A date outside raises
  :class:`CalendarCoverageError`, so a list that has run out never passes for a year
  without holidays.
- Holidays are in date order and each date appears once; two holidays on the same day
  share one entry, with both names.

What does not belong here
-------------------------
- Hours of a session — see ``ibexQuant.data.calendars.intraday``.
- Counting conventions built on the sessions (business days between two dates for an
  interest rate): they belong to the consumer that needs them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from ibexQuant.data.calendars.calendar import TradingCalendar
from ibexQuant.data.ingestion.provider import DateLike
from ibexQuant.data.reference.documents import (
    check_keys,
    read_document,
    require_date,
    require_list,
    require_text,
)
from ibexQuant.data.reference.overrides import OverridesFormatError

CALENDARS_FOLDER: Final[str] = "calendars"

_TOP_KEYS: Final[frozenset[str]] = frozenset(
    {"calendar", "description", "source", "complete_from", "complete_to", "holidays"}
)
_ENTRY_KEYS: Final[frozenset[str]] = frozenset({"date", "name"})
_ENTRY_OPTIONAL: Final[frozenset[str]] = frozenset({"source"})


class CalendarCoverageError(ValueError):
    """A date outside the range a holiday list is complete for."""


@dataclass(frozen=True, slots=True)
class Holiday:
    """A day without sessions, its name and where it comes from."""

    date: pd.Timestamp
    name: str
    source: str


class HolidayCalendar(TradingCalendar):
    """
    Sessions as the weekdays of a range minus a list of holidays.

    Parameters
    ----------
    name : str
        Short name of the calendar, e.g. ``"b3"`` or ``"anbima"``.
    description, source : str
        What the calendar is, and where its list comes from.
    complete_from, complete_to : pandas.Timestamp
        The range, inclusive, the list of holidays is complete for.
    holidays : sequence of Holiday
        In date order, each date once, inside the range.
    sha256 : str, optional
        Hash of the file the calendar was read from.

    Raises
    ------
    ValueError
        If the range is reversed, or a holiday is out of order, repeated or outside it.
    """

    def __init__(
        self,
        name: str,
        description: str,
        source: str,
        complete_from: pd.Timestamp,
        complete_to: pd.Timestamp,
        holidays: Sequence[Holiday],
        sha256: str | None = None,
    ) -> None:
        if complete_from > complete_to:
            raise ValueError(f"complete_from {complete_from.date()} is after complete_to.")
        dates = pd.DatetimeIndex([holiday.date for holiday in holidays])
        if not dates.is_monotonic_increasing or dates.has_duplicates:
            raise ValueError("Holidays must be in date order, each date once.")
        outside = dates[(dates < complete_from) | (dates > complete_to)]
        if len(outside):
            raise ValueError(
                f"Holiday {outside[0].date()} is outside "
                f"{complete_from.date()} to {complete_to.date()}."
            )
        self.name: str = name
        self.description: str = description
        self.source: str = source
        self.complete_from: pd.Timestamp = complete_from
        self.complete_to: pd.Timestamp = complete_to
        self.holidays: tuple[Holiday, ...] = tuple(holidays)
        self.sha256: str | None = sha256
        self._holiday_dates: pd.DatetimeIndex = dates

    # --- Sessions ---

    def valid_sessions(self, start: DateLike, end: DateLike) -> pd.DatetimeIndex:
        """See :meth:`TradingCalendar.valid_sessions`; raises outside the complete range."""
        first, last = self._day(start), self._day(end)
        if first > last:
            raise ValueError(f"start {first.date()} is after end {last.date()}.")
        days = pd.bdate_range(first, last)
        return days[~days.isin(self._holiday_dates)]

    def is_session(self, day: DateLike) -> bool:
        """Return whether ``day`` is a session."""
        timestamp = self._day(day)
        return timestamp.day_of_week < 5 and timestamp not in self._holiday_dates

    def session_on_or_after(self, day: DateLike) -> pd.Timestamp:
        """
        Return the first session on or after ``day``.

        Raises
        ------
        CalendarCoverageError
            If ``day`` is outside the complete range, or no session follows it inside it.
        """
        first = self._day(day)
        sessions = self.valid_sessions(first, self.complete_to)
        if sessions.empty:
            raise CalendarCoverageError(
                f"No session of '{self.name}' from {first.date()} to "
                f"{self.complete_to.date()}, the end of its holiday list."
            )
        return sessions[0]

    # --- Internals ---

    def _day(self, value: DateLike) -> pd.Timestamp:
        day = pd.Timestamp(value).normalize()
        if day < self.complete_from or day > self.complete_to:
            raise CalendarCoverageError(
                f"{day.date()} is outside the holiday list of '{self.name}', complete from "
                f"{self.complete_from.date()} to {self.complete_to.date()}."
            )
        return day


def load_holiday_calendar(root: Path, name: str) -> HolidayCalendar:
    """
    Read ``calendars/<name>.yaml`` from the overrides root.

    Parameters
    ----------
    root : Path
        The overrides root (see ``resolve_overrides_root``).
    name : str
        The calendar, e.g. ``"b3"``; it must match the file's ``calendar`` key.

    Returns
    -------
    HolidayCalendar

    Raises
    ------
    OverridesFormatError
        If the file is missing, breaks the schema, or its holidays are out of order,
        repeated or outside the complete range.
    """
    document = read_document(root / CALENDARS_FOLDER / f"{name}.yaml", required=_TOP_KEYS)
    where = str(document.path)
    content = document.content
    if require_text(content["calendar"], f"{where}: calendar") != name:
        raise OverridesFormatError(f"{where}: calendar must be '{name}', the file's name.")
    source = require_text(content["source"], f"{where}: source")
    holidays = []
    for index, value in enumerate(require_list(content["holidays"], f"{where}: holidays")):
        at = f"{where}: holidays[{index}]"
        entry = check_keys(value, _ENTRY_KEYS, _ENTRY_OPTIONAL, at)
        holidays.append(
            Holiday(
                date=require_date(entry["date"], f"{at}.date"),
                name=require_text(entry["name"], f"{at}.name"),
                source=require_text(entry["source"], f"{at}.source")
                if "source" in entry
                else source,
            )
        )
    description = require_text(content["description"], f"{where}: description")
    complete_from = require_date(content["complete_from"], f"{where}: complete_from")
    complete_to = require_date(content["complete_to"], f"{where}: complete_to")
    try:
        return HolidayCalendar(
            name=name,
            description=description,
            source=source,
            complete_from=complete_from,
            complete_to=complete_to,
            holidays=holidays,
            sha256=document.sha256,
        )
    except ValueError as error:
        raise OverridesFormatError(f"{where}: {error}") from error
