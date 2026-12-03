# ibexQuant\src\ibexQuant\data\calendars\intraday\calendar.py

"""
Sessions, phases and bar grid of B3 intraday trading (ADR 0019, I1.8, I1.9 and I1.13).

Responsibility
--------------
Join a :class:`HolidayCalendar` (which days are sessions) with :class:`TradingHours`
(when each phase of a session starts and ends) and turn them into instants of the
session's time zone: the phases of a session, the window whose trades build bars, and
the labels of the bars.

Contract
--------
- Instants are tz-aware in ``America/Sao_Paulo`` (D0.4 of ADR 0002; B3 publishes trade
  times in that zone, without daylight saving time since 2019).
- The window of a session is ``[continuous_start, closing_call_end + 2 minutes)``: the
  opening call executes at the start of continuous trading, and the closing call ends at a
  random moment after its nominal end (I1.9).
- Bars are labelled by their end (I1.8): label *t* covers ``[t - frequency, t)``. The grid
  is anchored to the clock, and holds every label whose interval meets the window.

What does not belong here
-------------------------
- Which contract expires on a session — see ``ibexQuant.data.reference.futures``; the
  calendar only gives the time its trading ends.
- Building bars from trades — see the intraday build (ADR 0019, I1.16).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Final

import pandas as pd

from ibexQuant.data.calendars.calendar import TradingCalendar
from ibexQuant.data.calendars.holiday.calendar import HolidayCalendar
from ibexQuant.data.calendars.intraday.hours import TradingHours
from ibexQuant.data.ingestion.provider import DateLike

B3_TIMEZONE: Final[str] = "America/Sao_Paulo"
BASE_FREQUENCY: Final[str] = "5min"
CLOSING_CALL_TOLERANCE: Final[pd.Timedelta] = pd.Timedelta(minutes=2)

_ONE_DAY: Final[pd.Timedelta] = pd.Timedelta(days=1)


class NotASessionError(ValueError):
    """A day without a trading session."""


@dataclass(frozen=True, slots=True)
class SessionPhases:
    """
    The phases of one session of one product, as tz-aware instants.

    Attributes
    ----------
    session : pandas.Timestamp
        The session's day, at midnight, without time zone.
    product : str
    pre_opening, continuous_start, continuous_end, closing_call_end : pandas.Timestamp
    expiring_contract_end : pandas.Timestamp
        End of trading of the contract that expires on this session.
    settlement_start, settlement_end : pandas.Timestamp
    source : str
        The *Ofício Circular* the times come from.
    """

    session: pd.Timestamp
    product: str
    pre_opening: pd.Timestamp
    continuous_start: pd.Timestamp
    continuous_end: pd.Timestamp
    closing_call_end: pd.Timestamp
    expiring_contract_end: pd.Timestamp
    settlement_start: pd.Timestamp
    settlement_end: pd.Timestamp
    source: str


class IntradayCalendar(TradingCalendar):
    """
    B3 sessions with their phases and bar grid.

    Parameters
    ----------
    holidays : HolidayCalendar
        The calendar the sessions come from; its name must be ``hours.calendar``.
    hours : TradingHours

    Raises
    ------
    ValueError
        If the hours belong to another calendar, or an exception of the hours falls on a
        day that is not a session.
    """

    def __init__(self, holidays: HolidayCalendar, hours: TradingHours) -> None:
        if hours.calendar != holidays.name:
            raise ValueError(
                f"Trading hours are for calendar '{hours.calendar}', not '{holidays.name}'."
            )
        for group in hours.groups:
            for session in group.exceptions:
                if not holidays.is_session(session):
                    raise ValueError(
                        f"Group '{group.name}': exception {session.date()} is not a session."
                    )
        self.holidays: HolidayCalendar = holidays
        self.hours: TradingHours = hours

    # --- Sessions ---

    def valid_sessions(self, start: DateLike, end: DateLike) -> pd.DatetimeIndex:
        """See :meth:`TradingCalendar.valid_sessions`."""
        return self.holidays.valid_sessions(start, end)

    def phases(self, session: DateLike, product: str) -> SessionPhases:
        """
        Return the phases of ``session`` for ``product``.

        Raises
        ------
        NotASessionError
            If ``session`` is not a session.
        UnknownProductError
            If ``product`` has no trading hours.
        ValueError
            If no regime covers the session.
        """
        day = pd.Timestamp(session).normalize()
        if not self.holidays.is_session(day):
            raise NotASessionError(f"{day.date()} is not a session of '{self.holidays.name}'.")
        times, source = self.hours.group(product).times(day)

        def instant(clock: dt.time) -> pd.Timestamp:
            return pd.Timestamp.combine(day.date(), clock).tz_localize(B3_TIMEZONE)

        return SessionPhases(
            session=day,
            product=product,
            pre_opening=instant(times.pre_opening),
            continuous_start=instant(times.continuous_start),
            continuous_end=instant(times.continuous_end),
            closing_call_end=instant(times.closing_call_end),
            expiring_contract_end=instant(times.expiring_contract_end),
            settlement_start=instant(times.settlement_start),
            settlement_end=instant(times.settlement_end),
            source=source,
        )

    # --- Window and grid ---

    def window(self, session: DateLike, product: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        """
        Return the half-open window ``[start, end)`` of the trades that build bars.

        Raises
        ------
        Same as :meth:`phases`.
        """
        phases = self.phases(session, product)
        return phases.continuous_start, phases.closing_call_end + CLOSING_CALL_TOLERANCE

    def grid(
        self, session: DateLike, product: str, frequency: str = BASE_FREQUENCY
    ) -> pd.DatetimeIndex:
        """
        Return the labels of the bars of ``session``, each the end of its interval.

        Parameters
        ----------
        session : str or pandas.Timestamp
        product : str
        frequency : str
            A pandas time offset that divides a day evenly, ``"5min"`` by default.

        Raises
        ------
        ValueError
            If ``frequency`` is not positive or does not divide a day; and as
            :meth:`phases`.
        """
        step = pd.Timedelta(frequency)
        if step <= pd.Timedelta(0) or _ONE_DAY % step != pd.Timedelta(0):
            raise ValueError(f"Frequency {frequency!r} must be positive and divide a day.")
        start, end = self.window(session, product)
        return pd.date_range(start.floor(step) + step, end.ceil(step), freq=step)
