# ibexQuant\tests\data\calendars\intraday\test_calendar.py

"""IntradayCalendar: phases, window and bar grid of a session (ADR 0019, I1.8 and I1.9)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from support.calendars import write_references

from ibexQuant.data.calendars.holiday.calendar import load_holiday_calendar
from ibexQuant.data.calendars.intraday.calendar import (
    B3_TIMEZONE,
    IntradayCalendar,
    NotASessionError,
)
from ibexQuant.data.calendars.intraday.hours import (
    ProductGroup,
    SessionException,
    TradingHours,
    UnknownProductError,
    load_trading_hours,
)


def at(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=B3_TIMEZONE)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return write_references(tmp_path / "overrides")


@pytest.fixture
def calendar(root: Path) -> IntradayCalendar:
    return IntradayCalendar(load_holiday_calendar(root, "b3"), load_trading_hours(root))


def test_sessions_come_from_the_holiday_calendar(calendar: IntradayCalendar) -> None:
    sessions = calendar.valid_sessions("2026-10-30", "2026-11-04")
    assert sessions.strftime("%Y-%m-%d").tolist() == ["2026-10-30", "2026-11-03", "2026-11-04"]


def test_phases(calendar: IntradayCalendar) -> None:
    phases = calendar.phases("2026-10-14", "WIN")
    assert phases.session == pd.Timestamp("2026-10-14")
    assert phases.product == "WIN"
    assert phases.pre_opening == at("2026-10-14 08:55")
    assert phases.continuous_start == at("2026-10-14 09:00")
    assert phases.continuous_end == at("2026-10-14 18:25")
    assert phases.closing_call_end == at("2026-10-14 18:30")
    assert phases.expiring_contract_end == at("2026-10-14 17:00")
    assert (phases.settlement_start, phases.settlement_end) == (
        at("2026-10-14 17:00"),
        at("2026-10-14 17:15"),
    )
    assert phases.source == "Ofício Circular 005/2026-PRE"


def test_phases_of_an_exception(calendar: IntradayCalendar) -> None:
    phases = calendar.phases(pd.Timestamp("2027-02-10 15:00"), "IND")
    assert phases.continuous_start == at("2027-02-10 13:00")
    assert phases.source == "Ofício Circular 057/2026-VNC"


def test_phases_need_a_session_and_a_known_product(calendar: IntradayCalendar) -> None:
    with pytest.raises(NotASessionError, match="2026-11-20 is not a session of 'b3'"):
        calendar.phases("2026-11-20", "WIN")
    with pytest.raises(UnknownProductError):
        calendar.phases("2026-11-19", "WDO")


def test_window(calendar: IntradayCalendar) -> None:
    assert calendar.window("2026-11-19", "WIN") == (
        at("2026-11-19 09:00"),
        at("2026-11-19 18:32"),
    )


def test_grid_of_five_minutes(calendar: IntradayCalendar) -> None:
    grid = calendar.grid("2026-11-19", "WIN")
    assert str(grid.tz) == B3_TIMEZONE
    assert (grid[0], grid[-1]) == (at("2026-11-19 09:05"), at("2026-11-19 18:35"))
    assert len(grid) == 115
    assert (grid[1:] - grid[:-1]).unique().tolist() == [pd.Timedelta(minutes=5)]


def test_grid_of_fifteen_minutes_after_a_late_opening(calendar: IntradayCalendar) -> None:
    grid = calendar.grid("2027-02-10", "WIN", "15min")
    assert (grid[0], grid[-1]) == (at("2027-02-10 13:15"), at("2027-02-10 18:45"))


@pytest.mark.parametrize("frequency", ["0min", "-5min", "7min"])
def test_a_frequency_must_divide_a_day(calendar: IntradayCalendar, frequency: str) -> None:
    with pytest.raises(ValueError, match="must be positive and divide a day"):
        calendar.grid("2026-11-19", "WIN", frequency)


def test_hours_of_another_calendar(root: Path) -> None:
    hours = load_trading_hours(root)
    other = TradingHours(calendar="anbima", groups=hours.groups)
    with pytest.raises(ValueError, match="for calendar 'anbima', not 'b3'"):
        IntradayCalendar(load_holiday_calendar(root, "b3"), other)


def test_an_exception_must_be_a_session(root: Path) -> None:
    group = load_trading_hours(root).group("WIN")
    times, _ = group.times(pd.Timestamp("2026-11-03"))
    holiday = SessionException(pd.Timestamp("2026-11-20"), times, "tests")
    hours = TradingHours(
        calendar="b3", groups=(ProductGroup("g", ["WIN"], group.regimes, [holiday]),)
    )
    with pytest.raises(ValueError, match="exception 2026-11-20 is not a session"):
        IntradayCalendar(load_holiday_calendar(root, "b3"), hours)
