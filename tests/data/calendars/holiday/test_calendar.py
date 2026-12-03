# ibexQuant\tests\data\calendars\holiday\test_calendar.py

"""HolidayCalendar: sessions from a hand-kept list of holidays (ADR 0019, I1.13)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from support.calendars import B3_CALENDAR, write

from ibexQuant.data.calendars.calendar import TradingCalendar
from ibexQuant.data.calendars.holiday.calendar import (
    CalendarCoverageError,
    Holiday,
    HolidayCalendar,
    load_holiday_calendar,
)
from ibexQuant.data.reference.overrides import OverridesFormatError

DAY = pd.Timestamp


def calendar_with(
    holidays: list[str], start: str = "2026-01-01", end: str = "2026-12-31"
) -> HolidayCalendar:
    return HolidayCalendar(
        name="test",
        description="test calendar",
        source="tests",
        complete_from=DAY(start),
        complete_to=DAY(end),
        holidays=[Holiday(DAY(day), "holiday", "tests") for day in holidays],
    )


@pytest.fixture
def b3(tmp_path: Path) -> HolidayCalendar:
    write(tmp_path, "calendars/b3.yaml", B3_CALENDAR)
    return load_holiday_calendar(tmp_path, "b3")


# --- Loading ---


def test_load(tmp_path: Path, b3: HolidayCalendar) -> None:
    assert isinstance(b3, TradingCalendar)
    assert (b3.name, b3.description) == ("b3", "B3 trading days")
    assert b3.source == "B3, calendário de negociação"
    assert (b3.complete_from, b3.complete_to) == (DAY("2026-01-01"), DAY("2027-12-31"))
    assert len(b3.holidays) == 11
    path = tmp_path / "calendars" / "b3.yaml"
    assert b3.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_an_entry_source_overrides_the_file_source(b3: HolidayCalendar) -> None:
    by_date = {holiday.date: holiday for holiday in b3.holidays}
    assert by_date[DAY("2026-11-20")].source == "Ofício Circular 054/2025-VNC"
    assert by_date[DAY("2026-11-02")].source == "B3, calendário de negociação"


def test_the_calendar_must_match_the_file_name(tmp_path: Path) -> None:
    write(tmp_path, "calendars/anbima.yaml", B3_CALENDAR)
    with pytest.raises(OverridesFormatError, match="calendar must be 'anbima'"):
        load_holiday_calendar(tmp_path, "anbima")


def test_an_entry_with_an_unknown_key(tmp_path: Path) -> None:
    text = B3_CALENDAR.replace("name: Finados}", "name: Finados, observed: true}")
    write(tmp_path, "calendars/b3.yaml", text)
    with pytest.raises(OverridesFormatError, match=r"holidays\[3\]: unknown key"):
        load_holiday_calendar(tmp_path, "b3")


def test_out_of_order_holidays_are_a_format_error(tmp_path: Path) -> None:
    text = B3_CALENDAR.replace("2026-11-02", "2026-12-28")
    write(tmp_path, "calendars/b3.yaml", text)
    with pytest.raises(OverridesFormatError, match="b3.yaml: Holidays must be in date order"):
        load_holiday_calendar(tmp_path, "b3")


# --- Sessions ---


def test_sessions_skip_weekends_and_holidays(b3: HolidayCalendar) -> None:
    sessions = b3.valid_sessions("2026-12-23", "2027-01-04")
    assert sessions.strftime("%Y-%m-%d").tolist() == [
        "2026-12-23",
        "2026-12-28",
        "2026-12-29",
        "2026-12-30",
        "2027-01-04",
    ]


def test_is_session(b3: HolidayCalendar) -> None:
    assert b3.is_session("2026-11-03")
    assert not b3.is_session("2026-11-02")
    assert not b3.is_session(DAY("2026-11-07 10:30"))


def test_session_on_or_after(b3: HolidayCalendar) -> None:
    assert b3.session_on_or_after("2026-11-03") == DAY("2026-11-03")
    assert b3.session_on_or_after("2026-11-20") == DAY("2026-11-23")
    assert b3.session_on_or_after("2026-12-24") == DAY("2026-12-28")


def test_no_session_left_in_the_list() -> None:
    calendar = calendar_with([], end="2026-12-27")
    with pytest.raises(CalendarCoverageError, match="No session of 'test' from 2026-12-26"):
        calendar.session_on_or_after("2026-12-26")


def test_dates_outside_the_list_raise(b3: HolidayCalendar) -> None:
    with pytest.raises(CalendarCoverageError, match="2028-01-03 is outside"):
        b3.valid_sessions("2027-12-01", "2028-01-03")
    with pytest.raises(CalendarCoverageError, match="2025-12-31 is outside"):
        b3.is_session("2025-12-31")


def test_a_reversed_range_raises(b3: HolidayCalendar) -> None:
    with pytest.raises(ValueError, match="start 2026-11-05 is after end 2026-11-04"):
        b3.valid_sessions("2026-11-05", "2026-11-04")


# --- Invariants ---


def test_weekend_holidays_are_allowed() -> None:
    calendar = calendar_with(["2026-11-15"])
    assert calendar.valid_sessions("2026-11-13", "2026-11-16").size == 2


@pytest.mark.parametrize(
    ("holidays", "start", "end", "message"),
    [
        ([], "2026-12-31", "2026-01-01", "complete_from 2026-12-31 is after complete_to"),
        (["2026-11-02", "2026-10-12"], "2026-01-01", "2026-12-31", "date order"),
        (["2026-11-02", "2026-11-02"], "2026-01-01", "2026-12-31", "each date once"),
        (["2027-01-01"], "2026-01-01", "2026-12-31", "2027-01-01 is outside"),
    ],
)
def test_invariants(holidays: list[str], start: str, end: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        calendar_with(holidays, start, end)
