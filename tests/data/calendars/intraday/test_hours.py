# ibexQuant\tests\data\calendars\intraday\test_hours.py

"""Trading hours by regime and exception (ADR 0019, I1.9 and I1.13)."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import pandas as pd
import pytest
from support.calendars import TRADING_HOURS, write

from ibexQuant.data.calendars.intraday.hours import (
    ProductGroup,
    Regime,
    SessionException,
    SessionTimes,
    TradingHours,
    UnknownProductError,
    load_trading_hours,
)
from ibexQuant.data.reference.overrides import OverridesFormatError

DAY = pd.Timestamp
TIMES = SessionTimes(
    pre_opening=dt.time(8, 55),
    continuous_start=dt.time(9),
    continuous_end=dt.time(18, 25),
    closing_call_end=dt.time(18, 30),
    expiring_contract_end=dt.time(18),
    settlement_start=dt.time(18),
    settlement_end=dt.time(18, 15),
)


def regime(start: str, end: str | None = None) -> Regime:
    return Regime(DAY(start), DAY(end) if end else None, TIMES, "tests")


def load_with(tmp_path: Path, text: str) -> TradingHours:
    write(tmp_path, "intraday/trading_hours.yaml", text)
    return load_trading_hours(tmp_path)


# --- Loading ---


def test_load(tmp_path: Path) -> None:
    hours = load_with(tmp_path, TRADING_HOURS)
    path = tmp_path / "intraday" / "trading_hours.yaml"
    assert hours.calendar == "b3"
    assert hours.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    group = hours.group("IND")
    assert group.name == "index_futures"
    assert group.products == ("WIN", "IND")
    assert [regime.effective_to for regime in group.regimes] == [DAY("2026-11-02"), None]
    assert group.regimes[0].notes == "closing_call_end observed in the trades"


def test_times_follow_the_regime_of_the_session(tmp_path: Path) -> None:
    group = load_with(tmp_path, TRADING_HOURS).group("WIN")
    october, source = group.times(DAY("2026-10-14"))
    assert (october.expiring_contract_end, october.settlement_start) == (dt.time(17), dt.time(17))
    assert source == "Ofício Circular 005/2026-PRE"
    november, source = group.times(DAY("2026-11-03"))
    assert november.expiring_contract_end == dt.time(18)
    assert source == "Ofício Circular 055/2026-VNC"


def test_an_exception_keeps_the_times_it_does_not_change(tmp_path: Path) -> None:
    group = load_with(tmp_path, TRADING_HOURS).group("WIN")
    times, source = group.times(DAY("2027-02-10"))
    assert (times.pre_opening, times.continuous_start) == (dt.time(12, 55), dt.time(13))
    assert times.continuous_end == dt.time(18, 25)
    assert source == "Ofício Circular 057/2026-VNC"
    assert group.exceptions[DAY("2027-02-10")].notes == "Quarta-feira de Cinzas"


def test_unknown_product(tmp_path: Path) -> None:
    with pytest.raises(UnknownProductError, match="product 'WDO'"):
        load_with(tmp_path, TRADING_HOURS).group("WDO")


def test_a_session_before_every_regime(tmp_path: Path) -> None:
    group = load_with(tmp_path, TRADING_HOURS).group("WIN")
    with pytest.raises(ValueError, match="no trading hours for 2026-03-06"):
        group.times(DAY("2026-03-06"))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('closing_call_end: "18:30"\n        expiring_contract_end: "17:00"',
         'closing_call_end: "18:20"\n        expiring_contract_end: "17:00"',
         r"regimes\[0\]: Times must follow"),
        ('expiring_contract_end: "17:00"', 'expiring_contract_end: "18:26"',
         "expiring_contract_end must fall within continuous trading"),
        ('settlement_end: "17:15"', 'settlement_end: "16:00"',
         "settlement_start must come before settlement_end"),
        ('continuous_start: "13:00"', 'continuous_start: "18:30"',
         r"exceptions\[0\]: Times must follow"),
        ("session: 2027-02-10", "session: 2026-01-05", "2026-01-05 is outside every regime"),
        ("effective_from: 2026-11-03", "effective_from: 2026-11-04",
         "regime from 2026-11-04 does not start the day after"),
        ("effective_to: 2026-11-02", "effective_to: 2026-03-01",
         "does not start the day after the one ending 2026-03-01"),
        ('        pre_opening: "12:55"\n        continuous_start: "13:00"\n', "",
         "must change at least one time"),
        ("products: [WIN, IND]", "products: []", r"products must be a non-empty list"),
    ],
)  # fmt: skip
def test_format_errors(tmp_path: Path, old: str, new: str, message: str) -> None:
    assert old in TRADING_HOURS
    with pytest.raises(OverridesFormatError, match=message):
        load_with(tmp_path, TRADING_HOURS.replace(old, new))


def test_group_errors_name_the_file(tmp_path: Path) -> None:
    text = TRADING_HOURS + (
        "  - group: other\n    products: [IND]\n    regimes:\n"
        "      - effective_from: 2026-03-09\n        source: tests\n"
        '        pre_opening: "08:55"\n        continuous_start: "09:00"\n'
        '        continuous_end: "18:25"\n        closing_call_end: "18:30"\n'
        '        expiring_contract_end: "18:00"\n        settlement_start: "18:00"\n'
        '        settlement_end: "18:15"\n'
    )
    with pytest.raises(OverridesFormatError, match=r"trading_hours.yaml: Product\(s\) \['IND'\]"):
        load_with(tmp_path, text)


# --- Invariants of a group ---


def test_a_group_needs_products_and_regimes() -> None:
    with pytest.raises(ValueError, match="at least one product and one regime"):
        ProductGroup("g", ["WIN"], [])


def test_only_the_last_regime_is_open_ended() -> None:
    with pytest.raises(ValueError, match="only the last regime may be open-ended"):
        ProductGroup("g", ["WIN"], [regime("2026-03-09"), regime("2026-11-03")])


def test_a_regime_cannot_end_before_it_starts() -> None:
    with pytest.raises(ValueError, match="ends before it starts"):
        ProductGroup("g", ["WIN"], [regime("2026-03-09", "2026-03-01")])


def test_exceptions_are_inside_regimes_and_once_per_session() -> None:
    regimes = [regime("2026-03-09")]
    outside = SessionException(DAY("2026-01-05"), TIMES, "tests")
    with pytest.raises(ValueError, match="2026-01-05 is outside every regime"):
        ProductGroup("g", ["WIN"], regimes, [outside])
    inside = SessionException(DAY("2027-02-10"), TIMES, "tests")
    with pytest.raises(ValueError, match="two exceptions for 2027-02-10"):
        ProductGroup("g", ["WIN"], regimes, [inside, inside])
