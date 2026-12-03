# ibexQuant\tests\data\reference\test_futures.py

"""Specifications of B3 futures, contract codes and last trading days (ADR 0019, I1.14)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from support.calendars import CONTRACT_SPECS, write, write_references

from ibexQuant.data.calendars.holiday.calendar import HolidayCalendar, load_holiday_calendar
from ibexQuant.data.reference.futures import (
    ContractSpec,
    ExpiryRule,
    FuturesSpecs,
    ProductSpecs,
    contract_symbol,
    expiry_anchor,
    load_futures_specs,
    parse_contract_symbol,
)
from ibexQuant.data.reference.overrides import OverridesFormatError

DAY = pd.Timestamp
RULE = ExpiryRule.WEDNESDAY_NEAREST_15TH


def spec(
    start: str = "2026-01-01", months: tuple[int, ...] = (2, 4, 6, 8, 10, 12)
) -> ContractSpec:
    return ContractSpec(DAY(start), 0.2, 5.0, months, RULE, "tests")


def load_with(tmp_path: Path, text: str) -> FuturesSpecs:
    write(tmp_path, "futures/contract_specs.yaml", text)
    return load_futures_specs(tmp_path)


@pytest.fixture
def b3(tmp_path: Path) -> HolidayCalendar:
    return load_holiday_calendar(write_references(tmp_path / "overrides"), "b3")


# --- Contract codes ---


def test_contract_codes_round_trip() -> None:
    assert contract_symbol("WIN", 2026, 12) == "WINZ26"
    assert contract_symbol("WIN", 2027, 2) == "WING27"
    assert parse_contract_symbol("WINZ26") == ("WIN", 2026, 12)
    assert parse_contract_symbol("WI1V26") == ("WI1", 2026, 10)


@pytest.mark.parametrize("symbol", ["WINZ2026", "WIN26", "WI1V26Z26", "WINA26", "winz26"])
def test_not_a_contract_code(symbol: str) -> None:
    with pytest.raises(ValueError, match="is not a futures contract code"):
        parse_contract_symbol(symbol)


# --- Expiry ---


@pytest.mark.parametrize(
    ("year", "month", "expected"),
    [
        (2025, 2, "2025-02-12"),  # 15th on a Saturday
        (2026, 2, "2026-02-18"),  # 15th on a Sunday: the later Wednesday
        (2026, 6, "2026-06-17"),  # Monday
        (2026, 8, "2026-08-12"),  # Saturday
        (2026, 10, "2026-10-14"),  # Thursday
        (2026, 12, "2026-12-16"),  # Tuesday
        (2027, 9, "2027-09-15"),  # Wednesday
        (2027, 10, "2027-10-13"),  # Friday
    ],
)
def test_wednesday_nearest_the_15th(year: int, month: int, expected: str) -> None:
    assert expiry_anchor(year, month, RULE) == DAY(expected)


def test_last_trading_day_moves_to_the_next_session(b3: HolidayCalendar) -> None:
    win = ProductSpecs("WIN", "mini", "b3", [spec()])
    assert win.last_trading_date(2026, 10, b3) == DAY("2026-10-14")
    holiday = HolidayCalendar(
        "b3", "test", "tests", DAY("2026-01-01"), DAY("2026-12-31"),
        [*b3.holidays[:3], type(b3.holidays[0])(DAY("2026-10-14"), "closed", "tests")],
    )  # fmt: skip
    assert win.last_trading_date(2026, 10, holiday) == DAY("2026-10-15")


def test_last_trading_day_errors(b3: HolidayCalendar) -> None:
    win = ProductSpecs("WIN", "mini", "b3", [spec()])
    with pytest.raises(ValueError, match="11 is not a contract month of 'WIN'"):
        win.last_trading_date(2026, 11, b3)
    with pytest.raises(ValueError, match="uses calendar 'anbima'"):
        ProductSpecs("WIN", "mini", "anbima", [spec()]).last_trading_date(2026, 10, b3)


def test_spec_in_force() -> None:
    first, second = spec("2026-01-01"), spec("2026-07-01", (3, 6, 9, 12))
    win = ProductSpecs("WIN", "mini", "b3", [first, second])
    assert win.in_force(DAY("2026-06-30")) is first
    assert win.in_force(DAY("2026-07-01")) is second
    with pytest.raises(ValueError, match="no specification on 2025-12-31"):
        win.in_force(DAY("2025-12-31"))


# --- Invariants ---


@pytest.mark.parametrize(
    ("multiplier", "tick", "months", "message"),
    [
        (0.0, 5.0, (2,), "must be positive"),
        (0.2, -5.0, (2,), "must be positive"),
        (0.2, 5.0, (), "distinct months"),
        (0.2, 5.0, (2, 2), "distinct months"),
        (0.2, 5.0, (13,), "distinct months"),
    ],
)
def test_spec_invariants(
    multiplier: float, tick: float, months: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ContractSpec(DAY("2026-01-01"), multiplier, tick, months, RULE, "tests")


def test_specs_are_in_order_once() -> None:
    for specs in ([], [spec("2026-07-01"), spec("2026-01-01")], [spec(), spec()]):
        with pytest.raises(ValueError, match="order of effective_from, each once"):
            ProductSpecs("WIN", "mini", "b3", specs)


# --- Loading ---


def test_load(tmp_path: Path) -> None:
    specs = load_with(tmp_path, CONTRACT_SPECS)
    path = tmp_path / "futures" / "contract_specs.yaml"
    assert specs.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    win = specs.product("WIN")
    assert (win.name, win.calendar) == ("Futuro Mini de Ibovespa", "b3")
    assert win.specs == (
        ContractSpec(
            DAY("2026-01-01"), 0.2, 5.0, (2, 4, 6, 8, 10, 12), RULE,
            "B3, especificação do Futuro Mini de Ibovespa",
        ),
    )  # fmt: skip
    with pytest.raises(KeyError, match="No specification for product 'IND'"):
        specs.product("IND")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("[G, J, M, Q, V, Z]", "[G, J, A]", "must be month letters"),
        ("wednesday_nearest_15th", "third_friday", "expiry_rule must be one of"),
        ("multiplier: 0.20", "multiplier: true", "multiplier must be a number"),
        ("tick_size: 5", "tick_size: '5'", "tick_size must be a number"),
        ("multiplier: 0.20", "multiplier: -1", r"specs\[0\]: multiplier and tick_size"),
    ],
)
def test_format_errors(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(OverridesFormatError, match=message):
        load_with(tmp_path, CONTRACT_SPECS.replace(old, new))


def test_a_product_once(tmp_path: Path) -> None:
    text = CONTRACT_SPECS + CONTRACT_SPECS.split("products:\n", 1)[1]
    with pytest.raises(OverridesFormatError, match="product 'WIN' appears twice"):
        load_with(tmp_path, text)


def test_specs_out_of_order_name_the_product(tmp_path: Path) -> None:
    second = CONTRACT_SPECS.split("    specs:\n", 1)[1].replace("2026-01-01", "2025-01-01")
    with pytest.raises(OverridesFormatError, match=r"products\[0\]: Product 'WIN': specs"):
        load_with(tmp_path, CONTRACT_SPECS + second)
