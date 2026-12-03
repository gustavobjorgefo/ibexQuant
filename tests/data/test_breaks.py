# ibexQuant\tests\data\test_breaks.py

"""
End-to-end test of a reviewed break (ADR 0012, rule 0; amendments of 2026-12-02).

The ELPL4 case in ten sessions: a PN trades three sessions at 0.10, stays silent four,
and comes back on the same ISIN at 30.0 under a new distribution number. Without the
break the ledger sees a ×300 jump inside one security; with it the new life is a new
security, the old one ends, and nothing reads one life as the other.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from support.cotahist import detail, lines_for, write_zip
from support.reference import isin

from ibexQuant.data.adjustment import build_adjustment_factors
from ibexQuant.data.ingestion.b3 import B3Provider, build_bars_daily
from ibexQuant.data.reference import (
    LinkOverrides,
    SecurityMaster,
    build_security_master,
    load_link_overrides,
)
from ibexQuant.data.reference.corporate_action_overrides import ActionOverrides
from ibexQuant.data.reference.corporate_actions import build_corporate_actions, read_ledger
from ibexQuant.data.store import DataStore
from ibexQuant.data.universe.exits import last_sessions
from ibexQuant.data.universe.liquidity import read_traded_values

DAYS = (
    "20240102", "20240103", "20240104", "20240105", "20240108",
    "20240109", "20240110", "20240111", "20240112", "20240115",
)  # fmt: skip
OLD_PN, PNB = isin("ELPL", "ACNPR"), isin("ELPL", "ACNPB")
NEW_LIFE = f"{OLD_PN}@20240111"
START, END = "2024-01-02", "2024-01-15"


def build(tmp_path: Path, *, broken: bool) -> DataStore:
    store = DataStore.initialize(tmp_path / "ibex-data")
    pn = [*DAYS[:3], *DAYS[7:]]
    details = [
        *[
            detail(session=d, ticker="ELPL4", isin=OLD_PN, open_=0.1, close=0.1, distribution=100)
            for d in pn[:3]
        ],
        *[
            detail(
                session=d, ticker="ELPL4", isin=OLD_PN, open_=30.0, close=30.0, distribution=300
            )
            for d in pn[3:]
        ],
        *[detail(session=d, ticker="ELPL6", isin=PNB, close=30.0) for d in DAYS[:7]],
    ]
    write_zip(store.raw("b3", "cotahist"), 2024, lines_for(2024, details))
    build_bars_daily(store)
    if broken:
        folder = tmp_path / "overrides"
        folder.mkdir()
        (folder / "ticker_links.yaml").write_text(
            f"version: 1\nbreaks:\n  - {{isin: {OLD_PN}, start: 2024-01-11, note: reused}}\n",
            encoding="utf-8",
        )
        build_security_master(store, load_link_overrides(folder))
    else:
        build_security_master(store, LinkOverrides.none())
    build_corporate_actions(store, ActionOverrides.none())
    build_adjustment_factors(store)
    return store


def test_without_the_break_the_reuse_is_a_jump_inside_one_security(tmp_path: Path) -> None:
    store = build(tmp_path, broken=False)
    _, ex = read_ledger(store)
    row = ex[(ex["isin"] == OLD_PN) & (ex["session_date"] == pd.Timestamp("2024-01-11"))]
    assert row[["security_id", "status"]].values.tolist() == [[OLD_PN, "unexplained_jump"]]


def test_with_the_break_the_new_life_has_no_ex_session(tmp_path: Path) -> None:
    store = build(tmp_path, broken=True)
    _, ex = read_ledger(store)
    assert ex[ex["isin"] == OLD_PN].empty


def test_each_life_is_its_own_security_and_the_old_one_ends(tmp_path: Path) -> None:
    store = build(tmp_path, broken=True)
    last = last_sessions(SecurityMaster.load(store))
    assert last[OLD_PN] == pd.Timestamp("2024-01-04")
    assert last[NEW_LIFE] == pd.Timestamp("2024-01-15")


@pytest.mark.parametrize("adjusted", [False, True])
def test_the_provider_serves_each_life_alone(tmp_path: Path, adjusted: bool) -> None:
    store = build(tmp_path, broken=True)
    provider = B3Provider(store)
    new = provider.get_security_bars(NEW_LIFE, START, END, adjusted=adjusted)
    old = provider.get_security_bars(OLD_PN, START, END, adjusted=adjusted)
    assert new.index.get_level_values("timestamp").min() == pd.Timestamp("2024-01-11")
    assert new["close"].tolist() == [30.0, 30.0, 30.0]
    assert old["close"].tolist() == [0.1, 0.1, 0.1]
    current = provider.get_bars("ELPL4", "2024-01-11", END, adjusted=adjusted)
    assert len(current) == 3


def test_traded_values_follow_the_life(tmp_path: Path) -> None:
    store = build(tmp_path, broken=True)
    traded = read_traded_values(store, SecurityMaster.load(store))
    by_security = traded.table.groupby("security_id")["session_date"].agg(["min", "max", "count"])
    assert by_security.loc[OLD_PN].tolist() == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-04"),
        3,
    ]
    assert by_security.loc[NEW_LIFE, "count"] == 3
