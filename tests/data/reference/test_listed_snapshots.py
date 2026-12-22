# ibexQuant\tests\data\reference\test_listed_snapshots.py

"""
Tests for the merge of the listed-company snapshots (ADR 0013, H3.8, 2026-12-22).

PETR3's skeleton (``support.ledger``): data-com 04-23 goes ex on 04-24, 04-25 on
04-26, 04-29 on 04-30, 04-30 on 05-02 and 05-02 on 05-03.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from support.ledger import DAY, PETR, VALE, history, ledger_store, write_json

from ibexQuant.data.reference.corporate_action_overrides import (
    ActionOverrides,
    load_action_overrides,
)
from ibexQuant.data.reference.corporate_action_sources import amounts_agree
from ibexQuant.data.reference.corporate_actions import (
    CHANGES_FILE,
    EVENTS_FILE,
    EX_SESSIONS_FILE,
    LedgerSummary,
    build_corporate_actions,
)
from ibexQuant.data.reference.listed_snapshots import CHANGE_COLUMNS
from ibexQuant.data.store import DataStore

FIRST, SECOND, THIRD = "2026-11-10", "2026-12-22", "2027-01-07"
ANCHOR = "22/04/2024"
"""Data-com of a dividend in every history: the answer covers all later dates."""

Row = dict[str, str]


@pytest.fixture
def store(tmp_path: Path) -> DataStore:
    """PETR3 and VALE3 without any corporate action source."""
    store = ledger_store(tmp_path)
    shutil.rmtree(store.raw("b3", "listed_companies"))
    shutil.rmtree(store.raw("b3", "earnings_credited"))
    return store


def cash(
    value: str,
    last_cum: str,
    approved: str = "01/04/2024",
    paid: str = "",
    label: str = "DIVIDENDO",
) -> Row:
    return {
        "isinCode": PETR,
        "label": label,
        "rate": value,
        "lastDatePrior": last_cum,
        "approvedOn": approved,
        "paymentDate": paid,
        "relatedTo": "",
    }


def stock(
    label: str, factor: str, last_cum: str, approved: str = "01/04/2024", target: str = PETR
) -> Row:
    return {
        "isinCode": PETR,
        "assetIssued": target,
        "label": label,
        "factor": factor,
        "lastDatePrior": last_cum,
        "approvedOn": approved,
    }


def past(value: str, last_cum: str, approved: str = "01/04/2024", label: str = "DIVIDENDO") -> Row:
    return history(value, last_cum) | {"dateApproval": approved, "corporateAction": label}


def collect(
    store: DataStore,
    snapshot: str,
    *,
    recent: list[Row] | None = None,
    stocks: list[Row] | None = None,
    past_cash: list[Row] | None = None,
    code: str = "PETR",
) -> None:
    folder = store.raw("b3", "listed_companies", snapshot)
    company: dict[str, Any] = {"cashDividends": recent, "stockDividends": stocks}
    write_json(folder / "supplement" / f"{code}.json", [company])
    if past_cash is not None:
        write_json(
            folder / "cash_dividends" / code / "page-001.json",
            {"page": {"totalPages": 1}, "results": past_cash},
        )


def build(store: DataStore, overrides: ActionOverrides | None = None) -> LedgerSummary:
    return build_corporate_actions(store, overrides or ActionOverrides.none())


def events(store: DataStore) -> pd.DataFrame:
    """The ledger's listed events, without the anchor."""
    table = pd.read_parquet(store.curated("b3", EVENTS_FILE))
    listed = table["source"] == "b3_listed"
    return table[listed & (table["last_cum_date"] != DAY("2024-04-22"))].reset_index(drop=True)


def applied(store: DataStore) -> list[list[object]]:
    """Data-com, type, amount and status of the listed events, by date."""
    table = events(store)
    amount = table["cash_amount"].fillna(table["share_ratio"])
    rows = table.assign(amount=amount, day=table["last_cum_date"].dt.strftime("%m-%d"))
    order = rows.sort_values(["day", "event_type", "amount"])
    return order[["day", "event_type", "amount", "status"]].values.tolist()


def changes(store: DataStore) -> pd.DataFrame:
    return pd.read_parquet(store.curated("b3", CHANGES_FILE))


def fates(store: DataStore) -> list[list[object]]:
    table = changes(store)
    columns = ["change", "outcome", "last_cum_date", "new_last_cum_date"]
    return [
        [None if pd.isna(value) else value for value in row]
        for row in table.sort_values(columns)[columns].itertuples(index=False)
    ]


def session_status(store: DataStore, day: str) -> str:
    ex = pd.read_parquet(store.curated("b3", EX_SESSIONS_FILE))
    row = ex[(ex["isin"] == PETR) & (ex["session_date"] == DAY(day))]
    return str(row["status"].iloc[0])


# --- Within one snapshot ---


def test_one_event_under_two_issuer_codes_counts_once(store: DataStore) -> None:
    split = stock("DESDOBRAMENTO", "100,00", "25/04/2024")
    dividend = cash("0,50", "23/04/2024")
    for code in ("AAAA", "PETR", "ZZZZ"):
        collect(store, FIRST, recent=[dividend], stocks=[split], code=code)
    summary = build(store)
    assert applied(store) == [
        ["04-23", "CASH_DIVIDEND", 0.5, "confirmed"],
        ["04-25", "SPLIT", 2.0, "confirmed"],
    ]
    # The code of the ISIN itself is the one kept.
    assert events(store)["origin"].tolist() == ["cash_recent:PETR", "stock:PETR"]
    assert summary.changes == {}
    assert list(changes(store).columns) == list(CHANGE_COLUMNS)


def test_identical_installments_of_one_answer_stay(store: DataStore) -> None:
    installment = cash("0,50", "23/04/2024")
    collect(store, FIRST, recent=[installment, installment], code="AAAA")
    collect(store, FIRST, recent=[installment], code="PETR")
    collect(store, SECOND, recent=[installment, installment])
    build(store)
    assert applied(store) == [["04-23", "CASH_DIVIDEND", 0.5, "confirmed"]] * 2
    assert changes(store).empty


# --- The newest version ---


def test_an_event_seen_in_two_snapshots_keeps_the_latest_value(store: DataStore) -> None:
    collect(store, FIRST, recent=[cash("0,50", "23/04/2024")])
    collect(store, SECOND, recent=[cash("0,55", "23/04/2024")])
    summary = build(store)
    assert applied(store) == [["04-23", "CASH_DIVIDEND", 0.55, "confirmed"]]
    assert summary.changes == {"changed": 1}
    row = changes(store).iloc[0]
    assert (row["table"], row["code"], row["isin"]) == ("cash_recent", "PETR", PETR)
    assert (row["old_snapshot"], row["new_snapshot"]) == (DAY(FIRST), DAY(SECOND))
    assert [json.loads(row[name])[0]["amount"] for name in ("old_content", "new_content")] == [
        0.5,
        0.55,
    ]
    assert json.loads(row["new_content"])[0]["subscription_price"] is None


def test_a_value_corrected_in_another_table_replaces_the_recent_one(store: DataStore) -> None:
    # A1: the dividend left the recent list, and the history has the new value, under
    # another code of the chain.
    collect(store, FIRST, recent=[cash("0,50", "23/04/2024")])
    collect(store, SECOND, past_cash=[past("0,55", "23/04/2024")])
    build(store)
    assert applied(store) == [["04-23", "CASH_DIVIDEND", 0.55, "confirmed"]]
    assert changes(store)["change"].tolist() == ["changed"]


def test_only_the_newest_snapshot_counts_and_its_tables_are_united(store: DataStore) -> None:
    collect(store, FIRST, recent=[cash("0,40", "23/04/2024"), cash("0,10", "23/04/2024")])
    collect(store, SECOND, recent=[cash("0,45", "23/04/2024")])
    collect(
        store,
        THIRD,
        recent=[cash("0,50", "23/04/2024")],
        past_cash=[past("0,50", "23/04/2024"), past("0,20", "23/04/2024")],
    )
    build(store)
    assert applied(store) == [
        ["04-23", "CASH_DIVIDEND", 0.2, "confirmed"],
        ["04-23", "CASH_DIVIDEND", 0.5, "confirmed"],
    ]
    # Only the two latest versions are compared.
    assert changes(store)["old_snapshot"].tolist() == [DAY(SECOND)]


def test_the_payment_date_survives_when_the_event_leaves_the_recent_list(
    store: DataStore,
) -> None:
    installments = [
        cash("0,50", "23/04/2024", paid="20/05/2024"),
        cash("0,50", "23/04/2024", paid="20/06/2024"),
        cash("0,30", "23/04/2024", paid="20/07/2024"),
    ]
    collect(store, FIRST, recent=installments)
    collect(
        store,
        SECOND,
        past_cash=[past(value, "23/04/2024") for value in ("0,50", "0,50", "0,31")],
    )
    build(store)
    paid = events(store).sort_values(["cash_amount", "payment_date"], na_position="first")
    assert paid["cash_amount"].tolist() == [0.31, 0.5, 0.5]
    assert pd.isna(paid["payment_date"].iloc[0])
    assert paid["payment_date"].tolist()[1:] == [DAY("2024-05-20"), DAY("2024-06-20")]


@pytest.mark.parametrize(
    ("before", "after", "reported"),
    [
        ({"paid": "20/05/2024"}, {"paid": "20/05/2024"}, False),
        ({"paid": "20/05/2024"}, {"paid": "27/05/2024"}, True),
        ({"paid": ""}, {"paid": "27/05/2024"}, False),  # only one version carries it
        ({"approved": "01/04/2024"}, {"approved": "02/04/2024"}, True),
        ({"approved": "31/12/9999"}, {"approved": "31/12/9999"}, False),
    ],
)
def test_changes_compare_the_fields_both_versions_carry(
    store: DataStore, before: dict[str, str], after: dict[str, str], reported: bool
) -> None:
    collect(store, FIRST, recent=[cash("0,50", "23/04/2024", **before)])
    collect(store, SECOND, recent=[cash("0,50", "23/04/2024", **after)])
    build(store)
    assert (len(changes(store)) == 1) is reported


# --- Missing groups ---


@pytest.mark.parametrize(
    "later",
    [
        [],  # an empty answer
        [cash("0,20", "25/04/2024", approved="24/04/2024")],  # the list no longer goes back
    ],
)
def test_an_event_outside_the_newer_answer_is_not_missing(
    store: DataStore, later: list[Row]
) -> None:
    collect(store, FIRST, recent=[cash("0,50", "23/04/2024")])
    collect(store, SECOND, recent=later)
    build(store)
    assert ["04-23", "CASH_DIVIDEND", 0.5, "confirmed"] in applied(store)
    assert changes(store).empty


def test_an_event_that_left_the_recent_list_for_the_history_is_not_missing(
    store: DataStore,
) -> None:
    collect(store, FIRST, recent=[cash("0,50", "23/04/2024")])
    collect(store, SECOND, recent=[cash("0,1", ANCHOR)], past_cash=[past("0,50", "23/04/2024")])
    build(store)
    assert applied(store) == [["04-23", "CASH_DIVIDEND", 0.5, "confirmed"]]
    assert changes(store).empty


def missing(store: DataStore, before: list[Row], after: list[Row]) -> None:
    """Two snapshots of the recent list, both covering every date."""
    collect(store, FIRST, recent=[cash("0,1", ANCHOR, approved=""), *before])
    collect(store, SECOND, recent=[cash("0,1", ANCHOR, approved=""), *after])
    build(store)


def test_row_1_without_a_substitute_the_event_stays_and_is_reported(store: DataStore) -> None:
    unrelated = cash("0,20", "25/04/2024", approved="24/04/2024")
    missing(store, [cash("0,50", "23/04/2024")], [unrelated])
    assert applied(store) == [
        ["04-23", "CASH_DIVIDEND", 0.5, "confirmed"],
        ["04-25", "CASH_DIVIDEND", 0.2, "confirmed"],
    ]
    assert fates(store) == [["missing", "kept", DAY("2024-04-23"), None]]
    assert changes(store)["new_content"].tolist() == [""]


def test_row_1_an_amount_of_another_kind_is_no_substitute(store: DataStore) -> None:
    # A ratio of 0.5 and R$0.50 are not the same amount.
    anchor = stock("DESDOBRAMENTO", "100,00", "19/04/2024", approved="")
    grouping = stock("GRUPAMENTO", "0,50", "25/04/2024", approved="02/04/2024")
    collect(store, FIRST, stocks=[anchor, grouping])
    collect(store, SECOND, stocks=[anchor], recent=[cash("0,50", "30/04/2024")])
    build(store)
    assert fates(store) == [["missing", "kept", DAY("2024-04-25"), None]]


def test_row_2_a_monthly_dividend_left_out_of_a_partial_answer_stays(store: DataStore) -> None:
    # Same amount and approval as the next month, but COTAHIST went ex on 04-24.
    missing(store, [cash("0,50", "23/04/2024")], [cash("0,50", "30/04/2024")])
    assert applied(store) == [
        ["04-23", "CASH_DIVIDEND", 0.5, "confirmed"],
        ["04-30", "CASH_DIVIDEND", 0.5, "confirmed"],
    ]
    assert fates(store) == [["missing", "kept", DAY("2024-04-23"), DAY("2024-04-30")]]


def test_row_3_an_event_with_a_new_date_moves(store: DataStore) -> None:
    # PETR3 traded 04-23 under the number of 04-22: no ex-session at the old date.
    collect(store, FIRST, recent=[cash("0,1", "19/04/2024", ""), cash("0,50", ANCHOR)])
    collect(store, SECOND, recent=[cash("0,1", "19/04/2024", ""), cash("0,50", "23/04/2024")])
    summary = build(store)
    table = pd.read_parquet(store.curated("b3", EVENTS_FILE))
    half = table[table["cash_amount"] == 0.5]
    assert half["last_cum_date"].tolist() == [DAY("2024-04-23")]
    assert fates(store) == [["moved", "dropped", DAY("2024-04-22"), DAY("2024-04-23")]]
    assert summary.changes == {"moved dropped": 1}


def test_row_3_a_future_event_moves_before_it_goes_ex(store: DataStore) -> None:
    missing(store, [cash("0,50", "10/02/2027")], [cash("0,50", "17/02/2027")])
    assert applied(store) == [["02-17", "CASH_DIVIDEND", 0.5, "confirmed"]]
    assert fates(store) == [["moved", "dropped", DAY("2027-02-10"), DAY("2027-02-17")]]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (cash("0,50", "10/02/2027", approved=""), cash("0,50", "17/02/2027", approved="")),
        (cash("0,50", "10/02/2027"), cash("0,60", "17/02/2027")),
        (cash("0,50", "10/02/2027"), cash("0,50", "17/02/2027", approved="02/04/2024")),
        (cash("0,50", "10/02/2027"), cash("0,50", "17/02/2027", label="JRS CAP PROPRIO")),
    ],
    ids=["no approval date", "other amount", "other approval date", "other type"],
)
def test_row_4_a_doubtful_new_date_leaves_the_old_event_in_review(
    store: DataStore, old: Row, new: Row
) -> None:
    missing(store, [old], [new])
    statuses = [(row[0], row[3]) for row in applied(store)]
    assert statuses == [("02-10", "review"), ("02-17", "confirmed")]
    assert fates(store) == [["missing", "review", DAY("2027-02-10"), DAY("2027-02-17")]]


def test_row_4_two_substitutes_leave_the_old_event_in_review(store: DataStore) -> None:
    missing(
        store,
        [cash("0,50", "10/02/2027")],
        [cash("0,50", "17/02/2027"), cash("0,50", "24/02/2027")],
    )
    assert [row[3] for row in applied(store)] == ["review", "confirmed", "confirmed"]
    assert fates(store) == [
        ["missing", "review", DAY("2027-02-10"), DAY("2027-02-17")],
        ["missing", "review", DAY("2027-02-10"), DAY("2027-02-24")],
    ]


def test_row_4_two_missing_events_cannot_move_to_one_date(store: DataStore) -> None:
    missing(
        store,
        [cash("0,50", "03/02/2027"), cash("0,50", "10/02/2027")],
        [cash("0,50", "17/02/2027")],
    )
    assert [row[3] for row in applied(store)] == ["review", "review", "confirmed"]


def test_row_4_the_same_date_under_another_type_is_not_applied_twice(store: DataStore) -> None:
    # The ex-session of 04-24 belongs to both, so it does not protect the old one.
    missing(
        store,
        [cash("0,50", "23/04/2024")],
        [cash("0,50", "23/04/2024", label="JRS CAP PROPRIO")],
    )
    assert applied(store) == [
        ["04-23", "CASH_DIVIDEND", 0.5, "review"],
        ["04-23", "INTEREST_ON_CAPITAL", 0.5, "confirmed"],
    ]
    assert session_status(store, "2024-04-24") == "explained"


def test_row_4_the_same_date_with_another_target_is_not_applied_twice(store: DataStore) -> None:
    anchor = stock("DESDOBRAMENTO", "100,00", "19/04/2024", approved="")
    wrong, right = "BRWRONACNOR1", VALE
    for snapshot, target in ((FIRST, wrong), (SECOND, right)):
        spin_off = stock("CIS RED CAP", "10,00", "25/04/2024", target=target)
        collect(store, snapshot, stocks=[anchor, spin_off])
    build(store)
    table = events(store)
    spin_offs = table[table["event_type"] == "SPIN_OFF"].set_index("target_isin")["status"]
    assert spin_offs.to_dict() == {wrong: "review", right: "confirmed"}
    assert changes(store).iloc[0]["new_target_isin"] == right


def test_row_4_an_event_omitted_beside_another_of_its_ex_session(store: DataStore) -> None:
    # Two payments went ex on 04-24. The one still listed explains the session, so the
    # session does not prove the omitted one.
    interest = cash("0,30", "23/04/2024", approved="02/04/2024", label="JRS CAP PROPRIO")
    dividend = cash("0,50", "23/04/2024")
    missing(store, [interest, dividend], [interest, cash("0,50", "30/04/2024")])
    assert applied(store) == [
        ["04-23", "CASH_DIVIDEND", 0.5, "review"],
        ["04-23", "INTEREST_ON_CAPITAL", 0.3, "confirmed"],
        ["04-30", "CASH_DIVIDEND", 0.5, "confirmed"],
    ]


def test_two_omitted_events_of_one_ex_session_do_not_accuse_each_other(store: DataStore) -> None:
    interest = cash("0,30", "23/04/2024", label="JRS CAP PROPRIO")
    dividend = cash("0,50", "23/04/2024")
    missing(store, [interest, dividend], [cash("0,50", "30/04/2024")])
    assert [row[3] for row in applied(store)] == ["confirmed"] * 3


def overrides(tmp_path: Path, body: str) -> ActionOverrides:
    root = tmp_path / "overrides"
    root.mkdir()
    (root / "corporate_actions.yaml").write_text("version: 1\n" + body, encoding="utf-8")
    return load_action_overrides(root)


@pytest.mark.parametrize(("amount", "status"), [("0.5", "confirmed"), ("0.9", "review")])
def test_another_source_protects_the_event_only_when_it_confirms_it(
    store: DataStore, tmp_path: Path, amount: str, status: str
) -> None:
    missing(store, [cash("0,50", "23/04/2024")], [cash("0,50", "30/04/2024")])
    body = (
        f"events:\n  - {{isin: {PETR}, last_cum_date: 2024-04-23, type: CASH_DIVIDEND, "
        f"cash_amount: {amount}, note: notice}}\n"
    )
    build(store, overrides(tmp_path, body))
    table = pd.read_parquet(store.curated("b3", EVENTS_FILE))
    old = table[(table["last_cum_date"] == DAY("2024-04-23"))]
    # The manual event outranks the listed one, which becomes its confirmation.
    if status == "confirmed":
        assert old[["source", "confirmed_by"]].values.tolist() == [["manual", "b3_listed"]]
    else:
        assert sorted(old[["source", "status"]].values.tolist()) == [
            ["b3_listed", "review"],
            ["manual", "confirmed"],
        ]


def test_an_event_in_review_explains_nothing_and_a_rejection_closes_it(
    store: DataStore, tmp_path: Path
) -> None:
    doubtful = cash("0,60", "17/02/2027")
    split = stock("DESDOBRAMENTO", "100,00", "25/04/2024")
    grouping = stock("GRUPAMENTO", "0,50", "25/04/2024")
    anchor = stock("DESDOBRAMENTO", "100,00", "19/04/2024", approved="")
    collect(store, FIRST, stocks=[anchor, split])
    collect(store, SECOND, stocks=[anchor, grouping], recent=[doubtful])
    build(store)
    # The replaced split and the grouping are not a conflict of opposite directions.
    assert session_status(store, "2024-04-26") == "explained"
    body = (
        f"rejections:\n  - {{isin: {PETR}, ex_date: 2024-04-26, type: SPLIT, "
        "source: b3_listed, note: replaced}\n"
    )
    build(store, overrides(tmp_path, body))
    statuses = dict(events(store)[["event_type", "status"]].values.tolist())
    assert statuses["SPLIT"] in ("rejected", "confirmed")
    table = events(store)
    replaced = table[(table["event_type"] == "SPLIT") & (table["ex_date"] == DAY("2024-04-26"))]
    assert replaced["status"].tolist() == ["rejected"]


@pytest.mark.parametrize(
    ("value", "reference", "cash_amounts", "expected"),
    [
        (0.5001, 0.5, True, True),
        (0.504, 0.5, True, False),
        (0.504, 0.5, False, True),
        (math.nan, math.nan, True, True),
        (math.nan, 1.0, True, False),
    ],
)
def test_amounts_agree_within_a_relative_tolerance(
    value: float, reference: float, cash_amounts: bool, expected: bool
) -> None:
    assert amounts_agree(value, reference, cash_amounts) is expected
