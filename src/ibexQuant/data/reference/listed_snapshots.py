# ibexQuant\src\ibexQuant\data\reference\listed_snapshots.py

"""
Merge of B3's listed-company snapshots into one list of events (ADR 0013, H3.8).

Responsibility
--------------
Count each event once when B3 answers it under two issuer codes, in two tables
or in several snapshots, keep its latest version, and decide what happens to
an event that a newer snapshot no longer lists.

Contract
--------
- A **group** is one ISIN, data-com, event type and target ISIN. The newest
  snapshot that lists a group gives all its rows; within a snapshot, answers
  that repeat each other are united by count, so installments stay.
- A payment date the newest rows lack comes from the newest older row with
  the same amount and approval date.
- A group is **missing** when a newer answer of the same table, code and
  trading name still covers its data-com and no answer of that snapshot lists
  it. Its fate depends on the ex-sessions, so :func:`settle_missing` runs
  after the ledger places the events.
- Every difference goes to the changes table (:data:`CHANGE_COLUMNS`).

What does not belong here
-------------------------
- Reading the JSON answers, giving the history its ISINs, placing events on
  ex-sessions, merging other sources.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

from ibexQuant.data.ingestion.b3.listed_companies import ListedCompanies
from ibexQuant.data.reference.corporate_action_sources import (
    AMOUNT_DECIMALS,
    CASH_HISTORY,
    CASH_RECENT,
    SOURCE_EVENT_COLUMNS,
    STOCK,
    SUBSCRIPTIONS,
    amounts_agree,
)
from ibexQuant.data.reference.event_types import CASH_TYPES
from ibexQuant.data.reference.ex_sessions import MatchOutcome

GROUP_KEY: Final[tuple[str, ...]] = ("isin", "last_cum_date", "event_type", "target_isin")
ANSWER_KEY: Final[tuple[str, ...]] = ("part", "code", "answer")
CHANGE_COLUMNS: Final[tuple[str, ...]] = (
    "table",
    "change",
    "outcome",
    "isin",
    "code",
    "event_type",
    "target_isin",
    "last_cum_date",
    "old_snapshot",
    "new_snapshot",
    "old_content",
    "new_content",
    "new_event_type",
    "new_target_isin",
    "new_last_cum_date",
)
_CONTENT: Final[tuple[str, ...]] = ("amount_key", "price_key", "label_key", "approval_key")


class Change:
    """Values of the changes table's ``change`` column (H3.9)."""

    CHANGED: Final[str] = "changed"
    MISSING: Final[str] = "missing"
    MOVED: Final[str] = "moved"


class Outcome:
    """Values of the changes table's ``outcome`` column (H3.9)."""

    NONE: Final[str] = ""
    KEPT: Final[str] = "kept"
    DROPPED: Final[str] = "dropped"
    REVIEW: Final[str] = "review"


@dataclass(frozen=True, slots=True)
class MissingGroup:
    """
    A group that a newer snapshot covers and no longer lists.

    Attributes
    ----------
    group : int
        The group, as in the ``group`` column of the merged events.
    old_snapshot, new_snapshot : pandas.Timestamp
        The last snapshot that lists it and the newest that should.
    substitutes : tuple[int, ...]
        Groups that may have replaced it (H3.8).
    """

    group: int
    old_snapshot: pd.Timestamp
    new_snapshot: pd.Timestamp
    substitutes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ListedMerge:
    """
    The merged snapshots.

    Attributes
    ----------
    events : pandas.DataFrame
        Source events with an extra ``group`` column, missing groups included.
    changed : pandas.DataFrame
        Rows of the changes table for groups whose content changed.
    missing : tuple[MissingGroup, ...]
        Groups waiting for :func:`settle_missing`.
    """

    events: pd.DataFrame
    changed: pd.DataFrame
    missing: tuple[MissingGroup, ...]


@dataclass(frozen=True, slots=True)
class Settlement:
    """
    What happens to the missing groups.

    Attributes
    ----------
    dropped, review : frozenset[int]
        Groups that moved to a new date, and groups that wait for a decision.
    changes : pandas.DataFrame
        Their rows of the changes table, one per substitute.
    """

    dropped: frozenset[int]
    review: frozenset[int]
    changes: pd.DataFrame


# --- Merging ---


def answer_coverage(listed: ListedCompanies) -> pd.DataFrame:
    """Return the oldest data-com of every non-empty answer, by snapshot."""
    parts = {
        STOCK: listed.stock,
        CASH_RECENT: listed.cash_recent,
        CASH_HISTORY: listed.cash_history,
        SUBSCRIPTIONS: listed.subscriptions,
    }
    columns = ["snapshot", *ANSWER_KEY, "last_cum_date"]
    rows = pd.concat(
        [
            table.assign(
                part=part,
                answer=table["answer"].astype(object).fillna("") if part == CASH_HISTORY else "",
            )[columns]
            for part, table in parts.items()
        ],
        ignore_index=True,
    )
    oldest = rows.dropna(subset=["last_cum_date"]).groupby(columns[:-1])["last_cum_date"].min()
    return oldest.rename("oldest").reset_index()


def merge_snapshots(rows: pd.DataFrame, coverage: pd.DataFrame) -> ListedMerge:
    """
    Merge the rows of every snapshot into one list of events.

    Parameters
    ----------
    rows : pandas.DataFrame
        Output of
        :func:`~ibexQuant.data.reference.corporate_action_sources.listed_rows`.
    coverage : pandas.DataFrame
        Output of :func:`answer_coverage`.

    Returns
    -------
    ListedMerge
    """
    if rows.empty:
        events = rows.reindex(columns=[*SOURCE_EVENT_COLUMNS, "group"])
        return ListedMerge(events, _change_frame([]), ())
    rows = rows.reset_index(drop=True)
    rows["group"] = rows.groupby(list(GROUP_KEY), dropna=False).ngroup()
    united = _unite_answers(rows)
    united["latest"] = united.groupby("group")["snapshot"].transform("max")
    current = _with_payment_dates(united)
    events = current[[*SOURCE_EVENT_COLUMNS, "group"]].reset_index(drop=True)
    return ListedMerge(events, _changed(united), _missing(rows, united, coverage))


def _unite_answers(rows: pd.DataFrame) -> pd.DataFrame:
    """Within each snapshot, keep each event as many times as the answer listing it most."""
    cash = _is_cash(rows)
    keyed = rows.assign(
        amount_key=_amounts(rows).round(AMOUNT_DECIMALS),
        price_key=rows["subscription_price"],
        # The recent list and the history name one payment differently: the amount decides.
        label_key=rows["label"].where(~cash, ""),
        approval_key=rows["approved_on"].where(~cash),
        history=rows["part"] == CASH_HISTORY,
    )
    keyed["foreign"] = ~keyed["history"] & (keyed["code"] != keyed["isin"].str[2:6])
    content = ["snapshot", "group", *_CONTENT]
    keyed["copy"] = keyed.groupby([*content, *ANSWER_KEY], dropna=False).cumcount()
    ranked = keyed.sort_values(["snapshot", "history", "foreign", "code", "answer"], kind="stable")
    return ranked.drop_duplicates([*content, "copy"]).reset_index(drop=True)


def _with_payment_dates(united: pd.DataFrame) -> pd.DataFrame:
    """Return the latest version of each group, with the payment dates older ones carried."""
    same = ["group", "amount_key", "approved_on"]
    copy = united.groupby(["snapshot", *same], dropna=False).cumcount()
    numbered = united.assign(copy=copy)
    dated = numbered[numbered["payment_date"].notna()]
    known = dated.sort_values("snapshot").drop_duplicates([*same, "copy"], keep="last")
    current = numbered[numbered["snapshot"] == numbered["latest"]]
    carried = current[[*same, "copy"]].merge(
        known[[*same, "copy", "payment_date"]], on=[*same, "copy"], how="left"
    )["payment_date"]
    return current.assign(
        payment_date=current["payment_date"].fillna(carried.set_axis(current.index))
    )


# --- Differences between snapshots ---


def _is_cash(rows: pd.DataFrame) -> pd.Series:
    return rows["event_type"].isin([kind.value for kind in CASH_TYPES])


def _amounts(rows: pd.DataFrame) -> pd.Series:
    return rows["cash_amount"].where(_is_cash(rows), rows["share_ratio"])


def _content(rows: pd.DataFrame) -> str:
    """Write the fields of a version that may change, one object per row."""

    def day(value: pd.Timestamp) -> str | None:
        return None if pd.isna(value) else value.date().isoformat()

    def number(value: float) -> float | None:
        return None if math.isnan(value) else value

    fields = zip(
        rows["label"].tolist(),
        _amounts(rows).astype(float).tolist(),
        rows["subscription_price"].astype(float).tolist(),
        rows["approved_on"].tolist(),
        rows["payment_date"].tolist(),
        strict=True,
    )
    return json.dumps(
        [
            {
                "label": label,
                "amount": number(amount),
                "subscription_price": number(price),
                "approved_on": day(approved),
                "payment_date": day(paid),
            }
            for label, amount, price, approved, paid in fields
        ],
        ensure_ascii=False,
    )


def _change_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(CHANGE_COLUMNS))
    for column in ("last_cum_date", "old_snapshot", "new_snapshot", "new_last_cum_date"):
        frame[column] = pd.to_datetime(frame[column]).astype("datetime64[ns]")
    for column in set(CHANGE_COLUMNS) - {
        "last_cum_date",
        "old_snapshot",
        "new_snapshot",
        "new_last_cum_date",
    }:
        frame[column] = frame[column].astype(object).fillna("").astype("str")
    return frame


def _change(
    old: pd.DataFrame, change: str, old_snapshot: pd.Timestamp, new_snapshot: pd.Timestamp
) -> dict[str, object]:
    first = old.iloc[0]
    part, code = str(first["origin"]).split(":", 1)
    return {
        "table": part,
        "change": change,
        "isin": first["isin"],
        "code": code,
        "event_type": first["event_type"],
        "target_isin": first["target_isin"],
        "last_cum_date": first["last_cum_date"],
        "old_snapshot": old_snapshot,
        "new_snapshot": new_snapshot,
        "old_content": _content(old),
    }


def _changed(united: pd.DataFrame) -> pd.DataFrame:
    """Compare the two latest versions of each group on the fields both carry."""
    older = united[united["snapshot"] < united["latest"]]
    if older.empty:
        return _change_frame([])
    previous = older.groupby("group")["snapshot"].max()
    pair = united[united["group"].isin(previous.index)].copy()
    pair["previous"] = pair["group"].map(previous)
    pair = pair[pair["snapshot"] >= pair["previous"]]

    amounts = pair["amount_key"].map("{:.8f}".format)
    prices = pair["price_key"].map("{:.8f}".format)
    approvals = pair["approved_on"].dt.strftime("%Y-%m-%d").fillna("")
    pair["body"] = amounts + "|" + prices + "|" + pair["label_key"] + "|" + approvals
    pair["paid"] = amounts + "|" + pair["payment_date"].dt.strftime("%Y-%m-%d").fillna("")
    versions = pair.sort_values(["body", "paid"]).groupby(["group", "snapshot"])
    signature = versions[["body", "paid"]].agg(";".join)
    # A version with a row without payment date does not carry the field.
    signature["paid"] = signature["paid"].where(
        versions["payment_date"].count() == versions.size()
    )
    signature = signature.sort_index()
    old = signature.groupby("group").first(skipna=False)
    new = signature.groupby("group").last(skipna=False)
    both_paid = old["paid"].notna() & new["paid"].notna()
    differs = (old["body"] != new["body"]) | (both_paid & (old["paid"] != new["paid"]))

    changes = []
    hit = pair[pair["group"].isin(differs.index[differs])]
    for _, rows in hit.groupby("group"):
        before = rows[rows["snapshot"] == rows["previous"]]
        after = rows[rows["snapshot"] == rows["latest"]]
        changes.append(
            _change(before, Change.CHANGED, before["snapshot"].iloc[0], after["snapshot"].iloc[0])
            | {"outcome": Outcome.NONE, "new_content": _content(after)}
        )
    return _change_frame(changes)


def _missing(
    rows: pd.DataFrame, united: pd.DataFrame, coverage: pd.DataFrame
) -> tuple[MissingGroup, ...]:
    """Find the groups a newer answer covers and does not list, with their substitutes."""
    latest = united.groupby("group")["snapshot"].max()
    stale = latest[latest < coverage["snapshot"].max()]
    if stale.empty:
        return ()
    last = rows[rows["group"].isin(stale.index)]
    last = last[last["snapshot"] == last["group"].map(stale)]
    listing = last[["group", "snapshot", "last_cum_date", *ANSWER_KEY]].drop_duplicates()
    newer = listing.merge(coverage, on=list(ANSWER_KEY), suffixes=("", "_new"))
    newer = newer[
        (newer["snapshot_new"] > newer["snapshot"]) & (newer["oldest"] <= newer["last_cum_date"])
    ]
    found = []
    newest = newer.groupby("group")["snapshot_new"].max()
    for group, new_snapshot in zip(newest.index.tolist(), newest.tolist(), strict=True):
        old_snapshot = stale[group]
        old = united[(united["group"] == group) & (united["snapshot"] == old_snapshot)]
        same_isin = united[united["isin"] == old["isin"].iloc[0]]
        before = set(same_isin.loc[same_isin["snapshot"] == old_snapshot, "group"])
        listed = same_isin[same_isin["snapshot"] == new_snapshot]
        substitutes = tuple(
            candidate
            for candidate in listed["group"].drop_duplicates().sort_values().tolist()
            if candidate not in before and _may_replace(old, listed[listed["group"] == candidate])
        )
        found.append(MissingGroup(group, old_snapshot, new_snapshot, substitutes))
    return tuple(found)


def _may_replace(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    """Same data-com under another type or target, or same approval or amounts on another."""
    if old["last_cum_date"].iloc[0] == new["last_cum_date"].iloc[0]:
        return True
    approvals = set(old["approved_on"].dropna()) & set(new["approved_on"].dropna())
    return bool(approvals) or _same_amounts(old, new)


def _same_amounts(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    cash = bool(_is_cash(old).iloc[0])
    if cash != bool(_is_cash(new).iloc[0]) or len(old) != len(new):
        return False
    pairs = zip(np.sort(_amounts(old)), np.sort(_amounts(new)), strict=True)
    return all(amounts_agree(float(a), float(b), cash) for a, b in pairs)


# --- Missing groups ---


def settle_missing(
    missing: tuple[MissingGroup, ...], placed: pd.DataFrame, rejected: pd.Series
) -> Settlement:
    """
    Decide each missing group by its substitutes and its ex-session (H3.8).

    Parameters
    ----------
    missing : tuple[MissingGroup, ...]
        :attr:`ListedMerge.missing`.
    placed : pandas.DataFrame
        The events of every source, placed on the skeleton, with the
        ``group`` column of the listed ones.
    rejected : pandas.Series
        Mask of the events an override rejects; they explain nothing.

    Returns
    -------
    Settlement
    """
    gone = {entry.group for entry in missing}
    claims = Counter(group for entry in missing for group in entry.substitutes)
    # A missing event does not explain a session against another missing event.
    explaining = placed[~rejected & ~placed["group"].isin(gone)]
    dropped: set[int] = set()
    review: set[int] = set()
    changes: list[dict[str, object]] = []
    for entry in missing:
        old = placed[placed["group"] == entry.group]
        versions = [placed[placed["group"] == group] for group in entry.substitutes]
        change, outcome = Change.MISSING, Outcome.REVIEW
        apart = _has_session_apart(old, versions)
        if not versions or (apart and not _is_explained(old, explaining)):
            outcome = Outcome.KEPT
        elif (
            not apart
            and len(versions) == 1
            and claims[entry.substitutes[0]] == 1
            and _is_same_event(old, versions[0])
        ):
            change, outcome = Change.MOVED, Outcome.DROPPED
            dropped.add(entry.group)
        else:
            review.add(entry.group)
        base = _change(old, change, entry.old_snapshot, entry.new_snapshot) | {"outcome": outcome}
        changes.extend(base | _substitute(version) for version in versions)
        if not versions:
            changes.append(base)
    return Settlement(frozenset(dropped), frozenset(review), _change_frame(changes))


def _substitute(version: pd.DataFrame) -> dict[str, object]:
    first = version.iloc[0]
    return {
        "new_content": _content(version),
        "new_event_type": first["event_type"],
        "new_target_isin": first["target_isin"],
        "new_last_cum_date": first["last_cum_date"],
    }


def _has_session_apart(old: pd.DataFrame, versions: list[pd.DataFrame]) -> bool:
    """Whether the old event goes ex on a session that no substitute goes ex on."""
    first = old.iloc[0]
    return bool(
        first["placement"] == MatchOutcome.MATCHED.value
        and all(version["ex_session"].iloc[0] != first["ex_session"] for version in versions)
    )


def _is_explained(old: pd.DataFrame, explaining: pd.DataFrame) -> bool:
    """Whether another event accounts for the ex-session of the old one."""
    first = old.iloc[0]
    others = explaining[
        (explaining["isin"] == first["isin"]) & (explaining["ex_session"] == first["ex_session"])
    ]
    cash = bool(_is_cash(old).iloc[0])
    # Another source that reports the same event confirms it.
    return any(
        kind != first["event_type"]
        or not any(amounts_agree(float(amount), float(own), cash) for own in _amounts(old))
        for kind, amount in zip(others["event_type"], _amounts(others), strict=True)
    )


def _is_same_event(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    """Whether only the data-com changed: the one difference ``moved`` accepts."""
    before, after = old.iloc[0], new.iloc[0]
    approvals = sorted(old["approved_on"].dropna())
    return bool(
        before["last_cum_date"] != after["last_cum_date"]
        and before["event_type"] == after["event_type"]
        and before["target_isin"] == after["target_isin"]
        and len(approvals) == len(old)
        and approvals == sorted(new["approved_on"].dropna())
        and _same_amounts(old, new)
    )
