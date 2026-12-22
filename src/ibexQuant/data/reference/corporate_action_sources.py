# ibexQuant\src\ibexQuant\data\reference\corporate_action_sources.py

"""
Source events of the corporate actions ledger, in one shape.

Responsibility
--------------
Turn what each source says into rows of :data:`SOURCE_EVENT_COLUMNS`: an ISIN,
a data-com or a distribution number, an event type and its amounts (ADR 0013,
H3.4, H3.5 and H3.13).

Contract
--------
- Only events of round-lot shares and units (ISIN types ``AC``, ``UN``,
  ``CD``) are kept; funds, BDRs and receipts are outside the ledger.
- B3's cash history names an issuer code and a share class, not an ISIN. The
  class gives ISIN characters 7–11; the ISINs of ``bars_daily`` that start
  with ``BR``, the code and those characters point to securities; the ISIN of
  those securities in force on the data-com is the event's ISIN (H3.13);
  among several, the one that carries the row's issuer code. A row that still
  resolves to no ISIN or to several is returned apart, with the reason.
- B3's listed-company rows keep their snapshot, table, code and trading name,
  repeated events included.

What does not belong here
-------------------------
- Uniting the listed-company snapshots — see ``listed_snapshots``.
- Placing events on ex-sessions, merging sources, statuses — see the ledger.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from enum import StrEnum
from typing import Final

import numpy as np
import pandas as pd

from ibexQuant.data.ingestion.b3.listed_companies import ListedCompanies
from ibexQuant.data.reference.event_types import (
    CREDITED_LABELS,
    LISTED_CASH_LABELS,
    SUBSCRIPTION_LABELS,
    EventType,
    event_type,
    stock_event,
)
from ibexQuant.data.reference.ex_sessions import ROUND_LOT, SKELETON_TYPES
from ibexQuant.data.reference.security_master import COMMON_FACTORS

SOURCE_EVENT_COLUMNS: Final[tuple[str, ...]] = (
    "isin",
    "last_cum_date",
    "distribution_number",
    "event_type",
    "cash_amount",
    "share_ratio",
    "target_isin",
    "subscription_price",
    "value_fraction",
    "payment_date",
    "approved_on",
    "source",
    "origin",
    "label",
)
AMOUNT_COLUMNS: Final[tuple[str, ...]] = (
    "cash_amount",
    "share_ratio",
    "subscription_price",
    "value_fraction",
)
"""Numeric fields of an event: per-share cash, share ratio, subscription price, and the
fraction of the previous close a spin-off takes when its target has no price (H3.11)."""
UNRESOLVED_COLUMNS: Final[tuple[str, ...]] = ("source", "origin", "key", "last_cum_date", "reason")

CLASS_KINDS: Final[dict[str, str]] = {
    "ON": "ACNOR",
    "PN": "ACNPR",
    **{f"PN{letter}": f"ACNP{letter}" for letter in "ABCDEFGHV"},
    "UNT": "CDAM",
}
"""Share class of B3's cash history -> ISIN characters 7–11 (H3.13)."""

AMOUNT_DECIMALS: Final[int] = 8
CASH_TOLERANCE: Final[float] = 0.005
RATIO_TOLERANCE: Final[float] = 0.01
"""Relative tolerances for reading two amounts as one (H3.8)."""

STOCK: Final[str] = "stock"
CASH_RECENT: Final[str] = "cash_recent"
CASH_HISTORY: Final[str] = "cash_history"
SUBSCRIPTIONS: Final[str] = "subscriptions"
LISTED_ROW_COLUMNS: Final[tuple[str, ...]] = (
    *SOURCE_EVENT_COLUMNS,
    "snapshot",
    "part",
    "code",
    "answer",
)
"""A listed-company event and the answer it came from."""


class Source(StrEnum):
    """Ledger sources, by priority (H3.4)."""

    MANUAL = "manual"
    B3_LISTED = "b3_listed"
    CVM_FRE = "cvm_fre"
    B3_CREDITED = "b3_credited"
    INFERRED = "inferred"


SOURCE_PRIORITY: Final[dict[str, int]] = {source.value: rank for rank, source in enumerate(Source)}


def amounts_agree(value: float, reference: float, cash: bool) -> bool:
    """Whether two amounts are one, within the tolerance of cash or of share ratios (H3.8)."""
    if math.isnan(value) or math.isnan(reference):
        return math.isnan(value) and math.isnan(reference)
    tolerance = CASH_TOLERANCE if cash else RATIO_TOLERANCE
    return abs(value - reference) <= tolerance * max(abs(reference), 1e-12)


# --- ISIN in force on a date ---


class IsinLocator:
    """
    Find the ISIN a security traded under on a date (H3.13).

    Parameters
    ----------
    master : pandas.DataFrame
        The security master table (ADR 0012).
    """

    def __init__(self, master: pd.DataFrame) -> None:
        round_lot = master[master["market_type"] == ROUND_LOT]
        # One interval per life, not per ISIN: a reused ISIN (ADR 0012, rule 0) is
        # not in force between its lives, when its chain trades under another ISIN.
        lives = round_lot["life"] if "life" in round_lot else round_lot["isin"]
        intervals = (
            round_lot.assign(life=lives)
            .groupby(["security_id", "life"], observed=True)
            .agg(
                isin=("isin", "first"),
                first=("first_session", "min"),
                last=("last_session", "max"),
            )
            .reset_index()
            .sort_values(["security_id", "first"])
        )
        self._intervals: dict[str, pd.DataFrame] = {
            str(security): group.reset_index(drop=True)
            for security, group in intervals.groupby("security_id", sort=False)
        }
        # A reused ISIN (ADR 0012, rule 0) belongs to one security per life.
        self._by_isin: dict[str, set[str]] = {}
        for isin, security in zip(
            round_lot["isin"].astype(str), round_lot["security_id"].astype(str), strict=True
        ):
            self._by_isin.setdefault(isin, set()).add(security)
        self._isins: np.ndarray = np.array(sorted(self._by_isin))
        with_cnpj = round_lot[round_lot["cnpj"].fillna("").astype(str) != ""]
        self._by_cnpj: dict[str, set[str]] = {}
        for cnpj, isin in zip(
            with_cnpj["cnpj"].astype(str), with_cnpj["isin"].astype(str), strict=True
        ):
            self._by_cnpj.setdefault(cnpj, set()).add(isin)

    def securities_with_prefix(self, prefix: str) -> set[str]:
        """Return the securities of the ISINs that start with ``prefix``."""
        start = int(np.searchsorted(self._isins, prefix, side="left"))
        found: set[str] = set()
        for isin in self._isins[start:]:
            if not isin.startswith(prefix):
                break
            found |= self._by_isin[isin]
        return found

    def isins_of_cnpj(self, cnpj: str) -> set[str]:
        """Return the round-lot ISINs the security master ties to a CNPJ."""
        return set(self._by_cnpj.get(cnpj, set()))

    def isin_at(
        self, securities: Iterable[str], day: pd.Timestamp, code: str = ""
    ) -> tuple[str | None, str]:
        """
        Return the one ISIN of ``securities`` that traded on a span containing ``day``.

        Among several, the only one whose issuer code (characters 3 to 6) is ``code``.

        Returns
        -------
        tuple[str | None, str]
            The ISIN and an empty reason, or ``None`` and the reason.
        """
        found: set[str] = set()
        for security in securities:
            intervals = self._intervals[security]
            inside = intervals[(intervals["first"] <= day) & (intervals["last"] >= day)]
            found.update(inside["isin"])
        if len(found) > 1:
            found = {isin for isin in found if isin[2:6] == code} or found
        if len(found) == 1:
            return found.pop(), ""
        return None, "no ISIN traded on the date" if not found else "several ISINs"


# --- B3 listed companies ---


def listed_rows(
    listed: ListedCompanies, locator: IsinLocator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return the events of every listed-company answer and the rows not placed.

    Parameters
    ----------
    listed : ListedCompanies
        Output of :func:`~ibexQuant.data.ingestion.b3.listed_companies.read_listed_companies`.
    locator : IsinLocator
        Built on the security master.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Rows (:data:`LISTED_ROW_COLUMNS`), an event once per answer that
        lists it, and unresolved cash-history rows (:data:`UNRESOLVED_COLUMNS`)
        of the newest snapshot that lists them.
    """
    history_isins, unresolved = _class_isins(listed.cash_history, locator)
    parts = (
        (STOCK, _stock(listed.stock), listed.stock),
        (
            CASH_RECENT,
            _cash(listed.cash_recent, listed.cash_recent["isin"], CASH_RECENT),
            listed.cash_recent,
        ),
        (
            CASH_HISTORY,
            _cash(listed.cash_history, history_isins, CASH_HISTORY),
            listed.cash_history,
        ),
        (SUBSCRIPTIONS, _subscriptions(listed.subscriptions), listed.subscriptions),
    )
    frames = []
    for part, events, table in parts:
        origin = table.reindex(columns=["snapshot", "code", "answer"]).loc[events.index]
        origin["answer"] = origin["answer"].astype(object).fillna("").astype("str")
        frames.append(events.join(origin).assign(part=part))
    rows = pd.concat(frames, ignore_index=True)[list(LISTED_ROW_COLUMNS)]
    return _keep_skeleton_isins(rows), unresolved


def _stock(stock: pd.DataFrame) -> pd.DataFrame:
    kinds: list[str | None] = []
    ratios: list[float] = []
    targets: list[str] = []
    for isin, target, label, factor in zip(
        stock["isin"].astype(str),
        stock["target_isin"].astype(str),
        stock["label"].astype(str),
        stock["factor"].astype(float),
        strict=True,
    ):
        other = bool(target) and target != isin
        kind, ratio = stock_event(label, factor, other)
        kinds.append(None if kind is None else kind.value)
        ratios.append(ratio)
        targets.append(target if other else "")
    events = pd.DataFrame(
        {
            "isin": stock["isin"],
            "last_cum_date": stock["last_cum_date"],
            "event_type": kinds,
            "share_ratio": ratios,
            "target_isin": targets,
            "approved_on": stock["approved_on"],
            "origin": f"{STOCK}:" + stock["code"],
            "label": stock["label"],
        },
        index=stock.index,
    )
    return _frame(events[events["event_type"].notna()], Source.B3_LISTED)


def _cash(table: pd.DataFrame, isins: pd.Series, part: str) -> pd.DataFrame:
    if table.empty:
        return _frame([], Source.B3_LISTED)
    kinds = _types(table["label"], LISTED_CASH_LABELS, "listed cash")
    keep = isins.notna() & kinds.notna()
    events = pd.DataFrame(
        {
            "isin": isins[keep],
            "last_cum_date": table.loc[keep, "last_cum_date"],
            "event_type": kinds[keep],
            "cash_amount": table.loc[keep, "cash_amount"],
            "payment_date": table.loc[keep, "payment_date"] if "payment_date" in table else pd.NaT,
            "approved_on": table.loc[keep, "approved_on"],
            "origin": part + ":" + table.loc[keep, "code"],
            "label": table.loc[keep, "label"],
        }
    )
    return _frame(events, Source.B3_LISTED)


def _subscriptions(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return _frame([], Source.B3_LISTED)
    kinds = _types(table["label"], SUBSCRIPTION_LABELS, "subscription")
    events = pd.DataFrame(
        {
            "isin": table["isin"],
            "last_cum_date": table["last_cum_date"],
            "event_type": kinds,
            "share_ratio": table["percentage"] / 100.0,
            "target_isin": table["target_isin"],
            "subscription_price": table["price"],
            "approved_on": table["approved_on"],
            "origin": f"{SUBSCRIPTIONS}:" + table["code"],
            "label": table["label"],
        }
    )
    return _frame(events, Source.B3_LISTED)


def _class_isins(history: pd.DataFrame, locator: IsinLocator) -> tuple[pd.Series, pd.DataFrame]:
    key = ["code", "share_class", "last_cum_date"]
    found: list[tuple[str | None, str]] = []
    # One lookup per code, class and date: snapshots repeat almost every row.
    places = history[key].drop_duplicates()
    securities: dict[tuple[str, str], set[str]] = {}
    for code, share_class, day in places.itertuples(index=False):
        kind = CLASS_KINDS.get(str(share_class))
        if (code, share_class) not in securities:
            securities[code, share_class] = (
                locator.securities_with_prefix(f"BR{code}{kind}") if kind else set()
            )
        candidates = securities[code, share_class]
        found.append(
            locator.isin_at(candidates, day, str(code))
            if candidates
            else (None, f"no ISIN for class {share_class}")
        )
    places = places.assign(
        found_isin=pd.Series([isin for isin, _ in found], index=places.index, dtype=object),
        reason=pd.Series([reason for _, reason in found], index=places.index, dtype=object),
    )
    located = history[[*key, "snapshot"]].merge(places, on=key, how="left").set_axis(history.index)
    newest = located.groupby(key, dropna=False)["snapshot"].transform("max")
    # The same history under two trading names is one history (H3.10): one report per row.
    content = [name for name in history.columns if name != "answer"]
    copy = history.groupby([*content, "answer"], dropna=False).cumcount()
    repeated = history[content].assign(copy=copy).duplicated()
    lost = located[located["found_isin"].isna() & (located["snapshot"] == newest) & ~repeated]
    code = lost["code"].astype(str)
    unresolved = pd.DataFrame(
        {
            "source": Source.B3_LISTED.value,
            "origin": f"{CASH_HISTORY}:" + code,
            "key": code + " " + lost["share_class"].astype(str),
            "last_cum_date": lost["last_cum_date"],
            "reason": lost["reason"],
        },
        columns=list(UNRESOLVED_COLUMNS),
    )
    return located["found_isin"], unresolved.reset_index(drop=True)


# --- Earnings credited ---


def credited_events(credited: pd.DataFrame) -> pd.DataFrame:
    """
    Return the events of the *Earnings credited* files.

    They carry a distribution number instead of a data-com (H3.3).
    """
    if credited.empty:
        return _frame([], Source.B3_CREDITED)
    kinds = _types(credited["label"], CREDITED_LABELS, "credited")
    keep = kinds.notna()
    events = pd.DataFrame(
        {
            "isin": credited.loc[keep, "isin"],
            "distribution_number": credited.loc[keep, "distribution_number"],
            "event_type": kinds[keep],
            "cash_amount": credited.loc[keep, "value_brl"],
            "payment_date": credited.loc[keep, "credit_date"],
            "approved_on": credited.loc[keep, "approved_on"],
            "origin": credited.loc[keep, "source_file"],
            "label": credited.loc[keep, "label"],
        }
    )
    return _keep_skeleton_isins(_frame(events, Source.B3_CREDITED))


# --- CVM reference forms ---

FRE_KINDS: Final[dict[str, EventType]] = {
    "Desdobramento": EventType.SPLIT,
    "Grupamento": EventType.REVERSE_SPLIT,
    "Bonificação": EventType.STOCK_BONUS,
}
SNAP_TOLERANCE: Final[float] = 0.005
"""A share-count ratio this close to a round one is read as the round one (H3.14)."""


def snap_ratio(ratio: float) -> float:
    """
    Return ``ratio`` read as a common factor, or else a whole percentage, when within 0.5%.

    Share counts in the forms move with issues and cancellations, so a 10% bonus
    can read 1.0982 and a 10-for-1 split 9.97; the round value is the event's
    (H3.14). Common factors (2, 10, 1/10...) are tried first.
    """
    for candidate in (*COMMON_FACTORS, round(ratio * 100) / 100):
        if candidate and abs(ratio / candidate - 1) <= SNAP_TOLERANCE:
            return float(candidate)
    return ratio


def fre_events(fre: pd.DataFrame, locator: IsinLocator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return the FRE stock events, one per candidate ISIN, and the rows with no ISIN.

    Each event is listed for every round-lot ISIN of the company's CNPJ whose
    class matches (``ON`` -> ``ACNOR``, ``PNA`` -> ``ACNPA``, ``PN`` -> the
    preferred ISINs no class row of the event names); units (``CDAM``) follow
    when the common and preferred ratios agree. The approval date goes to
    ``approved_on``; the ledger places the event by ratio (H3.14).
    """
    rows: list[dict[str, object]] = []
    unresolved: list[dict[str, object]] = []
    for (cnpj, approved, kind), event in fre.groupby(["cnpj", "approved_on", "kind"], sort=False):
        isins = locator.isins_of_cnpj(str(cnpj))
        ratios = dict(
            zip(
                event["share_class"],
                (event["shares_after"] / event["shares_before"]).astype(float),
                strict=True,
            )
        )
        targets = _fre_targets(isins, ratios)
        origin = f"fre:{event['source_file'].iloc[-1]}:{event['company'].iloc[-1]}"
        if not targets:
            unresolved.append(
                {
                    "source": Source.CVM_FRE.value,
                    "origin": origin,
                    "key": str(cnpj),
                    "last_cum_date": approved,
                    "reason": "no ISIN for the CNPJ",
                }
            )
        for isin, ratio in targets:
            if math.isclose(ratio, 1.0, rel_tol=1e-9):
                continue
            rows.append(
                {
                    "isin": isin,
                    "event_type": FRE_KINDS[str(kind)].value,
                    "share_ratio": snap_ratio(ratio),
                    "approved_on": approved,
                    "origin": origin,
                    "label": kind,
                }
            )
    events = _keep_skeleton_isins(_frame(rows, Source.CVM_FRE))
    return events, pd.DataFrame(unresolved, columns=list(UNRESOLVED_COLUMNS))


def _fre_targets(isins: set[str], ratios: dict[str, float]) -> list[tuple[str, float]]:
    named = {f"ACNP{share_class[2]}" for share_class in ratios if len(share_class) == 3}
    targets = []
    for isin in sorted(isins):
        kind = isin[6:11]
        if kind == "ACNOR" and "ON" in ratios:
            targets.append((isin, ratios["ON"]))
        elif kind.startswith("ACNP") and f"PN{kind[4]}" in ratios:
            targets.append((isin, ratios[f"PN{kind[4]}"]))
        elif kind.startswith("ACNP") and kind not in named and "PN" in ratios:
            targets.append((isin, ratios["PN"]))
        elif (
            kind.startswith("CDAM")
            and "ON" in ratios
            and "PN" in ratios
            and math.isclose(ratios["ON"], ratios["PN"], rel_tol=SNAP_TOLERANCE)
        ):
            targets.append((isin, ratios["ON"]))
    return targets


# --- Helpers ---


def _types(labels: pd.Series, mapping: dict[str, EventType | None], name: str) -> pd.Series:
    def lookup(label: str) -> str | None:
        kind = event_type(label, mapping, name)
        return None if kind is None else kind.value

    return labels.map(lookup)


def _frame(data: pd.DataFrame | list[dict[str, object]], source: Source) -> pd.DataFrame:
    frame = pd.DataFrame(data).reindex(columns=list(SOURCE_EVENT_COLUMNS))
    frame["source"] = source.value
    return _typed(frame)


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    for column in ("last_cum_date", "payment_date", "approved_on"):
        frame[column] = pd.to_datetime(frame[column]).astype("datetime64[ns]")
    for column in AMOUNT_COLUMNS:
        frame[column] = frame[column].astype("float64")
    frame["distribution_number"] = frame["distribution_number"].astype("Int64")
    for column in ("isin", "event_type", "target_isin", "source", "origin", "label"):
        frame[column] = frame[column].astype(object).fillna("").astype("str")
    return frame


def _keep_skeleton_isins(events: pd.DataFrame) -> pd.DataFrame:
    keep = events["isin"].str[6:8].isin(SKELETON_TYPES)
    return events[keep].reset_index(drop=True)
