# ibexQuant\src\ibexQuant\data\reference\security_master.py

"""
Security master: permanent identifiers across ticker changes (ADR 0012).

Responsibility
--------------
Cut ``bars_daily`` into spans — the sessions of one ``(ticker, life,
market_type)`` — and join them into securities with the rules of H2.4:
reviewed breaks, same ISIN, internal code to ISIN, adjacent renames confirmed
by CNPJ, and hand-made overrides. Write the master, the candidates and a
summary (H2.12), and answer ticker-to-security questions (H2.13).

Contract
--------
- A life is an ISIN, or the part of it from a reviewed break on (rule 0,
  amendment of 2026-12-02); the rules below treat each life as an ISIN, and
  links and candidates name lives.
- A security is a chain of lives in time; a link never merges two
  securities nor joins listings that overlapped (H2.5).
- Unconfirmed candidates stay unlinked (H2.7).
- The ``security_id`` is the life of the security's earliest span (H2.11):
  an ISIN, or ``<ISIN>@<YYYYMMDD>`` for a life started by a break. Identifier
  changes against the previous build are reported, with the sessions that
  moved between identifiers.

What does not belong here
-------------------------
- Exchange ratios, conversions and mergers between securities — H3.
- Serving bars — see ``ibexQuant.data.ingestion.b3.provider``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Self

import pandas as pd

from ibexQuant.data.ingestion.b3.bars_daily import CURATED_PARTS as BARS_PARTS
from ibexQuant.data.ingestion.b3.bars_daily import MANIFEST_FILE, PARTITION_FILE
from ibexQuant.data.ingestion.cvm import fca_files, read_fca_securities
from ibexQuant.data.ingestion.provider import DateLike
from ibexQuant.data.reference.errors import (
    SecurityMasterBuildError,
    SecurityMasterNotBuiltError,
    SecurityNotFoundError,
)
from ibexQuant.data.reference.overrides import IsinBreak, IsinPair, LinkOverrides, parse_life
from ibexQuant.data.store import DataStore
from ibexQuant.data.store.atomic import replace_atomically

CURATED_PARTS: Final[tuple[str, ...]] = ("b3",)
MASTER_FILE: Final[str] = "security_master.parquet"
CANDIDATES_FILE: Final[str] = "link_candidates.parquet"
SUMMARY_FILE: Final[str] = "security_master.json"
SUMMARY_SCHEMA_VERSION: Final[int] = 2
"""2: ``identifier_changes`` became an object and ``breaks`` was added (2026-12)."""

MAX_GAP_SESSIONS: Final[int] = 5
"""Sessions allowed between the end of a listing and the start of its successor."""

LINKABLE_TYPES: Final[frozenset[str]] = frozenset({"AC", "UN"})
"""ISIN type codes (characters 7-8) of shares and units. Fund quotas and BDRs keep
their ISIN when their ticker changes (rule 1), so for them rule 3 finds only
listings that happened to end and start in the same week."""

LIKELY_RATIO: Final[tuple[float, float]] = (0.8, 1.25)
"""Range of new first open / old last close that reads as a price continuing."""

COMMON_FACTORS: Final[tuple[float, ...]] = tuple(
    factor
    for base in (2.0, 3.0, 4.0, 5.0, 8.0, 10.0, 20.0, 25.0, 50.0, 100.0, 1000.0)
    for factor in (base, 1.0 / base)
)
"""Split and reverse-split factors that a price ratio is compared with."""

FACTOR_TOLERANCE: Final[float] = 0.05
"""Relative distance within which a ratio is read as one of :data:`COMMON_FACTORS`."""

ROUND_LOT: Final[int] = 10

MASTER_COLUMNS: Final[tuple[str, ...]] = (
    "security_id",
    "ticker",
    "isin",
    "life",
    "market_type",
    "first_session",
    "last_session",
    "sessions",
    "link_rule",
    "cnpj",
)

# Link rules recorded per span (H2.12).
FOUNDING: Final[str] = "founding"
SAME_ISIN: Final[str] = "same_isin"
INTERNAL_CODE: Final[str] = "internal_code"
CNPJ: Final[str] = "cnpj"
OVERRIDE: Final[str] = "override"

# Candidate statuses (H2.12).
LINKED_BY_CNPJ: Final[str] = "linked_by_cnpj"
LINKED_BY_OVERRIDE: Final[str] = "linked_by_override"
REJECTED: Final[str] = "rejected"
PENDING: Final[str] = "pending"
CONFLICT: Final[str] = "conflict"
SUPERSEDED: Final[str] = "superseded"
LIKELY: Final[str] = "likely"
STATUSES: Final[tuple[str, ...]] = (
    LINKED_BY_CNPJ,
    LINKED_BY_OVERRIDE,
    REJECTED,
    LIKELY,
    PENDING,
    CONFLICT,
    SUPERSEDED,
)


@dataclass(frozen=True, slots=True)
class MovedSessions:
    """Sessions that carried ``old_id`` in the previous build and ``new_id`` now."""

    old_id: str
    new_id: str
    first_session: str
    last_session: str
    sessions: int


@dataclass(frozen=True, slots=True)
class IdentifierChanges:
    """
    Changes against the previous build.

    Attributes
    ----------
    spans : int
        Spans present in both builds whose ``security_id`` differs.
    moved : list[MovedSessions]
        Sessions that moved between identifiers, by pair of identifiers.
    """

    spans: int
    moved: list[MovedSessions]


@dataclass(frozen=True, slots=True)
class BreakReport:
    """One applied break, with the sessions of its ISIN on each side."""

    isin: str
    start: str
    life: str
    note: str
    sessions_before: int
    sessions_after: int


@dataclass(frozen=True, slots=True)
class BuildSummary:
    """
    Outcome of one build, also written to ``security_master.json``.

    Attributes
    ----------
    spans, isins, securities : int
        Rows of the master, distinct ISINs, distinct securities.
    links : dict[str, int]
        Links between different ISINs, by rule.
    candidates : dict[str, int]
        Rule-3 candidates, by status.
    ambiguous_internal_codes : int
        Pre-1995 codes with more than one possible ISIN successor (not linked).
    ambiguous_issuers : list[str]
        Issuer codes that map to more than one CNPJ (not used).
    identifier_changes : IdentifierChanges
        Spans and sessions whose ``security_id`` differs from the previous build.
    breaks : list[BreakReport]
        The reviewed breaks applied (rule 0).
    overrides_on_broken_isins : list[str]
        ``links:`` and ``rejections:`` entries that name an ISIN with breaks,
        to be read again: a plain ISIN there names its first life.
    inputs : dict[str, str | None]
        SHA-256 of each input file, by name.
    built_at : str
        UTC build time, ISO format.
    """

    spans: int
    isins: int
    securities: int
    links: dict[str, int]
    candidates: dict[str, int]
    ambiguous_internal_codes: int
    ambiguous_issuers: list[str]
    identifier_changes: IdentifierChanges
    breaks: list[BreakReport]
    overrides_on_broken_isins: list[str]
    inputs: dict[str, str | None]
    built_at: str


def is_isin(code: str) -> bool:
    """
    Tell whether ``code`` is a well-formed ISIN with a valid check digit (ISO 6166).

    Pre-1995 exchange-internal codes (``ACESACON``) are not.
    """
    if len(code) != 12 or not code[:2].isalpha() or not code[2:11].isalnum():
        return False
    if not code[11].isdigit():
        return False
    digits = "".join(str(int(char, 36)) for char in code[:11].upper())
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 0:
            value = value * 2 - 9 if value * 2 > 9 else value * 2
        total += value
    return (10 - total % 10) % 10 == int(code[11])


def implied_factor(ratio: float) -> float | None:
    """
    Return the common split factor a price ratio is close to, if any.

    A rename that happened together with a split or reverse split shows a
    price jump of the split's size. The factor is a hint for review only: an
    unrelated listing can show a round ratio by chance (H2.7).

    Parameters
    ----------
    ratio : float
        New first open divided by old last close.

    Returns
    -------
    float or None
        The nearest of :data:`COMMON_FACTORS` within :data:`FACTOR_TOLERANCE`
        (relative), or ``None`` — also for a missing or non-positive ratio.
    """
    if not math.isfinite(ratio) or ratio <= 0:
        return None
    distance, factor = min((abs(math.log(ratio / factor)), factor) for factor in COMMON_FACTORS)
    return factor if distance <= math.log1p(FACTOR_TOLERANCE) else None


def build_security_master(store: DataStore, overrides: LinkOverrides) -> BuildSummary:
    """
    Build the master, the candidates and the summary from ``bars_daily``.

    Parameters
    ----------
    store : DataStore
        The data store, with ``bars_daily`` built (H1).
    overrides : LinkOverrides
        Hand-made decisions; ``LinkOverrides.none()`` to build without them.

    Returns
    -------
    BuildSummary
        Counts and inputs of the build.

    Raises
    ------
    SecurityMasterNotBuiltError
        If ``bars_daily`` has no partition.
    SecurityMasterBuildError
        If an override names an unknown ISIN or life, is not in time order,
        rejects a pair that is not a candidate, or breaks a chain; or if a
        break does not start on a session of its ISIN after at least one
        session without trades.
    """
    bars = _load_bars(store)
    sessions = pd.DatetimeIndex(sorted(bars["session_date"].unique()))
    breaks = _check_breaks(bars, sessions, overrides.breaks)
    bars["life"] = _lives(bars, overrides.breaks)
    spans = _spans(bars, sessions)
    nodes = _nodes(spans)

    fca_paths = fca_files(store)
    issuer_cnpj, ambiguous_issuers = _issuer_cnpj(read_fca_securities(fca_paths), spans)
    nodes["cnpj"] = nodes["isin"].map(lambda isin: issuer_cnpj.get(isin[2:6]))

    chain = _Chain(nodes)
    rejected = {(pair.from_isin, pair.to_isin) for pair in overrides.rejections}
    for pair in overrides.links:
        chain.link_override(pair)
    ambiguous_codes = _link_internal_codes(chain, nodes, spans)
    candidates = _candidates(nodes, sessions, bars)
    _check_rejections(overrides.rejections, candidates)
    candidates["status"] = _decide(chain, candidates, rejected, overrides.links)

    master = _master(spans, nodes, chain)
    changes = _identifier_changes(store, master, bars)
    _write(store, master, candidates)

    inputs: dict[str, str | None] = {
        "bars_daily/manifest.json": _sha256(store.curated(*BARS_PARTS, MANIFEST_FILE)),
        "ticker_links.yaml": overrides.sha256,
        **{f"cvm/fca/{path.name}": _sha256(path) for path in fca_paths},
    }
    summary = BuildSummary(
        spans=len(master),
        isins=int(master["isin"].nunique()),
        securities=int(master["security_id"].nunique()),
        links=chain.counts(),
        candidates={status: int((candidates["status"] == status).sum()) for status in STATUSES},
        ambiguous_internal_codes=ambiguous_codes,
        ambiguous_issuers=sorted(ambiguous_issuers),
        identifier_changes=changes,
        breaks=breaks,
        overrides_on_broken_isins=_on_broken_isins(overrides),
        inputs=inputs,
        built_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    )
    _write_summary(store, summary)
    return summary


def read_candidates(store: DataStore) -> pd.DataFrame:
    """
    Return ``link_candidates.parquet``.

    Raises
    ------
    SecurityMasterNotBuiltError
        If the master was never built.
    """
    path = store.curated(*CURATED_PARTS, CANDIDATES_FILE)
    if not path.is_file():
        raise SecurityMasterNotBuiltError(
            "No security master yet. Run `ibexquant data build security-master`."
        )
    return pd.read_parquet(path)


class SecurityMaster:
    """
    Read access to the built master (ADR 0012, H2.13).

    Parameters
    ----------
    table : pandas.DataFrame
        The master, with :data:`MASTER_COLUMNS`. A master written before rule 0
        has no ``life``; it is the ``isin`` there, as no ISIN was cut.

    Examples
    --------
    >>> master = SecurityMaster.load(DataStore.open())  # doctest: +SKIP
    >>> master.resolve("BHIA3", "2024-06-03")  # doctest: +SKIP
    'BRVVARACNOR1'
    """

    def __init__(self, table: pd.DataFrame) -> None:
        missing = sorted(set(MASTER_COLUMNS) - set(table.columns) - {"life"})
        if missing:
            raise ValueError(f"The master table lacks column(s) {missing}.")
        if "life" not in table.columns:
            table = table.assign(life=table["isin"])
        self._table: pd.DataFrame = table.reset_index(drop=True)
        self._starts: pd.DataFrame | None = None

    @classmethod
    def load(cls, store: DataStore) -> Self:
        """
        Load ``curated/b3/security_master.parquet``.

        Raises
        ------
        SecurityMasterNotBuiltError
            If the master was never built.
        """
        path = store.curated(*CURATED_PARTS, MASTER_FILE)
        if not path.is_file():
            raise SecurityMasterNotBuiltError(
                "No security master yet. Run `ibexquant data build security-master`."
            )
        return cls(pd.read_parquet(path))

    # --- Queries ---

    @property
    def table(self) -> pd.DataFrame:
        """The master, one row per span."""
        return self._table.copy()

    def resolve(self, ticker: str, as_of: DateLike) -> str:
        """
        Return the ``security_id`` of the span carrying ``ticker`` on ``as_of``.

        Raises
        ------
        SecurityNotFoundError
            If no span of ``ticker`` covers ``as_of``.
        ValueError
            If two securities carried ``ticker`` on ``as_of``.
        """
        day = pd.Timestamp(as_of).normalize()
        table = self._table
        rows = table[
            (table["ticker"] == ticker)
            & (table["first_session"] <= day)
            & (table["last_session"] >= day)
        ]
        found = rows["security_id"].unique()
        if len(found) == 0:
            raise SecurityNotFoundError(f"No listing of {ticker} on {day.date()}.")
        if len(found) > 1:
            raise ValueError(f"{ticker} carried {sorted(found)} on {day.date()}.")
        return str(found[0])

    def spans(self, security_id: str) -> pd.DataFrame:
        """
        Return the spans of ``security_id``, in time order.

        Raises
        ------
        SecurityNotFoundError
            If the identifier is unknown.
        """
        rows = self._table[self._table["security_id"] == security_id]
        if rows.empty:
            raise SecurityNotFoundError(f"Unknown security {security_id}.")
        return rows.sort_values(["first_session", "ticker"]).reset_index(drop=True)

    def lives(self, isins: pd.Series, sessions: pd.Series) -> pd.Series:
        """
        Return the life of each ISIN on each session (rule 0).

        An ISIN without breaks has one life, itself. With breaks, the life of a
        session is the latest life that started on or before it; a session
        before the ISIN's first trade belongs to its first life.

        Parameters
        ----------
        isins, sessions : pandas.Series
            Aligned: one ISIN and one session per element.

        Returns
        -------
        pandas.Series
            Life names, with the index of ``isins``; missing for an unknown ISIN.
        """
        return self._locate(isins, sessions)["life"]

    def security_ids(self, isins: pd.Series, sessions: pd.Series) -> pd.Series:
        """
        Return the ``security_id`` of each ISIN on each session.

        The identifier of the life in force (:meth:`lives`); without breaks it
        is the same for every session of an ISIN.

        Parameters
        ----------
        isins, sessions : pandas.Series
            Aligned: one ISIN and one session per element.

        Returns
        -------
        pandas.Series
            Identifiers, with the index of ``isins``; missing for an unknown ISIN.
        """
        return self._locate(isins, sessions)["security_id"]

    def ticker_at(self, security_id: str, as_of: DateLike) -> str:
        """
        Return the round-lot ticker of ``security_id`` on ``as_of``.

        When two tickers of the same ISIN overlap during a change, the one
        that started later is returned.

        Raises
        ------
        SecurityNotFoundError
            If the security had no round-lot listing on ``as_of``.
        """
        day = pd.Timestamp(as_of).normalize()
        rows = self.spans(security_id)
        rows = rows[
            (rows["market_type"] == ROUND_LOT)
            & (rows["first_session"] <= day)
            & (rows["last_session"] >= day)
        ]
        if rows.empty:
            raise SecurityNotFoundError(f"{security_id} had no round-lot listing on {day.date()}.")
        return str(rows.sort_values("first_session").iloc[-1]["ticker"])

    # --- Lives ---

    def _locate(self, isins: pd.Series, sessions: pd.Series) -> pd.DataFrame:
        starts = self._life_starts()
        isin = isins.astype(str).to_numpy()
        first = starts.drop_duplicates("isin").set_index("isin")
        located = first.reindex(isin)[["life", "security_id"]].reset_index(drop=True)
        broken = starts["isin"].duplicated(keep=False)
        several = pd.Series(isin).isin(set(starts.loc[broken, "isin"]))
        if several.any():
            query = pd.DataFrame(
                {
                    "isin": isin[several.to_numpy()],
                    "session": pd.to_datetime(sessions.to_numpy()[several.to_numpy()]).astype(
                        "datetime64[ns]"
                    ),
                    "order": several[several].index,
                }
            )
            dated = query[query["session"].notna()].sort_values("session")
            found = pd.merge_asof(
                dated,
                starts[broken].rename(columns={"first_session": "session"}),
                on="session",
                by="isin",
                direction="backward",
            ).dropna(subset=["life"])
            located.loc[found["order"], ["life", "security_id"]] = found[
                ["life", "security_id"]
            ].to_numpy()
        located.index = isins.index
        return located.astype("string")

    def _life_starts(self) -> pd.DataFrame:
        """First session of each life, with its identifier, in time order."""
        if self._starts is None:
            self._starts = (
                self._table.groupby(["isin", "life", "security_id"], observed=True)[
                    "first_session"
                ]
                .min()
                .reset_index()
                .astype({"isin": str, "life": str, "security_id": str})
                .astype({"first_session": "datetime64[ns]"})
                .sort_values(["first_session", "isin"], kind="stable")
                .reset_index(drop=True)
            )
        return self._starts


# --- Inputs ---


def _load_bars(store: DataStore) -> pd.DataFrame:
    folder = store.curated(*BARS_PARTS)
    paths = sorted(folder.glob(f"year=*/{PARTITION_FILE}")) if folder.is_dir() else []
    if not paths:
        raise SecurityMasterNotBuiltError(
            "No bars_daily partition. Run `ibexquant data ingest cotahist --all` first."
        )
    columns = ["session_date", "ticker", "isin", "market_type", "open", "close"]
    bars = pd.concat([pd.read_parquet(path, columns=columns) for path in paths])
    bars["ticker"] = bars["ticker"].astype(str)
    bars["isin"] = bars["isin"].astype(str)
    return bars.reset_index(drop=True)


# --- Breaks (rule 0) ---


def _check_breaks(
    bars: pd.DataFrame, sessions: pd.DatetimeIndex, breaks: Iterable[IsinBreak]
) -> list[BreakReport]:
    """Check each break against the sessions of its ISIN and describe it."""
    reports = []
    for entry in breaks:
        start = pd.Timestamp(entry.start)
        traded = pd.DatetimeIndex(bars.loc[bars["isin"] == entry.isin, "session_date"].unique())
        if start not in traded:
            raise SecurityMasterBuildError(
                f"Break {entry.life}: {entry.isin} did not trade on {entry.start}."
            )
        before = traded[traded < start]
        if before.empty:
            raise SecurityMasterBuildError(
                f"Break {entry.life}: {entry.isin} has no session before {entry.start}."
            )
        previous = pd.Timestamp(sessions[int(sessions.searchsorted(start)) - 1])
        if before[-1] == previous:
            raise SecurityMasterBuildError(
                f"Break {entry.life}: {entry.isin} traded on {previous.date()}, the session "
                "before; a break follows at least one session without trades."
            )
        reports.append(
            BreakReport(
                isin=entry.isin,
                start=entry.start.isoformat(),
                life=entry.life,
                note=entry.note,
                sessions_before=len(before),
                sessions_after=int((traded >= start).sum()),
            )
        )
    return reports


def _lives(bars: pd.DataFrame, breaks: Iterable[IsinBreak]) -> pd.Series:
    """The life of each bar: its ISIN, or the latest break of the ISIN it follows."""
    life = bars["isin"].copy()
    for entry in sorted(breaks, key=lambda item: item.start):
        after = (bars["isin"] == entry.isin) & (bars["session_date"] >= pd.Timestamp(entry.start))
        life[after] = entry.life
    return life


def _on_broken_isins(overrides: LinkOverrides) -> list[str]:
    broken = {entry.isin for entry in overrides.breaks}
    return [
        f"{section}: {pair.from_isin} -> {pair.to_isin}"
        for section, pairs in (("links", overrides.links), ("rejections", overrides.rejections))
        for pair in pairs
        if {parse_life(pair.from_isin)[0], parse_life(pair.to_isin)[0]} & broken
    ]


# --- Spans and nodes ---


def _spans(bars: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    spans = (
        bars.groupby(["ticker", "isin", "life", "market_type"], observed=True)["session_date"]
        .agg(first_session="min", last_session="max", sessions="count")
        .reset_index()
    )
    spans["first_pos"] = sessions.get_indexer(pd.DatetimeIndex(spans["first_session"]))
    spans["last_pos"] = sessions.get_indexer(pd.DatetimeIndex(spans["last_session"]))
    return spans


def _nodes(spans: pd.DataFrame) -> pd.DataFrame:
    """One row per life; timing from round-lot spans when there are any."""
    round_lot = spans[spans["market_type"] == ROUND_LOT]
    timed = pd.concat([round_lot, spans[~spans["life"].isin(round_lot["life"])]])
    first = timed.sort_values("first_pos").groupby("life").first()
    last = timed.sort_values("last_pos").groupby("life").last()
    nodes = pd.DataFrame(
        {
            "life": first.index,
            "isin": first["isin"].to_numpy(),
            "first_pos": first["first_pos"].to_numpy(),
            "last_pos": last.loc[first.index, "last_pos"].to_numpy(),
            "first_session": first["first_session"].to_numpy(),
            "last_session": last.loc[first.index, "last_session"].to_numpy(),
            "first_ticker": first["ticker"].to_numpy(),
            "last_ticker": last.loc[first.index, "ticker"].to_numpy(),
        }
    )
    nodes["is_isin"] = nodes["isin"].map(is_isin)
    nodes["kind"] = nodes["isin"].str[6:11].where(nodes["is_isin"])
    return nodes.set_index("life", drop=False)


def _issuer_cnpj(fca: pd.DataFrame, spans: pd.DataFrame) -> tuple[dict[str, str], set[str]]:
    """Map issuer codes to CNPJs through the tickers each FCA year names (H2.6)."""
    if fca.empty:
        return {}, set()
    round_lot = spans[spans["market_type"] == ROUND_LOT]
    joined = fca.astype({"ticker": str, "cnpj": str}).merge(round_lot, on="ticker")
    start = pd.to_datetime(joined["reference_year"].astype(str) + "-01-01")
    end = pd.to_datetime(joined["reference_year"].astype(str) + "-12-31")
    joined = joined[(joined["first_session"] <= end) & (joined["last_session"] >= start)]
    joined = joined[joined["isin"].map(is_isin).astype(bool)]
    if joined.empty:
        return {}, set()
    by_issuer = joined.assign(issuer=joined["isin"].str[2:6]).groupby("issuer")["cnpj"].unique()
    mapping = {
        str(issuer): str(cnpjs[0]) for issuer, cnpjs in by_issuer.items() if len(cnpjs) == 1
    }
    ambiguous = {str(issuer) for issuer, cnpjs in by_issuer.items() if len(cnpjs) > 1}
    return mapping, ambiguous


# --- Linking ---


class _Chain:
    """Predecessor / successor links between ISINs, enforcing H2.5."""

    def __init__(self, nodes: pd.DataFrame) -> None:
        self._first: dict[str, int] = {
            str(isin): int(pos) for isin, pos in nodes["first_pos"].items()
        }
        self._last: dict[str, int] = {
            str(isin): int(pos) for isin, pos in nodes["last_pos"].items()
        }
        self.successor: dict[str, str] = {}
        self.predecessor: dict[str, str] = {}
        self.rule: dict[str, str] = {}

    def can_link(self, old: str, new: str) -> bool:
        return old not in self.successor and new not in self.predecessor

    def link(self, old: str, new: str, rule: str) -> None:
        self.successor[old] = new
        self.predecessor[new] = old
        self.rule[new] = rule

    def link_override(self, pair: IsinPair) -> None:
        old, new = pair.from_isin, pair.to_isin
        for life in (old, new):
            if life not in self._first:
                raise SecurityMasterBuildError(
                    f"Override {old} -> {new}: unknown ISIN or life {life}."
                )
        if self._first[new] <= self._last[old]:
            raise SecurityMasterBuildError(
                f"Override {old} -> {new}: {new} traded before {old} ended; a security "
                "already trading is a conversion (H3), not a link."
            )
        if not self.can_link(old, new):
            raise SecurityMasterBuildError(
                f"Override {old} -> {new} gives a listing two successors or two "
                "predecessors; a security is a chain (H2.5)."
            )
        self.link(old, new, OVERRIDE)

    def counts(self) -> dict[str, int]:
        rules = list(self.rule.values())
        return {rule: rules.count(rule) for rule in (INTERNAL_CODE, CNPJ, OVERRIDE)}


def _link_internal_codes(chain: _Chain, nodes: pd.DataFrame, spans: pd.DataFrame) -> int:
    """Rule 2: a pre-1995 code continues as the only ISIN its ticker carries next."""
    round_lot = spans[spans["market_type"] == ROUND_LOT]
    pairs = round_lot.merge(round_lot, on="ticker", suffixes=("_old", "_new"))
    pairs = pairs[
        ~pairs["isin_old"].map(is_isin)
        & pairs["isin_new"].map(is_isin)
        & (pairs["first_pos_new"] > pairs["last_pos_old"])
    ]
    ambiguous = 0
    for old, group in pairs.groupby("life_old"):
        successors = group["life_new"].unique()
        if len(successors) != 1:
            ambiguous += 1
            continue
        new = str(successors[0])
        if chain.can_link(str(old), new):
            chain.link(str(old), new, INTERNAL_CODE)
    return ambiguous


def _candidates(
    nodes: pd.DataFrame, sessions: pd.DatetimeIndex, bars: pd.DataFrame
) -> pd.DataFrame:
    """Rule 3: one listing ends, another of the same kind starts within the gap."""
    flat = nodes.reset_index(drop=True)
    linkable = flat[flat["is_isin"] & flat["kind"].str[:2].isin(LINKABLE_TYPES)]
    pairs = linkable.merge(linkable, on="kind", suffixes=("_old", "_new"))
    gap = pairs["first_pos_new"] - pairs["last_pos_old"]
    # Two lives of one ISIN are cut by a reviewed break; they are never a candidate.
    different = pairs["isin_old"] != pairs["isin_new"]
    pairs = pairs[(gap >= 1) & (gap <= MAX_GAP_SESSIONS) & different].copy()
    pairs["gap_sessions"] = gap[pairs.index]

    round_lot = bars[bars["market_type"] == ROUND_LOT]
    last_close = round_lot.set_index(["life", "session_date"])["close"]
    first_open = round_lot.set_index(["life", "session_date"])["open"]
    last_close = last_close[~last_close.index.duplicated()]
    first_open = first_open[~first_open.index.duplicated()]
    old_keys = pd.MultiIndex.from_arrays([pairs["life_old"], pairs["last_session_old"]])
    new_keys = pd.MultiIndex.from_arrays([pairs["life_new"], pairs["first_session_new"]])
    old_close = last_close.reindex(old_keys).to_numpy()
    new_open = first_open.reindex(new_keys).to_numpy()

    candidates = pd.DataFrame(
        {
            "from_isin": pairs["life_old"].to_numpy(),
            "from_ticker": pairs["last_ticker_old"].to_numpy(),
            "from_last_session": pairs["last_session_old"].to_numpy(),
            "to_isin": pairs["life_new"].to_numpy(),
            "to_ticker": pairs["first_ticker_new"].to_numpy(),
            "to_first_session": pairs["first_session_new"].to_numpy(),
            "gap_sessions": pairs["gap_sessions"].to_numpy(dtype="int64"),
            "from_cnpj": pairs["cnpj_old"].to_numpy(),
            "to_cnpj": pairs["cnpj_new"].to_numpy(),
            "old_close": old_close,
            "new_open": new_open,
            "ratio": new_open / old_close,
        }
    )
    candidates["implied_factor"] = pd.Series(
        [implied_factor(float(ratio)) for ratio in candidates["ratio"]],
        index=candidates.index,
        dtype="float64",
    )
    return candidates.sort_values(["to_first_session", "from_isin", "to_isin"], ignore_index=True)


def _check_rejections(rejections: Iterable[IsinPair], candidates: pd.DataFrame) -> None:
    known = set(zip(candidates["from_isin"], candidates["to_isin"], strict=True))
    for pair in rejections:
        if (pair.from_isin, pair.to_isin) not in known:
            raise SecurityMasterBuildError(
                f"Rejection {pair.from_isin} -> {pair.to_isin} is not a candidate."
            )


def _decide(
    chain: _Chain,
    candidates: pd.DataFrame,
    rejected: set[tuple[str, str]],
    override_links: Iterable[IsinPair],
) -> list[str]:
    """
    Status of each candidate, linking the CNPJ-confirmed ones (rule 3).

    Confirmed pairs are taken closest first (smallest gap), so that a listing
    confirmed with two partners keeps the nearer one; two partners at the
    same distance are a conflict, and neither is linked.
    """
    overridden = {(pair.from_isin, pair.to_isin) for pair in override_links}
    pairs = _pairs(candidates)
    decided = [pair in overridden or pair in rejected for pair in pairs]
    confirmed = (
        candidates["from_cnpj"].notna()
        & (candidates["from_cnpj"] == candidates["to_cnpj"])
        & ~pd.Series(decided, index=candidates.index)
    )

    status: dict[int, str] = {}
    for _, level in candidates[confirmed].groupby("gap_sessions", sort=True):
        open_ = level[[chain.can_link(old, new) for old, new in _pairs(level)]]
        crowded = set(open_["from_isin"][open_["from_isin"].duplicated(keep=False)]) | set(
            open_["to_isin"][open_["to_isin"].duplicated(keep=False)]
        )
        for index, (old, new) in zip(level.index, _pairs(level), strict=True):
            if old in crowded or new in crowded:
                status[index] = CONFLICT
            elif chain.can_link(old, new):
                chain.link(old, new, CNPJ)
                status[index] = LINKED_BY_CNPJ

    result = []
    for index, (old, new) in zip(candidates.index, pairs, strict=True):
        if (old, new) in overridden:
            result.append(LINKED_BY_OVERRIDE)
        elif (old, new) in rejected:
            result.append(REJECTED)
        elif index in status:
            result.append(status[index])
        elif old in chain.successor or new in chain.predecessor:
            result.append(SUPERSEDED)
        else:
            result.append(PENDING)
    return _mark_likely(candidates, result)


def _mark_likely(candidates: pd.DataFrame, statuses: list[str]) -> list[str]:
    """
    Promote pending pairs that read as a rename to ``likely`` (still reviewed, H2.7).

    A pair is likely when, among the pending pairs, neither listing has
    another partner, and the price continues across the change.
    """
    pending = pd.Series(statuses, index=candidates.index) == PENDING
    olds = candidates.loc[pending, "from_isin"]
    news = candidates.loc[pending, "to_isin"]
    alone = ~candidates["from_isin"].isin(olds[olds.duplicated()]) & ~candidates["to_isin"].isin(
        news[news.duplicated()]
    )
    low, high = LIKELY_RATIO
    continuous = candidates["ratio"].between(low, high)
    likely = pending & alone & continuous
    return [LIKELY if flag else status for flag, status in zip(likely, statuses, strict=True)]


def _pairs(candidates: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(candidates["from_isin"], candidates["to_isin"], strict=True))


# --- Output ---


def _master(spans: pd.DataFrame, nodes: pd.DataFrame, chain: _Chain) -> pd.DataFrame:
    security: dict[str, str] = {}
    for life in nodes.sort_values("first_pos")["life"]:
        security[life] = security[chain.predecessor[life]] if life in chain.predecessor else life

    master = spans.sort_values(["first_pos", "ticker", "market_type"]).copy()
    master["security_id"] = master["life"].map(security)
    first_of_life = ~master.duplicated("life")
    node_rule = master["life"].map(lambda life: chain.rule.get(life, FOUNDING))
    master["link_rule"] = node_rule.where(first_of_life, SAME_ISIN)
    master["cnpj"] = master["life"].map(nodes["cnpj"]).astype("string")
    master["ticker"] = master["ticker"].astype("string")
    master["isin"] = master["isin"].astype("string")
    master["life"] = master["life"].astype("string")
    master["security_id"] = master["security_id"].astype("string")
    master["link_rule"] = master["link_rule"].astype("string")
    master["market_type"] = master["market_type"].astype("int16")
    master["sessions"] = master["sessions"].astype("int64")
    return master[list(MASTER_COLUMNS)].reset_index(drop=True)


def _identifier_changes(
    store: DataStore, master: pd.DataFrame, bars: pd.DataFrame
) -> IdentifierChanges:
    """Compare with the previous master by span, then by session where they differ."""
    path = store.curated(*CURATED_PARTS, MASTER_FILE)
    if not path.is_file():
        return IdentifierChanges(spans=0, moved=[])
    previous = pd.read_parquet(path)
    if "life" not in previous.columns:  # a master written before rule 0
        previous["life"] = previous["isin"]
    key = ["ticker", "isin", "market_type"]
    keep = [*key, "life", "first_session", "last_session", "security_id"]
    same_span = master[keep].merge(previous[keep], on=[*key, "life"], suffixes=("", "_before"))
    spans = int((same_span["security_id"] != same_span["security_id_before"]).sum())

    overlapping = master[keep].merge(previous[keep], on=key, suffixes=("", "_before"))
    overlapping = overlapping[
        (overlapping["security_id"] != overlapping["security_id_before"])
        & (overlapping["first_session"] <= overlapping["last_session_before"])
        & (overlapping["first_session_before"] <= overlapping["last_session"])
    ]
    if overlapping.empty:
        return IdentifierChanges(spans=spans, moved=[])
    rows = bars[["session_date", *key]].merge(overlapping, on=key)
    rows = rows[
        rows["session_date"].between(rows["first_session"], rows["last_session"])
        & rows["session_date"].between(rows["first_session_before"], rows["last_session_before"])
    ]
    grouped = rows.groupby(["security_id_before", "security_id"])["session_date"]
    moved = [
        MovedSessions(
            old_id=str(old),
            new_id=str(new),
            first_session=dates.min().date().isoformat(),
            last_session=dates.max().date().isoformat(),
            sessions=int(dates.nunique()),
        )
        for (old, new), dates in grouped
    ]
    return IdentifierChanges(spans=spans, moved=moved)


def _write(store: DataStore, master: pd.DataFrame, candidates: pd.DataFrame) -> None:
    folder = store.curated(*CURATED_PARTS)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in ((MASTER_FILE, master), (CANDIDATES_FILE, candidates)):
        replace_atomically(folder / name, _parquet_writer(frame))


def _parquet_writer(frame: pd.DataFrame) -> Callable[[Path], None]:
    def write(path: Path) -> None:
        frame.to_parquet(path, engine="pyarrow", compression="zstd", index=False)

    return write


def _write_summary(store: DataStore, summary: BuildSummary) -> None:
    document = {"schema_version": SUMMARY_SCHEMA_VERSION, **asdict(summary)}
    text = json.dumps(document, indent=2) + "\n"
    replace_atomically(
        store.curated(*CURATED_PARTS, SUMMARY_FILE),
        lambda temporary: temporary.write_text(text, encoding="utf-8"),
    )


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()
