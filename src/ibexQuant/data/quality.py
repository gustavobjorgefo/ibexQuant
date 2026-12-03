# ibexQuant\src\ibexQuant\data\quality.py

"""
Checks of data quality that read the whole base (ADR 0013, H3.12, amendment of 2026-12-02).

Responsibility
--------------
List the moves of the ledger kept raw (``unexplained_jump`` and ``conflict``
ex-sessions) with what a reviewer needs to decide them: the silence of the
ISIN before the move, whether it is a candidate for a break (ADR 0012, rule
0), whether the security was an index member around it, and whether it can
reach a study of those indices.

Contract
--------
- A move *reaches* a study of ``indices`` from ``start`` with ``warmup``
  sessions when its security is a member of one of the indices on a session
  on or after ``start`` within the ``warmup`` sessions that follow the move
  (the move's own session included): a feature computed on that session
  reads the move.
- Membership is :meth:`B3Dataset.members`, the mask the panels use.

What does not belong here
-------------------------
- Deciding a move: that is an override (``corporate_actions.yaml`` or
  ``ticker_links.yaml``), reviewed by a person.
- The list of moves accepted as a block: it is kept in the private
  configuration.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd

from ibexQuant.data.reference.corporate_actions import ExSessionStatus, read_ledger

if TYPE_CHECKING:
    from ibexQuant.data.dataset import B3Dataset
    from ibexQuant.data.ingestion.provider import DateLike

DEFAULT_INDICES: Final[tuple[str, ...]] = ("IBOV", "IBXX")
DEFAULT_START: Final[str] = "2018-01-01"
DEFAULT_WARMUP: Final[int] = 252
DORMANT_SESSIONS: Final[int] = 63
"""Sessions without trades before a move that make it a candidate for a break."""

KEPT_RAW: Final[tuple[str, ...]] = (ExSessionStatus.UNEXPLAINED_JUMP, ExSessionStatus.CONFLICT)

REVIEW_COLUMNS: Final[tuple[str, ...]] = (
    "security_id",
    "ticker",
    "isin",
    "session_date",
    "previous_session",
    "status",
    "gap_sessions",
    "break_candidate",
    "previous_close",
    "open",
    "open_ratio",
    "member_at_jump",
    "reaches_study",
    "first_reach",
)


def review_jumps(
    dataset: B3Dataset,
    indices: Sequence[str] = DEFAULT_INDICES,
    start: DateLike = DEFAULT_START,
    warmup: int = DEFAULT_WARMUP,
) -> pd.DataFrame:
    """
    List the moves kept raw in the ledger and whether they reach a study.

    Parameters
    ----------
    dataset : B3Dataset
        The base, with the ledger and the universe built.
    indices : sequence of str
        Index codes whose members a study uses.
    start : str or pandas.Timestamp
        First session of the study.
    warmup : int
        Sessions of history the study's features read before a decision.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`REVIEW_COLUMNS`, one row per ``unexplained_jump`` or
        ``conflict`` ex-session, sorted by session and ``security_id``:

        - ``gap_sessions``: sessions without trades of the ISIN before the move;
        - ``break_candidate``: at least :data:`DORMANT_SESSIONS` of them;
        - ``member_at_jump``: a member on the previous session or on the move's;
        - ``reaches_study`` and ``first_reach``: whether the move reaches the
          study, and the first member session that reads it.

    Raises
    ------
    ValueError
        If ``indices`` is empty or ``warmup`` is negative.
    """
    if not indices:
        raise ValueError("Give at least one index.")
    if warmup < 0:
        raise ValueError(f"warmup must not be negative, got {warmup}.")
    _, ex = read_ledger(dataset.store)
    jumps = ex[ex["status"].isin(KEPT_RAW)].reset_index(drop=True)
    sessions = dataset.calendar.sessions
    member = _membership(dataset, indices, sessions)
    return classify_jumps(jumps, sessions, member, pd.Timestamp(start), warmup)


def classify_jumps(
    jumps: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    member: pd.DataFrame,
    start: pd.Timestamp,
    warmup: int,
) -> pd.DataFrame:
    """
    Apply the rule of :func:`review_jumps` to tables already read.

    Parameters
    ----------
    jumps : pandas.DataFrame
        Ex-sessions of the ledger, with ``security_id``, ``session_date`` and
        ``previous_session``.
    sessions : pandas.DatetimeIndex
        Every session, sorted; the moves and their previous sessions are in it.
    member : pandas.DataFrame
        Boolean, indexed by ``sessions``, one column per ``security_id``.
    start : pandas.Timestamp
        First session of the study.
    warmup : int
        Sessions of history the study's features read.

    Returns
    -------
    pandas.DataFrame
        As :func:`review_jumps`.
    """
    position = sessions.get_indexer(pd.DatetimeIndex(jumps["session_date"]))
    previous = sessions.get_indexer(pd.DatetimeIndex(jumps["previous_session"]))
    gap = np.where(previous >= 0, position - previous - 1, np.nan)
    first_study = int(sessions.searchsorted(start))
    held = member.to_numpy()
    column = {security: index for index, security in enumerate(member.columns)}

    at_jump: list[bool] = []
    first_reach: list[pd.Timestamp | None] = []
    for security, here, before in zip(jumps["security_id"], position, previous, strict=True):
        if security not in column:
            at_jump.append(False)
            first_reach.append(None)
            continue
        held_by = held[:, column[security]]
        at_jump.append(bool(held_by[here] or (before >= 0 and held_by[before])))
        days = np.flatnonzero(held_by)
        later = days[days >= max(int(here), first_study)]
        reached = later.size > 0 and int(later[0]) <= here + warmup
        first_reach.append(sessions[int(later[0])] if reached else None)

    review = jumps.assign(
        gap_sessions=pd.array(gap, dtype="Int64"),
        break_candidate=gap >= DORMANT_SESSIONS,
        member_at_jump=at_jump,
        first_reach=pd.to_datetime(pd.Series(first_reach, dtype="object")).astype(
            "datetime64[ns]"
        ),
    )
    review["reaches_study"] = review["first_reach"].notna()
    review = review.reindex(columns=list(REVIEW_COLUMNS))
    return review.sort_values(["session_date", "security_id"], kind="stable").reset_index(
        drop=True
    )


# --- Internals ---


def _membership(
    dataset: B3Dataset, indices: Sequence[str], sessions: pd.DatetimeIndex
) -> pd.DataFrame:
    """Member of any of ``indices``, by session and ``security_id``."""
    masks = [dataset.members(index, sessions[0], sessions[-1]) for index in indices]
    columns = sorted(set().union(*(mask.columns for mask in masks)))
    union = pd.DataFrame(False, index=sessions, columns=columns)
    for mask in masks:
        union |= mask.reindex(index=sessions, columns=columns, fill_value=False).astype(bool)
    return union
