# ibexQuant\src\ibexQuant\data\calendars\intraday\coverage.py

"""
Why known sessions have no trades file (ADR 0019, I1.12 and I1.18).

Data source and provenance
--------------------------
``intraday/coverage_gaps.yaml`` under the overrides root, kept by hand. Each entry names a
session, the feeds of B3's tick-by-tick files it lacks (``rv`` for equities, ``deriv`` for
derivatives), the reason and the record that explains it, usually an incident report.

.. code-block:: yaml

    version: 1
    gaps:
      - session: 2026-08-11
        feeds: [deriv]
        reason: Not collected; outside B3's 20-session window; unrecoverable.
        reference: ibexquant-research/operations/incidents/2026-11-25-pregoes-nao-coletados.md

Contract
--------
- Whether a session is covered is computed by the build, from the files it found; this
  file only gives the reason of the gaps already known. A gap missing from it shows in the
  reports without a reason.
- Each session appears once, in date order.

What does not belong here
-------------------------
- Deciding coverage — see the intraday build (ADR 0019, I1.16).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from ibexQuant.data.reference.documents import (
    check_keys,
    read_document,
    require_date,
    require_list,
    require_text,
)
from ibexQuant.data.reference.overrides import OverridesFormatError

COVERAGE_FILE: Final[Path] = Path("intraday", "coverage_gaps.yaml")
FEEDS: Final[frozenset[str]] = frozenset({"rv", "deriv"})

_TOP_KEYS: Final[frozenset[str]] = frozenset({"gaps"})
_ENTRY_KEYS: Final[frozenset[str]] = frozenset({"session", "feeds", "reason", "reference"})


@dataclass(frozen=True, slots=True)
class CoverageGap:
    """A session without the files of some feeds, and why."""

    session: pd.Timestamp
    feeds: frozenset[str]
    reason: str
    reference: str


class CoverageGaps:
    """
    The known gaps of the tick-by-tick files.

    Raises
    ------
    ValueError
        If a feed is unknown, or the sessions are out of order or repeated.
    """

    def __init__(self, gaps: Sequence[CoverageGap], sha256: str | None = None) -> None:
        sessions = pd.DatetimeIndex([gap.session for gap in gaps])
        if not sessions.is_monotonic_increasing or sessions.has_duplicates:
            raise ValueError("Gaps must be in date order, each session once.")
        for gap in gaps:
            unknown = sorted(gap.feeds - FEEDS)
            if not gap.feeds or unknown:
                raise ValueError(
                    f"Gap {gap.session.date()}: feeds must be among {sorted(FEEDS)}, "
                    f"got {sorted(gap.feeds)}."
                )
        self.gaps: tuple[CoverageGap, ...] = tuple(gaps)
        self.sha256: str | None = sha256
        self._by_session: dict[pd.Timestamp, CoverageGap] = {gap.session: gap for gap in gaps}

    def reason(self, session: pd.Timestamp, feed: str) -> str | None:
        """Return why ``feed`` has no file for ``session``, or ``None`` if not known."""
        gap = self._by_session.get(pd.Timestamp(session).normalize())
        return gap.reason if gap is not None and feed in gap.feeds else None


def load_coverage_gaps(root: Path) -> CoverageGaps:
    """
    Read ``intraday/coverage_gaps.yaml`` from the overrides root.

    Raises
    ------
    OverridesFormatError
        If the file is missing or breaks the schema or the contract above.
    """
    document = read_document(root / COVERAGE_FILE, required=_TOP_KEYS)
    where = str(document.path)
    gaps = []
    for index, value in enumerate(require_list(document.content["gaps"], f"{where}: gaps")):
        at = f"{where}: gaps[{index}]"
        entry = check_keys(value, _ENTRY_KEYS, frozenset(), at)
        feeds = require_list(entry["feeds"], f"{at}.feeds")
        gaps.append(
            CoverageGap(
                session=require_date(entry["session"], f"{at}.session"),
                feeds=frozenset(
                    require_text(feed, f"{at}.feeds[{position}]")
                    for position, feed in enumerate(feeds)
                ),
                reason=require_text(entry["reason"], f"{at}.reason"),
                reference=require_text(entry["reference"], f"{at}.reference"),
            )
        )
    try:
        return CoverageGaps(gaps, sha256=document.sha256)
    except ValueError as error:
        raise OverridesFormatError(f"{where}: {error}") from error
