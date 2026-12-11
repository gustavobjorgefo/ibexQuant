# ibexQuant\tests\data\calendars\intraday\test_coverage.py

"""Reasons of the known gaps of the tick-by-tick files (ADR 0019, I1.12)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from support.calendars import COVERAGE_GAPS, write

from ibexQuant.data.calendars.intraday.coverage import (
    CoverageGap,
    CoverageGaps,
    load_coverage_gaps,
)
from ibexQuant.data.reference.overrides import OverridesFormatError

DAY = pd.Timestamp


def load_with(tmp_path: Path, text: str) -> CoverageGaps:
    write(tmp_path, "intraday/coverage_gaps.yaml", text)
    return load_coverage_gaps(tmp_path)


def test_load(tmp_path: Path) -> None:
    gaps = load_with(tmp_path, COVERAGE_GAPS)
    path = tmp_path / "intraday" / "coverage_gaps.yaml"
    assert gaps.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [gap.session for gap in gaps.gaps] == [DAY("2026-08-11"), DAY("2026-08-20")]
    assert gaps.gaps[0] == CoverageGap(
        DAY("2026-08-11"), frozenset({"deriv"}), "Not collected.", "incident 2026-11-25"
    )


def test_reason_by_feed(tmp_path: Path) -> None:
    gaps = load_with(tmp_path, COVERAGE_GAPS)
    assert gaps.reason(DAY("2026-08-11"), "deriv") == "Not collected."
    assert gaps.reason(DAY("2026-08-11 12:00"), "rv") is None
    assert gaps.reason(DAY("2026-08-20"), "rv") == "Not collected."
    assert gaps.reason(DAY("2026-08-12"), "deriv") is None


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("feeds: [deriv]", "feeds: [bmf]", r"feeds must be among \['deriv', 'rv'\]"),
        ("2026-08-20", "2026-08-10", "in date order"),
        ("2026-08-20", "2026-08-11", "each session once"),
        ("feeds: [deriv]", "feeds: []", r"gaps\[0\].feeds must be a non-empty list"),
    ],
)
def test_format_errors(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(OverridesFormatError, match=message):
        load_with(tmp_path, COVERAGE_GAPS.replace(old, new, 1))


def test_a_gap_needs_a_feed() -> None:
    with pytest.raises(ValueError, match="feeds must be among"):
        CoverageGaps([CoverageGap(DAY("2026-08-11"), frozenset(), "why", "where")])
