# ibexQuant\tests\data\reference\test_documents.py

"""Shared checks of the YAML reference documents (ADR 0019, I1.13)."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import pandas as pd
import pytest
from support.calendars import write

from ibexQuant.data.reference.documents import (
    check_keys,
    read_document,
    require_clock,
    require_date,
    require_list,
    require_text,
)
from ibexQuant.data.reference.overrides import OverridesFormatError

KEYS = frozenset({"items"})


def test_read_a_document(tmp_path: Path) -> None:
    path = write(tmp_path, "doc.yaml", "version: 1\nitems: [a]\nnote: kept\n")
    document = read_document(path, required=KEYS, optional=frozenset({"note"}))
    assert document.content == {"version": 1, "items": ["a"], "note": "kept"}
    assert document.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert document.path == path


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("version: 1\nitems: [a\n", "not valid YAML"),
        ("- a\n", "must be a mapping"),
        ("version: 1\n", r"missing key\(s\) \['items'\]"),
        ("version: 1\nitems: []\nother: 1\n", r"unknown key\(s\) \['other'\]"),
        ("version: 2\nitems: []\n", "version must be 1, got 2"),
    ],
)
def test_document_errors(tmp_path: Path, text: str, message: str) -> None:
    path = write(tmp_path, "doc.yaml", text)
    with pytest.raises(OverridesFormatError, match=message):
        read_document(path, required=KEYS)


def test_a_missing_document(tmp_path: Path) -> None:
    with pytest.raises(OverridesFormatError, match="does not exist"):
        read_document(tmp_path / "absent.yaml", required=KEYS)


def test_check_keys_needs_a_mapping() -> None:
    with pytest.raises(OverridesFormatError, match="here must be a mapping"):
        check_keys(["a"], KEYS, frozenset(), "here")


def test_lists() -> None:
    assert require_list([1], "here") == [1]
    for value in ([], "a", None):
        with pytest.raises(OverridesFormatError, match="non-empty list"):
            require_list(value, "here")


def test_text() -> None:
    assert require_text("  a b ", "here") == "a b"
    for value in ("  ", 3, None):
        with pytest.raises(OverridesFormatError, match="non-empty text"):
            require_text(value, "here")


def test_dates() -> None:
    assert require_date(dt.date(2026, 11, 3), "here") == pd.Timestamp("2026-11-03")
    for value in ("2026-11-03", dt.datetime(2026, 11, 3, 9), 20261103):
        with pytest.raises(OverridesFormatError, match="unquoted"):
            require_date(value, "here")


def test_clocks() -> None:
    assert require_clock("08:55", "here") == dt.time(8, 55)
    assert require_clock("23:59", "here") == dt.time(23, 59)
    # 535 is how YAML 1.1 reads an unquoted 08:55.
    for value in ("8:55", "24:00", "09:60", 535, None):
        with pytest.raises(OverridesFormatError, match='quoted as "HH:MM"'):
            require_clock(value, "here")
