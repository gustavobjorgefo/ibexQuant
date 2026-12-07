# ibexQuant\tests\data\reference\test_overrides.py

"""Tests for :func:`ibexQuant.data.reference.load_link_overrides` (ADR 0012, H2.10)."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import pytest
from support.reference import write_links

from ibexQuant.data.reference import (
    IsinBreak,
    IsinPair,
    LinkOverrides,
    OverridesFormatError,
    life_name,
    load_link_overrides,
    parse_life,
)


def write(folder: Path, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "ticker_links.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_links_and_rejections_in_file_order(tmp_path: Path) -> None:
    write_links(tmp_path, links=[("A1", "B1"), ("A2", "B2")], rejections=[("A3", "B3")])

    overrides = load_link_overrides(tmp_path)

    assert overrides.links == (IsinPair("A1", "B1", "reviewed"), IsinPair("A2", "B2", "reviewed"))
    assert overrides.rejections == (IsinPair("A3", "B3", "reviewed"),)


def test_hash_of_the_file(tmp_path: Path) -> None:
    path = write_links(tmp_path, links=[("A1", "B1")])
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert load_link_overrides(tmp_path).sha256 == expected


def test_version_only_means_no_decisions(tmp_path: Path) -> None:
    write(tmp_path, "version: 1\n")
    overrides = load_link_overrides(tmp_path)
    assert (overrides.links, overrides.rejections, overrides.breaks) == ((), (), ())


def test_values_are_stripped(tmp_path: Path) -> None:
    write(tmp_path, "version: 1\nlinks:\n  - {from: ' A1 ', to: 'B1 ', note: ' why '}\n")
    assert load_link_overrides(tmp_path).links == (IsinPair("A1", "B1", "why"),)


# --- Breaks and lives (amendment of 2026-12-02) ---

BREAKS = """\
version: 1
breaks:
  - {isin: ' BRELPLACNPR6 ', start: 2010-12-21, note: ' PN moved to a dormant ISIN '}
  - {isin: BRELPLACNPR6, start: 2015-01-02, note: reused again}
links:
  - {from: BRELPLACNPB0, to: BRELPLACNPR6@20101221, note: PNB became PN}
rejections:
  - {from: BRELPLACNPR6, to: BRELPLACNPB0, note: the old PN ended in 2006}
"""


def test_breaks_are_read_in_file_order(tmp_path: Path) -> None:
    write(tmp_path, BREAKS)
    overrides = load_link_overrides(tmp_path)
    assert overrides.breaks == (
        IsinBreak("BRELPLACNPR6", dt.date(2010, 12, 21), "PN moved to a dormant ISIN"),
        IsinBreak("BRELPLACNPR6", dt.date(2015, 1, 2), "reused again"),
    )
    assert overrides.breaks[0].life == "BRELPLACNPR6@20101221"


def test_links_and_rejections_name_lives(tmp_path: Path) -> None:
    write(tmp_path, BREAKS)
    overrides = load_link_overrides(tmp_path)
    assert overrides.links == (IsinPair("BRELPLACNPB0", "BRELPLACNPR6@20101221", "PNB became PN"),)
    assert overrides.rejections[0].from_isin == "BRELPLACNPR6"


def test_life_names_round_trip() -> None:
    assert life_name("BRX") == "BRX"
    assert life_name("BRX", dt.date(2017, 12, 15)) == "BRX@20171215"
    assert parse_life("BRX") == ("BRX", None)
    assert parse_life("BRX@20171215") == ("BRX", dt.date(2017, 12, 15))


@pytest.mark.parametrize("name", ["BRX@2017", "BRX@20171315", "@20171215", "BRX@20171215@1"])
def test_bad_life_names(name: str) -> None:
    with pytest.raises(ValueError, match="is not <ISIN>@<YYYYMMDD>"):
        parse_life(name)


def test_none_has_no_hash() -> None:
    assert LinkOverrides.none() == LinkOverrides(links=(), rejections=(), breaks=(), sha256=None)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(OverridesFormatError, match="--no-overrides"):
        load_link_overrides(tmp_path)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("version: [1\n", "not valid YAML"),
        ("- 1\n", "must be a mapping"),
        ("version: 2\n", "version must be 1"),
        ("version: 1\nlink: []\n", "unknown key"),
        ("version: 1\nlinks: {from: A, to: B, note: x}\n", "must be a list"),
        ("version: 1\nlinks:\n  - {from: A, to: B}\n", "exactly 'from', 'to' and 'note'"),
        ("version: 1\nlinks:\n  - {from: A, to: B, note: x, ratio: 2}\n", "exactly"),
        ("version: 1\nlinks:\n  - {from: A, to: B, note: ''}\n", "non-empty text"),
        ("version: 1\nlinks:\n  - {from: A, to: 7, note: x}\n", "non-empty text"),
        ("version: 1\nlinks:\n  - {from: A, to: A, note: x}\n", "same ISIN"),
        (
            "version: 1\nlinks:\n  - {from: A, to: B, note: x}\n"
            "rejections:\n  - {from: A, to: B, note: y}\n",
            "decided twice",
        ),
        ("version: 1\nbreaks: {isin: A, start: 2010-12-21, note: x}\n", "'breaks' must be a list"),
        ("version: 1\nbreaks:\n  - {isin: A, start: 2010-12-21}\n", "exactly 'isin'"),
        ("version: 1\nbreaks:\n  - {isin: A, start: 2010-12-21, note: ''}\n", "non-empty"),
        (
            "version: 1\nbreaks:\n  - {isin: A@20101221, start: 2010-12-21, note: x}\n",
            "not a life",
        ),
        ("version: 1\nbreaks:\n  - {isin: A, start: '21/12/2010', note: x}\n", "must be a date"),
        ("version: 1\nbreaks:\n  - {isin: A, start: 2010-12-21 10:00:00, note: x}\n", "a date"),
        (
            "version: 1\nbreaks:\n  - {isin: A, start: 2010-12-21, note: x}\n"
            "  - {isin: A, start: 2010-12-21, note: y}\n",
            "A@20101221 is declared twice",
        ),
        ("version: 1\nlinks:\n  - {from: A, to: B@2010, note: x}\n", "YYYYMMDD"),
        ("version: 1\nlinks:\n  - {from: A, to: B@20101221, note: x}\n", "not a life of"),
        (
            "version: 1\nbreaks:\n  - {isin: A, start: 2010-12-21, note: x}\n"
            "links:\n  - {from: A, to: A@20101221, note: x}\n",
            "same ISIN",
        ),
    ],
    ids=[
        "breaks-not-a-list",
        "break-missing-note",
        "break-empty-note",
        "break-names-a-life",
        "break-start-text",
        "break-start-datetime",
        "break-twice",
        "bad-life-name",
        "undeclared-life",
        "two-lives-of-one-isin",
        "invalid-yaml",
        "not-a-mapping",
        "wrong-version",
        "unknown-key",
        "links-not-a-list",
        "missing-note",
        "extra-key",
        "empty-note",
        "not-text",
        "same-isin",
        "decided-twice",
    ],
)
def test_invalid_files(tmp_path: Path, text: str, match: str) -> None:
    write(tmp_path, text)
    with pytest.raises(OverridesFormatError, match=match):
        load_link_overrides(tmp_path)


def test_errors_are_value_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_link_overrides(tmp_path)
