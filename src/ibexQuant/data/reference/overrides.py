# ibexQuant\src\ibexQuant\data\reference\overrides.py

"""
Hand-made link decisions: ``ticker_links.yaml`` (ADR 0012, H2.10).

Responsibility
--------------
Read and validate the *shape* of the override file: version, lists of
``from`` / ``to`` / ``note`` entries, no pair decided twice, and the
``breaks:`` that cut a reused ISIN into lives (amendment of 2026-12-02):
``isin`` / ``start`` / ``note``, no break declared twice.

Contract
--------
- A life is named by its ISIN (the first life) or ``<ISIN>@<YYYYMMDD>`` (the
  life a break starts on that session); see :func:`life_name`.
- ``links:`` and ``rejections:`` may name a life; a ``@`` name must be one of
  the file's breaks, and the two sides of an entry must be different ISINs.
- Whether the ISINs exist, the pair is in time order and a break's ``start``
  follows a session without trades is checked by the build, which has the
  spans.

What does not belong here
-------------------------
- Locating the file — see ``ibexQuant.data.store.resolve_overrides_root``.
- Applying the decisions — see ``security_master``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Self

import yaml

OVERRIDES_FILE: Final[str] = "ticker_links.yaml"
SCHEMA_VERSION: Final[int] = 1
LIFE_SEPARATOR: Final[str] = "@"
_TOP_KEYS: Final[frozenset[str]] = frozenset({"version", "links", "rejections", "breaks"})
_ENTRY_KEYS: Final[frozenset[str]] = frozenset({"from", "to", "note"})
_BREAK_KEYS: Final[frozenset[str]] = frozenset({"isin", "start", "note"})
_LIFE: Final[re.Pattern[str]] = re.compile(r"^(?P<isin>[^@\s]+)@(?P<start>\d{8})$")


class OverridesFormatError(ValueError):
    """The override file is missing, unreadable or breaks its schema."""


@dataclass(frozen=True, slots=True)
class IsinPair:
    """One decision: the listing ``from_isin`` continues (or not) as ``to_isin``."""

    from_isin: str
    to_isin: str
    note: str


@dataclass(frozen=True, slots=True)
class IsinBreak:
    """One reviewed break: from ``start`` on, ``isin`` names a new security's life."""

    isin: str
    start: dt.date
    note: str

    @property
    def life(self) -> str:
        """The name of the life this break starts."""
        return life_name(self.isin, self.start)


def life_name(isin: str, start: dt.date | None = None) -> str:
    """
    Name a life of an ISIN (ADR 0012, H2.11, amendment of 2026-12-02).

    Parameters
    ----------
    isin : str
        The ISIN.
    start : datetime.date, optional
        First session of a life started by a break; ``None`` for the first life.

    Returns
    -------
    str
        ``isin`` for the first life, ``<ISIN>@<YYYYMMDD>`` otherwise.
    """
    return isin if start is None else f"{isin}{LIFE_SEPARATOR}{start:%Y%m%d}"


def parse_life(name: str) -> tuple[str, dt.date | None]:
    """
    Split a life name into its ISIN and the start of the life.

    Parameters
    ----------
    name : str
        An ISIN or ``<ISIN>@<YYYYMMDD>``.

    Returns
    -------
    tuple[str, datetime.date or None]
        The ISIN, and the first session of the life or ``None`` for the first life.

    Raises
    ------
    ValueError
        If ``name`` has a ``@`` but not a valid ``YYYYMMDD`` date after it.
    """
    if LIFE_SEPARATOR not in name:
        return name, None
    match = _LIFE.match(name)
    try:
        if match is None:
            raise ValueError("no ISIN before '@' or no 8 digits after it")
        return match["isin"], dt.datetime.strptime(match["start"], "%Y%m%d").date()
    except ValueError as error:
        raise ValueError(f"{name!r} is not <ISIN>@<YYYYMMDD> ({error}).") from error


@dataclass(frozen=True, slots=True)
class LinkOverrides:
    """
    The decisions of one override file.

    Attributes
    ----------
    links, rejections : tuple[IsinPair, ...]
        Pairs to link, and candidates reviewed and not linked; each side is a
        life name (:func:`life_name`).
    breaks : tuple[IsinBreak, ...]
        Reviewed breaks of reused ISINs.
    sha256 : str or None
        Hash of the file read; ``None`` when building without overrides.
    """

    links: tuple[IsinPair, ...]
    rejections: tuple[IsinPair, ...]
    breaks: tuple[IsinBreak, ...]
    sha256: str | None

    @classmethod
    def none(cls) -> Self:
        """No decisions: the result of building with ``--no-overrides``."""
        return cls(links=(), rejections=(), breaks=(), sha256=None)


def load_link_overrides(root: Path) -> LinkOverrides:
    """
    Read ``ticker_links.yaml`` from the overrides root.

    Parameters
    ----------
    root : Path
        The overrides root (see ``resolve_overrides_root``).

    Returns
    -------
    LinkOverrides
        The decisions, in file order.

    Raises
    ------
    OverridesFormatError
        If the file does not exist, is not valid YAML, or breaks the schema.
    """
    path = root / OVERRIDES_FILE
    if not path.is_file():
        raise OverridesFormatError(
            f"{path} does not exist. Create it with 'version: 1', or build with --no-overrides."
        )
    raw = path.read_bytes()
    try:
        document = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise OverridesFormatError(f"{path} is not valid YAML: {error}") from error

    if not isinstance(document, dict):
        raise OverridesFormatError(f"{path} must be a mapping with 'version: 1'.")
    unknown = sorted(set(document) - _TOP_KEYS)
    if unknown:
        raise OverridesFormatError(f"{path}: unknown key(s) {unknown}.")
    if document.get("version") != SCHEMA_VERSION:
        raise OverridesFormatError(
            f"{path}: version must be {SCHEMA_VERSION}, got {document.get('version')!r}."
        )

    breaks = _breaks(document.get("breaks"), path)
    lives = {entry.life for entry in breaks}
    links = _entries(document.get("links"), "links", path, lives)
    rejections = _entries(document.get("rejections"), "rejections", path, lives)
    seen: set[tuple[str, str]] = set()
    for pair in (*links, *rejections):
        key = (pair.from_isin, pair.to_isin)
        if key in seen:
            raise OverridesFormatError(f"{path}: {key[0]} -> {key[1]} is decided twice.")
        seen.add(key)
    return LinkOverrides(
        links=links,
        rejections=rejections,
        breaks=breaks,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _breaks(value: object, path: Path) -> tuple[IsinBreak, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise OverridesFormatError(f"{path}: 'breaks' must be a list.")
    breaks: list[IsinBreak] = []
    for index, entry in enumerate(value):
        where = f"{path}: breaks[{index}]"
        if not isinstance(entry, dict) or set(entry) != _BREAK_KEYS:
            raise OverridesFormatError(f"{where} must have exactly 'isin', 'start' and 'note'.")
        isin, start, note = entry["isin"], entry["start"], entry["note"]
        if not all(isinstance(item, str) and item.strip() for item in (isin, note)):
            raise OverridesFormatError(f"{where}: 'isin' and 'note' must be non-empty text.")
        if LIFE_SEPARATOR in isin:
            raise OverridesFormatError(f"{where}: 'isin' is an ISIN, not a life.")
        # YAML reads an unquoted 2010-12-21 as a date; a datetime or text is a typo.
        if not isinstance(start, dt.date) or isinstance(start, dt.datetime):
            raise OverridesFormatError(f"{where}: 'start' must be a date (YYYY-MM-DD).")
        found = IsinBreak(isin.strip(), start, note.strip())
        if any(item.life == found.life for item in breaks):
            raise OverridesFormatError(f"{where}: {found.life} is declared twice.")
        breaks.append(found)
    return tuple(breaks)


def _entries(value: object, section: str, path: Path, lives: set[str]) -> tuple[IsinPair, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise OverridesFormatError(f"{path}: '{section}' must be a list.")
    pairs = []
    for index, entry in enumerate(value):
        where = f"{path}: {section}[{index}]"
        if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
            raise OverridesFormatError(f"{where} must have exactly 'from', 'to' and 'note'.")
        values = {key: entry[key] for key in _ENTRY_KEYS}
        if not all(isinstance(item, str) and item.strip() for item in values.values()):
            raise OverridesFormatError(f"{where}: 'from', 'to' and 'note' must be non-empty text.")
        from_isin, to_isin = values["from"].strip(), values["to"].strip()
        for side in (from_isin, to_isin):
            try:
                parse_life(side)
            except ValueError as error:
                raise OverridesFormatError(f"{where}: {error}") from error
            if LIFE_SEPARATOR in side and side not in lives:
                raise OverridesFormatError(f"{where}: {side} is not a life of 'breaks'.")
        if parse_life(from_isin)[0] == parse_life(to_isin)[0]:
            raise OverridesFormatError(f"{where}: 'from' and 'to' are the same ISIN.")
        pairs.append(IsinPair(from_isin, to_isin, values["note"].strip()))
    return tuple(pairs)
