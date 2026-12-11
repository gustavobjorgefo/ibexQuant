# ibexQuant\src\ibexQuant\data\reference\documents.py

"""
Reading the hand-written YAML documents of the overrides root (ADR 0019, I1.13).

Responsibility
--------------
The checks every reference document shares: the file exists, is valid YAML, is a mapping
with ``version: 1`` and only known keys, and holds typed values (non-empty text, a calendar
date, a time of day). Each module validates its own schema with these helpers and reports
errors as :class:`OverridesFormatError`, naming the file and the entry.

Contract
--------
- Dates are written unquoted (``2026-11-03``), so YAML reads them as dates; a quoted date
  is text and is refused.
- Times of day are quoted ``"HH:MM"``: unquoted, YAML 1.1 would read ``08:55`` as a
  base-60 integer.

What does not belong here
-------------------------
- Locating the overrides root — see ``ibexQuant.data.store.resolve_overrides_root``.
- The schema of each document — see the module that reads it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
import yaml

from ibexQuant.data.reference.overrides import OverridesFormatError

SCHEMA_VERSION: Final[int] = 1

_CLOCK_PATTERN: Final[re.Pattern[str]] = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


@dataclass(frozen=True, slots=True)
class Document:
    """
    A reference document read from disk.

    Attributes
    ----------
    path : Path
        The file read.
    content : dict[str, object]
        The top-level mapping, ``version`` included.
    sha256 : str
        Hash of the bytes read, recorded by the builds that use the document.
    """

    path: Path
    content: dict[str, object]
    sha256: str


def read_document(
    path: Path, *, required: frozenset[str], optional: frozenset[str] = frozenset()
) -> Document:
    """
    Read a YAML document and check its version and top-level keys.

    Parameters
    ----------
    path : Path
        The file to read.
    required, optional : frozenset[str]
        Top-level keys besides ``version``.

    Returns
    -------
    Document

    Raises
    ------
    OverridesFormatError
        If the file does not exist, is not valid YAML, is not a mapping, has a missing or
        unknown key, or its version is not :data:`SCHEMA_VERSION`.
    """
    if not path.is_file():
        raise OverridesFormatError(f"{path} does not exist.")
    raw = path.read_bytes()
    try:
        content = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise OverridesFormatError(f"{path} is not valid YAML: {error}") from error
    mapping = check_keys(content, required | {"version"}, optional, str(path))
    if mapping["version"] != SCHEMA_VERSION:
        raise OverridesFormatError(
            f"{path}: version must be {SCHEMA_VERSION}, got {mapping['version']!r}."
        )
    return Document(path=path, content=mapping, sha256=hashlib.sha256(raw).hexdigest())


def check_keys(
    value: object, required: frozenset[str], optional: frozenset[str], where: str
) -> dict[str, object]:
    """
    Return ``value`` as a mapping holding every required key and no unknown one.

    Raises
    ------
    OverridesFormatError
        If ``value`` is not a mapping, or a key is missing or unknown.
    """
    if not isinstance(value, dict):
        raise OverridesFormatError(f"{where} must be a mapping.")
    keys = {str(key) for key in value}
    missing = sorted(required - keys)
    if missing:
        raise OverridesFormatError(f"{where}: missing key(s) {missing}.")
    unknown = sorted(keys - required - optional)
    if unknown:
        raise OverridesFormatError(f"{where}: unknown key(s) {unknown}.")
    return {str(key): item for key, item in value.items()}


def require_list(value: object, where: str) -> list[object]:
    """
    Return ``value`` as a non-empty list.

    Raises
    ------
    OverridesFormatError
        If ``value`` is not a list or is empty.
    """
    if not isinstance(value, list) or not value:
        raise OverridesFormatError(f"{where} must be a non-empty list.")
    return value


def require_text(value: object, where: str) -> str:
    """
    Return ``value`` stripped, when it is non-empty text.

    Raises
    ------
    OverridesFormatError
        If ``value`` is not text, or is blank.
    """
    if not isinstance(value, str) or not value.strip():
        raise OverridesFormatError(f"{where} must be non-empty text.")
    return value.strip()


def require_date(value: object, where: str) -> pd.Timestamp:
    """
    Return ``value`` as a midnight timestamp, when YAML read it as a date.

    Raises
    ------
    OverridesFormatError
        If ``value`` is not a date (a quoted date, or a date with a time, is refused).
    """
    if not isinstance(value, dt.date) or isinstance(value, dt.datetime):
        raise OverridesFormatError(f"{where} must be a date written as YYYY-MM-DD, unquoted.")
    return pd.Timestamp(value)


def require_clock(value: object, where: str) -> dt.time:
    """
    Return ``value`` as a time of day, when it is quoted ``"HH:MM"``.

    Raises
    ------
    OverridesFormatError
        If ``value`` is not text in the 24-hour ``HH:MM`` form.
    """
    match = _CLOCK_PATTERN.match(value) if isinstance(value, str) else None
    if match is None:
        raise OverridesFormatError(f'{where} must be a time of day quoted as "HH:MM".')
    return dt.time(int(match.group(1)), int(match.group(2)))
