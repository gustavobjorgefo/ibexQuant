# ibexQuant\tests\support\feature_panels.py

"""
Synthetic panels and comparisons for feature tests.

Panels have consistent OHLCV bars (low <= open, close <= high) and, on
request, every kind of missing data and a universe mask that changes over
time, so a test exercises observation time and the mask at once.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd

from ibexQuant.data.panel import Panel

# Same tolerances as the kernel parity tests (ADR 0008, D1.6).
PARITY_RTOL: Final[float] = 1e-9
PARITY_ATOL: Final[float] = 1e-12

PRICE_FIELDS: Final[tuple[str, ...]] = ("open", "high", "low", "close")
SYMBOLS: Final[tuple[str, ...]] = ("COMPLETE", "LISTED", "DELISTED", "SUSPENDED")
SESSIONS: Final[int] = 200


def ohlcv_panel(seed: int = 0, *, gaps: bool = False, mask: bool = False) -> Panel:
    """
    Build a reproducible daily OHLCV panel.

    Parameters
    ----------
    seed : int
        Random seed.
    gaps : bool
        Add a late listing (``LISTED``), a delisting (``DELISTED``) and
        interior gaps (``SUSPENDED``), as ``NaN`` in every field.
    mask : bool
        Remove ``COMPLETE`` from the universe for 30 sessions and
        ``SUSPENDED`` for the last 20, as an index rebalance would.
    """
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2024-01-01", periods=SESSIONS, name="timestamp")
    columns = pd.Index(SYMBOLS, name="symbol")
    shape = (SESSIONS, len(SYMBOLS))

    close = 30.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=shape), axis=0))
    open_ = close * np.exp(rng.normal(0.0, 0.01, size=shape))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 0.01, size=shape)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 0.01, size=shape)))
    volume = rng.integers(1_000, 100_000, size=shape).astype(float)

    fields = {
        name: pd.DataFrame(values, index=index, columns=columns)
        for name, values in zip(
            ("open", "high", "low", "close", "volume"),
            (open_, high, low, close, volume),
            strict=True,
        )
    }
    if gaps:
        missing = np.zeros(shape, dtype=bool)
        missing[:40, 1] = True
        missing[-30:, 2] = True
        missing[rng.choice(np.arange(10, SESSIONS - 10), size=12, replace=False), 3] = True
        missing[100:105, 3] = True
        fields = {name: frame.mask(missing) for name, frame in fields.items()}

    universe = None
    if mask:
        members = np.ones(shape, dtype=bool)
        members[60:90, 0] = False
        members[-20:, 3] = False
        universe = pd.DataFrame(members, index=index, columns=columns)
    return Panel(fields, universe)


def rescale_prices(panel: Panel, factors: Sequence[float]) -> Panel:
    """
    Multiply each asset's price fields by its own factor, leaving the others unchanged.

    One factor per symbol, in the panel's order, as a corporate event of one
    asset rescales only that asset's adjusted history (0005, D0.3a).
    """
    scale = pd.Series(factors, index=panel.field("close").columns, dtype=float)
    fields = {
        name: panel.field(name).mul(scale, axis=1) if name in PRICE_FIELDS else panel.field(name)
        for name in panel.fields
    }
    return Panel(fields, panel.universe_mask)


def truncate(panel: Panel, position: int) -> Panel:
    """Keep the bars up to and including *position*, as if nothing came after."""
    fields = {name: panel.field(name).iloc[: position + 1] for name in panel.fields}
    return Panel(fields, panel.universe_mask.iloc[: position + 1])


def assert_frames_close(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Compare values within the parity tolerance, with ``NaN`` in the same places."""
    assert actual.index.equals(expected.index)
    assert actual.columns.equals(expected.columns)
    np.testing.assert_allclose(
        actual.to_numpy(),
        expected.to_numpy(),
        rtol=PARITY_RTOL,
        atol=PARITY_ATOL,
        equal_nan=True,
    )


def leading_nan(frame: pd.DataFrame) -> list[int]:
    """Count, per column, the ``NaN`` before the first value."""
    counts = []
    for column in frame.columns:
        valid = frame[column].notna().to_numpy()
        counts.append(int(valid.argmax()) if valid.any() else len(valid))
    return counts
