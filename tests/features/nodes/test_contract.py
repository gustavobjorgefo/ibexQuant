# ibexQuant\tests\features\nodes\test_contract.py

"""
Contract battery: four tests every concrete node passes (ADR 0021, D2.10).

1. Lookback: on data without gaps, leading NaN == ``feature.lookback``.
2. No look-ahead: the value at *t* does not change when the bars after *t*
   are removed.
3. Parity: ``evaluate_incremental`` equals ``evaluate``.
4. Scale: each asset's prices are multiplied by its own factor, as a
   corporate event rescales one asset's adjusted history. An ``invariant``
   node keeps its output; a ``level`` node's output is multiplied by each
   asset's factor; a ``scale_dependent`` node, which compares price levels
   across assets and is forbidden on an adjusted panel (0005, D0.3a), must
   change, which shows the test catches it (ADR 0021, amendment of
   2026-12-17, R1).

Every concrete node class of ``ibexQuant.features.nodes`` needs at least one
case in ``CASES``; ``test_every_node_class_has_a_case`` enforces it.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import pandas as pd
import pytest
from support.feature_panels import (
    SESSIONS,
    assert_frames_close,
    leading_nan,
    ohlcv_panel,
    rescale_prices,
    truncate,
)

import ibexQuant.features.nodes
from ibexQuant.features.core import Feature, evaluate, evaluate_incremental
from ibexQuant.features.nodes import (
    Add,
    CsRank,
    CsZScore,
    Div,
    Ema,
    EwmaVolatility,
    Field,
    HistoricalVolatility,
    Lag,
    Log,
    LogReturn,
    Mul,
    Neg,
    RollingStd,
    RollingSum,
    RollingZScore,
    SimpleReturn,
    Sma,
    Sub,
    low_excursion,
    low_excursion_z,
    parkinson_ewma_volatility,
    parkinson_term,
    price_anchor,
)

# One factor per symbol of the synthetic panel, distinct and on both sides of 1.
SCALE_FACTORS: Final[tuple[float, ...]] = (7.3, 0.25, 13.0, 1.9)
CUT_POSITIONS: Final[tuple[int, ...]] = (0, 1, 41, 102, 150, SESSIONS - 2)

type Scale = Literal["invariant", "level", "scale_dependent"]


@dataclass(frozen=True)
class ContractCase:
    """An example node and how it responds to a change of price scale."""

    feature: Feature
    scale: Scale

    def __str__(self) -> str:
        return repr(self.feature)


CLOSE: Final = Field("close")
HIGH: Final = Field("high")
LOW: Final = Field("low")
RETURNS: Final = LogReturn(CLOSE)
ANCHOR: Final = price_anchor(CLOSE, span=2)
VOLATILITY: Final = parkinson_ewma_volatility(HIGH, LOW, decay=0.94)
EXCURSION: Final = low_excursion(LOW, ANCHOR)

CASES: Final[tuple[ContractCase, ...]] = (
    # Source
    ContractCase(CLOSE, "level"),
    ContractCase(Field("low"), "level"),
    ContractCase(Field("volume"), "invariant"),
    # Time series
    ContractCase(SimpleReturn(CLOSE), "invariant"),
    ContractCase(RETURNS, "invariant"),
    ContractCase(RollingSum(RETURNS, 20), "invariant"),
    ContractCase(RollingSum(Field("volume"), 5), "invariant"),
    ContractCase(RollingStd(RETURNS, 10), "invariant"),
    ContractCase(RollingStd(CLOSE, 10, ddof=0), "level"),
    ContractCase(HistoricalVolatility(RETURNS, 20), "invariant"),
    ContractCase(Sma(CLOSE, 20), "level"),
    ContractCase(Ema.from_span(CLOSE, 2), "level"),
    ContractCase(Ema.from_halflife(RETURNS, 10, tolerance=1e-4), "invariant"),
    ContractCase(EwmaVolatility.from_decay(RETURNS, 0.94), "invariant"),
    ContractCase(Lag(CLOSE, 1), "level"),
    ContractCase(Lag(Sma(CLOSE, 5), 3), "level"),
    ContractCase(RollingZScore(CLOSE, 20), "invariant"),
    ContractCase(RollingZScore(SimpleReturn(CLOSE), 10, ddof=0), "invariant"),
    # Element-wise, written with the operators where they exist
    ContractCase(CLOSE + Field("open"), "level"),
    ContractCase(Add(RETURNS, 1.0), "invariant"),
    ContractCase(CLOSE - Lag(CLOSE, 1), "level"),
    ContractCase(1 - SimpleReturn(CLOSE), "invariant"),
    ContractCase(100 * RETURNS, "invariant"),
    ContractCase(Mul(CLOSE, 2.0), "level"),
    ContractCase(CLOSE / Sma(CLOSE, 20), "invariant"),
    ContractCase(Field("volume") / 1_000, "invariant"),
    ContractCase(-RETURNS, "invariant"),
    ContractCase(Log(Field("high") / Field("low")), "invariant"),
    ContractCase(Sub(Div(CLOSE, Lag(CLOSE, 5)), 1.0), "invariant"),
    ContractCase(Neg(Sma(CLOSE, 3)), "level"),
    # Cross-sectional, with a universe mask that changes over time
    ContractCase(CsRank(RollingSum(RETURNS, 20)), "invariant"),
    ContractCase(CsRank(CLOSE), "scale_dependent"),  # forbidden on adjusted prices
    ContractCase(CsZScore(RETURNS), "invariant"),
    ContractCase(CsZScore(CLOSE / Sma(CLOSE, 10), ddof=0), "invariant"),
    ContractCase(RollingZScore(CsRank(RETURNS), 10), "invariant"),
    # Compositions: S002's F0-F3 with common market values (D2.16, D2.18)
    ContractCase(ANCHOR, "level"),
    ContractCase(parkinson_term(HIGH, LOW), "invariant"),
    ContractCase(VOLATILITY, "invariant"),
    ContractCase(EXCURSION, "invariant"),
    ContractCase(low_excursion_z(EXCURSION, VOLATILITY), "invariant"),
)

contract_cases = pytest.mark.parametrize("case", CASES, ids=str)


# --- Registry ---


def _concrete_node_classes() -> set[type[Feature]]:
    """Every non-abstract Feature subclass defined in ``ibexQuant.features.nodes``."""
    package = ibexQuant.features.nodes
    for module in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
        importlib.import_module(module.name)

    found: set[type[Feature]] = set()
    pending: list[type[Feature]] = [Feature]
    while pending:
        for subclass in pending.pop().__subclasses__():
            pending.append(subclass)
            if subclass.__module__.startswith(package.__name__) and not inspect.isabstract(
                subclass
            ):
                found.add(subclass)
    return found


def test_every_node_class_has_a_case() -> None:
    covered = {type(case.feature) for case in CASES}
    missing = sorted(cls.__qualname__ for cls in _concrete_node_classes() - covered)
    assert not missing, f"Add contract cases for: {missing}"


# --- The four tests ---


@contract_cases
def test_lookback_equals_leading_nan(case: ContractCase) -> None:
    result = evaluate(case.feature, ohlcv_panel(seed=1))
    assert leading_nan(result) == [case.feature.lookback] * result.shape[1]


@contract_cases
def test_value_at_t_ignores_later_bars(case: ContractCase) -> None:
    panel = ohlcv_panel(seed=2, gaps=True, mask=True)
    full = evaluate(case.feature, panel)
    for position in CUT_POSITIONS:
        truncated = evaluate(case.feature, truncate(panel, position))
        assert_frames_close(truncated.iloc[[position]], full.iloc[[position]])


@contract_cases
def test_incremental_matches_batch(case: ContractCase) -> None:
    panel = ohlcv_panel(seed=3, gaps=True, mask=True)
    assert_frames_close(evaluate_incremental(case.feature, panel), evaluate(case.feature, panel))


@contract_cases
def test_declared_scale_behaviour(case: ContractCase) -> None:
    panel = ohlcv_panel(seed=4, gaps=True, mask=True)
    original = evaluate(case.feature, panel)
    rescaled = evaluate(case.feature, rescale_prices(panel, SCALE_FACTORS))
    if case.scale == "scale_dependent":
        assert not np.allclose(rescaled.to_numpy(), original.to_numpy(), equal_nan=True)
        return
    if case.scale == "level":
        original = original.mul(pd.Series(SCALE_FACTORS, index=original.columns), axis=1)
    assert_frames_close(rescaled, original)
