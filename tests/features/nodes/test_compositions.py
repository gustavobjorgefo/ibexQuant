# ibexQuant\tests\features\nodes\test_compositions.py

"""Tests for the named compositions: S002's F0-F3 (ADR 0021, D2.16-D2.18; WO-0009)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from support.feature_panels import SYMBOLS, assert_frames_close, ohlcv_panel

from ibexQuant.data.panel import Panel
from ibexQuant.features.core import Feature, evaluate, evaluate_incremental
from ibexQuant.features.kernels import alpha_from_decay, ema, ewma_volatility
from ibexQuant.features.nodes import (
    Div,
    Ema,
    EwmaVolatility,
    Field,
    Lag,
    Log,
    low_excursion,
    low_excursion_z,
    parkinson_ewma_volatility,
    parkinson_term,
    price_anchor,
)
from ibexQuant.features.nodes.compositions import PARKINSON_SCALE

CLOSE, HIGH, LOW = Field("close"), Field("high"), Field("low")

# Common market values, used as examples (D2.16).
ANCHOR = price_anchor(CLOSE, span=2)
VOLATILITY = parkinson_ewma_volatility(HIGH, LOW, decay=0.94)
EXCURSION = low_excursion(LOW, ANCHOR)
EXCURSION_Z = low_excursion_z(EXCURSION, VOLATILITY)

F0_TO_F3 = pytest.mark.parametrize(
    "feature", [ANCHOR, VOLATILITY, EXCURSION, EXCURSION_Z], ids=["F0", "F1", "F2", "F3"]
)


# --- Structure ---


def test_compositions_are_the_documented_graphs() -> None:
    assert Ema(CLOSE, alpha=2 / 3) == ANCHOR
    assert parkinson_term(HIGH, LOW) == Div(Log(Div(HIGH, LOW)), PARKINSON_SCALE)
    assert EwmaVolatility(parkinson_term(HIGH, LOW), alpha=alpha_from_decay(0.94)) == VOLATILITY
    assert Log(Div(LOW, Lag(ANCHOR, 1))) == EXCURSION
    assert Div(EXCURSION, Lag(VOLATILITY, 1)) == EXCURSION_Z


def test_parkinson_scale() -> None:
    assert pytest.approx(math.sqrt(4 * math.log(2))) == PARKINSON_SCALE


@pytest.mark.parametrize(
    ("feature", "lookback"),
    [(ANCHOR, 7), (parkinson_term(HIGH, LOW), 0), (VOLATILITY, 112), (EXCURSION, 8)],
    ids=["F0", "Parkinson term", "F1", "F2"],
)
def test_lookback(feature: Feature, lookback: int) -> None:
    assert feature.lookback == lookback


def test_f3_first_value_on_the_114th_observation() -> None:
    assert EXCURSION_Z.lookback == 113
    values = evaluate(EXCURSION_Z, ohlcv_panel(seed=20))
    first_valid = values.notna().to_numpy().argmax(axis=0)
    assert first_valid.tolist() == [113] * len(SYMBOLS)


# --- Values ---


def test_values_match_the_definitions() -> None:
    panel = ohlcv_panel(seed=21)
    close, high, low = (panel.field(name) for name in ("close", "high", "low"))

    anchor = ema(close, 2 / 3)
    volatility = ewma_volatility(np.log(high / low) / PARKINSON_SCALE, alpha_from_decay(0.94))
    excursion = np.log(low / anchor.shift(1))
    excursion_z = excursion / volatility.shift(1)

    for feature, expected in [
        (ANCHOR, anchor),
        (VOLATILITY, volatility),
        (EXCURSION, excursion),
        (EXCURSION_Z, excursion_z),
    ]:
        assert_frames_close(evaluate(feature, panel), expected)


# --- No look-ahead (WO-0009) ---


def _perturb_after(panel: Panel, position: int, seed: int) -> Panel:
    """Replace every bar after *position* with unrelated, still consistent, values."""
    rng = np.random.default_rng(seed)
    factor = np.exp(rng.normal(0.0, 0.3, size=(panel.shape[0] - position - 1, panel.shape[1])))
    fields = {}
    for name in panel.fields:
        frame = panel.field(name).copy()
        frame.iloc[position + 1 :] = frame.iloc[position + 1 :].to_numpy() * factor
        fields[name] = frame
    return Panel(fields, panel.universe_mask)


@F0_TO_F3
@pytest.mark.parametrize("execute", [evaluate, evaluate_incremental], ids=["batch", "incremental"])
def test_changing_later_bars_leaves_earlier_values_unchanged(
    feature: Feature, execute: Callable[[Feature, Panel], pd.DataFrame]
) -> None:
    panel = ohlcv_panel(seed=22, gaps=True, mask=True)
    position = 150
    original, perturbed = (
        execute(feature, panel),
        execute(feature, _perturb_after(panel, position, 3)),
    )
    assert_frames_close(perturbed.iloc[: position + 1], original.iloc[: position + 1])
    assert not perturbed.iloc[position + 1 :].equals(original.iloc[position + 1 :])


def test_excursion_uses_the_low_of_t_and_the_anchor_of_t_minus_one() -> None:
    panel = ohlcv_panel(seed=23)
    low = panel.field("low").copy()
    low.iloc[150] *= 0.9  # a deeper low on session 150 only
    deeper = Panel({**{name: panel.field(name) for name in panel.fields}, "low": low})

    before, after = evaluate(EXCURSION, panel), evaluate(EXCURSION, deeper)
    changed = ~np.isclose(before.to_numpy(), after.to_numpy(), equal_nan=True)
    assert changed[150].all()
    assert not changed[:150].any() and not changed[151:].any()


# --- Parameters ---


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: price_anchor(CLOSE, span=1), "span must be > 1"),
        (lambda: parkinson_ewma_volatility(HIGH, LOW, decay=1.0), "decay must be < 1"),
        (lambda: price_anchor("close", span=2), r"close must be a Feature"),
        (lambda: parkinson_term(HIGH, "low"), r"low must be a Feature"),
        (lambda: low_excursion(LOW, "anchor"), r"anchor must be a Feature"),
        (lambda: low_excursion_z(EXCURSION, None), r"volatility must be a Feature"),
    ],
)
def test_invalid_arguments(build: Callable[[], Feature], message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        build()
