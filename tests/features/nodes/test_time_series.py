# ibexQuant\tests\features\nodes\test_time_series.py

"""Tests for the time-series nodes: kernel binding, parameters, constructors (ADR 0021)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from support.feature_panels import ohlcv_panel

from ibexQuant.features.core import Feature, evaluate
from ibexQuant.features.kernels import (
    alpha_from_decay,
    ema,
    ewma_volatility,
    exponential_lookback,
    historical_volatility,
    lag,
    log_returns,
    rolling_std,
    rolling_sum,
    rolling_zscore,
    simple_returns,
    sma,
)
from ibexQuant.features.nodes import (
    Ema,
    EwmaVolatility,
    Field,
    HistoricalVolatility,
    Lag,
    LogReturn,
    RollingStd,
    RollingSum,
    RollingZScore,
    SimpleReturn,
    Sma,
)

CLOSE = Field("close")
RETURNS = LogReturn(CLOSE)

type Kernel = Callable[[pd.DataFrame], pd.DataFrame]


# --- Each node is its kernel ---


@pytest.mark.parametrize(
    ("feature", "kernel"),
    [
        (SimpleReturn(CLOSE), simple_returns),
        (LogReturn(CLOSE), log_returns),
        (RollingSum(CLOSE, 7), lambda x: rolling_sum(x, 7)),
        (RollingStd(CLOSE, 7, ddof=0), lambda x: rolling_std(x, 7, 0)),
        (HistoricalVolatility(CLOSE, 7), lambda x: historical_volatility(x, 7)),
        (Sma(CLOSE, 7), lambda x: sma(x, 7)),
        (Ema(CLOSE, alpha=0.2, tolerance=1e-2), lambda x: ema(x, 0.2, 1e-2)),
        (EwmaVolatility(CLOSE, alpha=0.06), lambda x: ewma_volatility(x, 0.06)),
        (Lag(CLOSE, 3), lambda x: lag(x, 3)),
        (RollingZScore(CLOSE, 7, ddof=0), lambda x: rolling_zscore(x, 7, 0)),
    ],
    ids=lambda value: repr(value) if isinstance(value, Feature) else "",
)
def test_node_applies_its_kernel(feature: Feature, kernel: Kernel) -> None:
    panel = ohlcv_panel(seed=5, gaps=True)
    pd.testing.assert_frame_equal(evaluate(feature, panel), kernel(panel.field("close")))


# --- Lookback (D2.1) ---


@pytest.mark.parametrize(
    ("feature", "lookback"),
    [
        (SimpleReturn(CLOSE), 1),
        (RollingSum(RETURNS, 20), 20),
        (RollingStd(CLOSE, 10), 9),
        (Sma(CLOSE, 20), 19),
        (Lag(RETURNS, 5), 6),
        (RollingZScore(CLOSE, 20), 19),
        (Ema.from_span(CLOSE, 2), 7),
        (EwmaVolatility.from_decay(RETURNS, 0.94), 113),
    ],
    ids=repr,
)
def test_lookback(feature: Feature, lookback: int) -> None:
    assert feature.lookback == lookback


# --- Parameters (D2.3, D2.4) ---


def test_integer_parameters_are_normalized() -> None:
    node = RollingStd(CLOSE, np.int64(10), ddof=np.int32(0))
    assert (type(node.window), type(node.ddof)) == (int, int)
    assert node == RollingStd(CLOSE, 10, ddof=0)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: RollingSum(CLOSE, 0), "window must be >= 1"),
        (lambda: Sma(CLOSE, 0), "window must be >= 1"),
        (lambda: RollingStd(CLOSE, 1), "window must be >= 2"),
        (lambda: RollingStd(CLOSE, 3, ddof=-1), "ddof must be >= 0"),
        (lambda: RollingZScore(CLOSE, 1, ddof=0), "window must be >= 2"),
        (lambda: Lag(CLOSE, 0), "periods must be >= 1"),
        (lambda: Lag(CLOSE, 1.5), "periods must be an integer"),
    ],
)
def test_invalid_parameters_fail_at_construction(
    build: Callable[[], Feature], message: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        build()


def test_ddof_is_part_of_the_key() -> None:
    assert RollingStd(CLOSE, 10) != RollingStd(CLOSE, 10, ddof=0)


# --- Exponential parameterization (D2.14) ---


def test_every_form_of_one_smoothing_is_one_node() -> None:
    assert Ema.from_span(CLOSE, 2) == Ema(CLOSE, alpha=2 / 3)
    assert Ema.from_span(CLOSE, 2).alpha == 2 / 3


def test_decay_is_converted_to_alpha() -> None:
    node = EwmaVolatility.from_decay(RETURNS, 0.94)
    assert node.alpha == alpha_from_decay(0.94)
    assert node.alpha == pytest.approx(0.06)
    assert node == EwmaVolatility(RETURNS, alpha=1 - 0.94)


def test_halflife_weight_halves() -> None:
    node = Ema.from_halflife(CLOSE, 10)
    assert (1 - node.alpha) ** 10 == pytest.approx(0.5)


def test_constructors_return_the_calling_class() -> None:
    assert type(EwmaVolatility.from_span(RETURNS, 20)) is EwmaVolatility
    assert type(Ema.from_decay(CLOSE, 0.9)) is Ema


def test_tolerance_sets_the_lookback_and_the_key() -> None:
    loose, tight = Ema.from_span(CLOSE, 20), Ema.from_span(CLOSE, 20, tolerance=1e-4)
    assert loose != tight
    assert tight.lookback == exponential_lookback(2 / 21, 1e-4) > loose.lookback


def test_exponential_parameters_are_floats() -> None:
    node = Ema(CLOSE, alpha=np.float32(0.25), tolerance=np.float64(1e-3))
    assert (type(node.alpha), type(node.tolerance)) == (float, float)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: Ema(CLOSE, alpha=1.0), "alpha must be < 1"),
        (lambda: Ema(CLOSE, alpha=0.0), "alpha must be > 0"),
        (lambda: Ema(CLOSE, alpha=0.5, tolerance=1.0), "tolerance must be < 1"),
        (lambda: Ema.from_span(CLOSE, 0.5), "span must be > 1"),
        (lambda: EwmaVolatility.from_decay(RETURNS, 1.0), "decay must be < 1"),
        (lambda: Ema("close", alpha=0.5), r"Field\('close'\)"),
    ],
)
def test_invalid_exponential_parameters(build: Callable[[], Feature], message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        build()


def test_repr_shows_the_canonical_alpha() -> None:
    assert repr(Ema(CLOSE, alpha=0.5)) == (
        "Ema(source=Field(name='close'), alpha=0.5, tolerance=0.001)"
    )


# --- Domain names (D2.3) ---


def test_historical_volatility_is_rolling_std_under_its_own_name() -> None:
    panel = ohlcv_panel(seed=6)
    volatility, deviation = HistoricalVolatility(RETURNS, 20), RollingStd(RETURNS, 20)
    assert volatility != deviation
    pd.testing.assert_frame_equal(evaluate(volatility, panel), evaluate(deviation, panel))
