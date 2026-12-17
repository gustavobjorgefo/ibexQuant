# ibexQuant\tests\features\nodes\test_arithmetic.py

"""Tests for the element-wise nodes and the operators (ADR 0021, D2.12, D2.13)."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from support.feature_panels import ohlcv_panel

from ibexQuant.features.core import Feature, evaluate, evaluate_incremental
from ibexQuant.features.nodes import (
    Add,
    Div,
    Field,
    Lag,
    Log,
    LogReturn,
    Mul,
    Neg,
    Sma,
    Sub,
)

CLOSE = Field("close")
OPEN = Field("open")
HIGH = Field("high")
LOW = Field("low")

type Executor = Callable[[Feature, object], pd.DataFrame]

EXECUTORS = pytest.mark.parametrize(
    "execute", [evaluate, evaluate_incremental], ids=["batch", "incremental"]
)


# --- Operators build nodes (D2.12) ---


@pytest.mark.parametrize(
    ("written", "explicit"),
    [
        (CLOSE + OPEN, Add(CLOSE, OPEN)),
        (CLOSE - OPEN, Sub(CLOSE, OPEN)),
        (CLOSE * OPEN, Mul(CLOSE, OPEN)),
        (CLOSE / OPEN, Div(CLOSE, OPEN)),
        (CLOSE + 1, Add(CLOSE, 1.0)),
        (1 + CLOSE, Add(1.0, CLOSE)),
        (CLOSE - 1, Sub(CLOSE, 1.0)),
        (1 - CLOSE, Sub(1.0, CLOSE)),
        (2 * CLOSE, Mul(2.0, CLOSE)),
        (CLOSE * 2, Mul(CLOSE, 2.0)),
        (CLOSE / 2, Div(CLOSE, 2.0)),
        (2 / CLOSE, Div(2.0, CLOSE)),
        (-CLOSE, Neg(CLOSE)),
    ],
    ids=repr,
)
def test_operator_builds_the_explicit_node(written: Feature, explicit: Feature) -> None:
    assert written == explicit
    assert type(written) is type(explicit)


def test_literal_position_is_part_of_the_key() -> None:
    assert CLOSE / 2 != 2 / CLOSE
    assert (CLOSE / 2).parameters == (None, 2.0)
    assert (2 / CLOSE).parameters == (2.0, None)


def test_literals_are_normalized_to_float() -> None:
    node = CLOSE * np.int64(2)
    assert node == CLOSE * 2.0
    assert type(node.parameters[1]) is float


def test_literal_operands_are_not_inputs() -> None:
    assert (2 / CLOSE).inputs == (CLOSE,)
    assert (CLOSE / OPEN).inputs == (CLOSE, OPEN)


def test_composition_propagates_lookback() -> None:
    assert (CLOSE / Sma(CLOSE, 20)).lookback == 19
    assert (LOW / Lag(Sma(CLOSE, 3), 1)).lookback == 3


def test_repr_shows_the_explicit_tree() -> None:
    assert repr(CLOSE / 2) == "Div(left=Field(name='close'), right=2.0)"


@pytest.mark.parametrize("other", ["close", True, None, [1.0]], ids=repr)
@pytest.mark.parametrize(
    "apply", [operator.add, operator.sub, operator.mul, operator.truediv], ids=lambda f: f.__name__
)
def test_operators_reject_other_types(
    apply: Callable[[object, object], object], other: object
) -> None:
    with pytest.raises(TypeError):
        apply(CLOSE, other)
    with pytest.raises(TypeError):
        apply(other, CLOSE)


def test_comparisons_are_identity_not_nodes() -> None:
    assert (CLOSE == OPEN) is False
    with pytest.raises(TypeError):
        CLOSE < OPEN  # type: ignore[operator]  # noqa: B015


# --- Construction (D2.4, D2.13) ---


def test_at_least_one_operand_is_a_feature() -> None:
    with pytest.raises(TypeError, match="needs at least one Feature operand"):
        Add(1.0, 2.0)


def test_operand_must_be_a_feature_or_a_number() -> None:
    with pytest.raises(TypeError, match="right must be a Feature or a real number"):
        Mul(CLOSE, "close")  # type: ignore[arg-type]


def test_literal_must_be_finite() -> None:
    with pytest.raises(ValueError, match="right must be finite"):
        CLOSE * math.inf


def test_literal_zero_divisor_fails_at_construction() -> None:
    with pytest.raises(ValueError, match="literal zero"):
        CLOSE / 0


@pytest.mark.parametrize("build", [Neg, Log], ids=["Neg", "Log"])
def test_unary_source_is_checked(build: Callable[[object], Feature]) -> None:
    with pytest.raises(TypeError, match=r"Field\('close'\)"):
        build("close")


# --- Values ---


@pytest.mark.parametrize(
    ("feature", "expected"),
    [
        (CLOSE + OPEN, lambda c, o: c + o),
        (CLOSE - 1, lambda c, o: c - 1.0),
        (2 * CLOSE, lambda c, o: 2.0 * c),
        (CLOSE / OPEN, lambda c, o: c / o),
        (2 / CLOSE, lambda c, o: 2.0 / c),
        (-CLOSE, lambda c, o: -c),
        (Log(CLOSE / OPEN), lambda c, o: np.log(c / o)),
    ],
    ids=lambda value: repr(value) if isinstance(value, Feature) else "",
)
def test_values(
    feature: Feature, expected: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]
) -> None:
    panel = ohlcv_panel(seed=8, gaps=True)
    reference = expected(panel.field("close"), panel.field("open"))
    pd.testing.assert_frame_equal(evaluate(feature, panel), reference)


def test_parkinson_term() -> None:
    panel = ohlcv_panel(seed=9)
    term = Log(HIGH / LOW) / (2 * math.sqrt(math.log(2)))
    expected = np.log(panel.field("high") / panel.field("low")) / (2 * math.sqrt(math.log(2)))
    pd.testing.assert_frame_equal(evaluate(term, panel), expected)


# --- Undefined cases (D2.13) ---


@EXECUTORS
def test_division_by_zero_is_nan(execute: Executor) -> None:
    zero = CLOSE - CLOSE
    for feature in (CLOSE / zero, zero / zero, 2 / zero):
        result = execute(feature, ohlcv_panel(seed=10, gaps=True))
        values = result.to_numpy()
        assert not np.isinf(values).any()
        assert np.isnan(values).all()


@EXECUTORS
def test_log_of_non_positive_values_raises(execute: Executor) -> None:
    with pytest.raises(ValueError, match=r"non-positive values in \['COMPLETE'"):
        execute(Log(LogReturn(CLOSE)), ohlcv_panel(seed=11))


@EXECUTORS
def test_log_keeps_missing_values(execute: Executor) -> None:
    panel = ohlcv_panel(seed=12, gaps=True)
    result = execute(Log(CLOSE), panel)
    assert result.isna().equals(panel.field("close").isna())
