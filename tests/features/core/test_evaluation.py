# ibexQuant\tests\features\core\test_evaluation.py

"""Tests for evaluate and evaluate_incremental (ADR 0021, D2.6–D2.8)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from support.feature_doubles import (
    COMPUTE_CALLS,
    Counted,
    Flattened,
    Kindless,
    Ranked,
    Ratio,
    Shifted,
    Summed,
)
from support.feature_panels import assert_frames_close, ohlcv_panel

from ibexQuant.data.panel import Panel
from ibexQuant.features.core import Feature, evaluate, evaluate_incremental
from ibexQuant.features.kernels import cs_rank, rolling_sum
from ibexQuant.features.nodes import Field

type Executor = Callable[[Feature, Panel], pd.DataFrame]

CLOSE = Field("close")
OPEN = Field("open")

EXECUTORS = pytest.mark.parametrize(
    "execute", [evaluate, evaluate_incremental], ids=["batch", "incremental"]
)


@pytest.fixture(autouse=True)
def _clear_compute_calls() -> None:
    COMPUTE_CALLS.clear()


# --- Batch ---


def test_field_reads_the_panel() -> None:
    panel = ohlcv_panel(gaps=True)
    pd.testing.assert_frame_equal(evaluate(CLOSE, panel), panel.field("close"))


def test_time_series_node_applies_its_kernel_to_its_input() -> None:
    panel = ohlcv_panel(gaps=True)
    expected = rolling_sum(rolling_sum(panel.field("close"), 3), 5)
    pd.testing.assert_frame_equal(evaluate(Summed(Summed(CLOSE, 3), 5), panel), expected)


def test_element_wise_node_receives_inputs_in_order() -> None:
    panel = ohlcv_panel()
    expected = panel.field("close") / panel.field("open")
    pd.testing.assert_frame_equal(evaluate(Ratio(CLOSE, OPEN), panel), expected)


def test_cross_sectional_node_receives_the_panel_mask() -> None:
    panel = ohlcv_panel(mask=True)
    result = evaluate(Ranked(CLOSE), panel)
    pd.testing.assert_frame_equal(result, cs_rank(panel.field("close"), panel.universe_mask))
    assert result.iloc[60:90, 0].isna().all()


def test_mask_never_reaches_time_series_nodes() -> None:
    masked, unmasked = ohlcv_panel(mask=True), ohlcv_panel(mask=False)
    node = Summed(CLOSE, 5)
    pd.testing.assert_frame_equal(evaluate(node, masked), evaluate(node, unmasked))


def test_shared_node_runs_once_per_call() -> None:
    panel = ohlcv_panel()
    shared = Counted(CLOSE)
    evaluate(Ratio(shared, Counted(Field("close"))), panel)
    assert COMPUTE_CALLS == ["counted"]


def test_nothing_is_kept_between_calls() -> None:
    panel = ohlcv_panel()
    evaluate(Counted(CLOSE), panel)
    evaluate(Counted(CLOSE), panel)
    assert COMPUTE_CALLS == ["counted", "counted"]


# --- Incremental (D2.6, D2.7) ---


@pytest.mark.parametrize(
    "feature",
    [
        CLOSE,
        Summed(Summed(CLOSE, 3), 5),
        Ratio(Summed(CLOSE, 4), OPEN),
        Ranked(Summed(CLOSE, 3)),
        Summed(Ranked(CLOSE), 4),
    ],
    ids=repr,
)
def test_incremental_matches_batch(feature: Feature) -> None:
    panel = ohlcv_panel(seed=7, gaps=True, mask=True)
    assert_frames_close(evaluate_incremental(feature, panel), evaluate(feature, panel))


def test_incremental_runs_stateless_nodes_once_per_bar() -> None:
    panel = ohlcv_panel()
    evaluate_incremental(Ratio(Counted(CLOSE), Counted(Field("close"))), panel)
    assert len(COMPUTE_CALLS) == panel.shape[0]


def test_incremental_output_is_aligned_with_the_panel() -> None:
    panel = ohlcv_panel()
    result = evaluate_incremental(Summed(CLOSE, 3), panel)
    assert result.index.equals(panel.index)
    assert result.columns.equals(panel.field("close").columns)
    assert result.dtypes.eq(np.dtype("float64")).all()


# --- Errors ---


@EXECUTORS
def test_column_name_is_rejected(execute: Executor) -> None:
    with pytest.raises(TypeError, match=r"Field\('close'\)"):
        execute("close", ohlcv_panel())  # type: ignore[arg-type]


@EXECUTORS
def test_panel_is_required(execute: Executor) -> None:
    with pytest.raises(TypeError, match="panel must be a Panel"):
        execute(CLOSE, ohlcv_panel().field("close"))  # type: ignore[arg-type]


@EXECUTORS
def test_unknown_field_raises_key_error(execute: Executor) -> None:
    with pytest.raises(KeyError, match="Unknown field 'vwap'"):
        execute(Field("vwap"), ohlcv_panel())


@EXECUTORS
def test_node_without_a_kind_is_rejected(execute: Executor) -> None:
    with pytest.raises(TypeError, match="must subclass one of"):
        execute(Kindless(CLOSE), ohlcv_panel())


@EXECUTORS
def test_misaligned_output_is_rejected(execute: Executor) -> None:
    with pytest.raises(ValueError, match="not aligned with the panel"):
        execute(Shifted(CLOSE), ohlcv_panel())


@EXECUTORS
def test_output_must_be_a_frame(execute: Executor) -> None:
    with pytest.raises(TypeError, match="instead of a pd.DataFrame"):
        execute(Flattened(CLOSE), ohlcv_panel())
