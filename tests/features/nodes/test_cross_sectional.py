# ibexQuant\tests\features\nodes\test_cross_sectional.py

"""Tests for the cross-sectional nodes and the universe mask (ADR 0021, D2.5, D2.8)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from support.feature_panels import assert_frames_close, ohlcv_panel

from ibexQuant.data.panel import Panel
from ibexQuant.features.core import Feature, evaluate, evaluate_incremental
from ibexQuant.features.kernels import cs_rank, cs_zscore
from ibexQuant.features.nodes import CsRank, CsZScore, Field, LogReturn, RollingSum

CLOSE = Field("close")
MOMENTUM = RollingSum(LogReturn(CLOSE), 20)

type Executor = Callable[[Feature, Panel], pd.DataFrame]

EXECUTORS = pytest.mark.parametrize(
    "execute", [evaluate, evaluate_incremental], ids=["batch", "incremental"]
)


def test_nodes_apply_their_kernels_with_the_panel_mask() -> None:
    panel = ohlcv_panel(seed=13, gaps=True, mask=True)
    close, mask = panel.field("close"), panel.universe_mask
    pd.testing.assert_frame_equal(evaluate(CsRank(CLOSE), panel), cs_rank(close, mask))
    pd.testing.assert_frame_equal(
        evaluate(CsZScore(CLOSE, ddof=0), panel), cs_zscore(close, mask, 0)
    )


def test_lookback_is_the_input_lookback() -> None:
    assert CsRank(CLOSE).lookback == 0
    assert CsRank(MOMENTUM).lookback == MOMENTUM.lookback == 20


@EXECUTORS
def test_masked_asset_is_excluded_and_missing(execute: Executor) -> None:
    panel = ohlcv_panel(seed=14, mask=True)
    ranks = execute(CsRank(CLOSE), panel)

    rows = slice(60, 90)  # COMPLETE is outside the universe here
    assert ranks.iloc[rows]["COMPLETE"].isna().all()
    others = panel.field("close").iloc[rows].drop(columns="COMPLETE")
    assert_frames_close(ranks.iloc[rows].drop(columns="COMPLETE"), cs_rank(others))


@EXECUTORS
def test_ranks_span_zero_to_one_whatever_the_universe_size(execute: Executor) -> None:
    ranks = execute(CsRank(CLOSE), ohlcv_panel(seed=15, mask=True))
    row_min, row_max = ranks.min(axis=1), ranks.max(axis=1)
    assert (row_min == 0.0).all() and (row_max == 1.0).all()


@EXECUTORS
def test_universe_of_one_asset_is_nan(execute: Executor) -> None:
    panel = ohlcv_panel(seed=16)
    alone = np.zeros(panel.shape, dtype=bool)
    alone[:, 0] = True
    mask = pd.DataFrame(alone, index=panel.index, columns=panel.universe_mask.columns)
    assert execute(CsZScore(CLOSE), panel.with_universe_mask(mask)).isna().all().all()


def test_another_universe_is_another_panel() -> None:
    panel = ohlcv_panel(seed=17)
    narrower = panel.universe_mask.copy()
    narrower["SUSPENDED"] = False
    full, narrow = (
        evaluate(CsRank(CLOSE), panel),
        evaluate(CsRank(CLOSE), panel.with_universe_mask(narrower)),
    )
    assert narrow["SUSPENDED"].isna().all()
    assert not full.equals(narrow)


def test_ddof_is_validated_normalized_and_keyed() -> None:
    assert CsZScore(CLOSE, ddof=np.int64(0)) == CsZScore(CLOSE, ddof=0)
    assert CsZScore(CLOSE) != CsZScore(CLOSE, ddof=0)
    with pytest.raises(ValueError, match="ddof must be >= 0"):
        CsZScore(CLOSE, ddof=-1)


def test_source_must_be_a_feature() -> None:
    with pytest.raises(TypeError, match=r"Field\('close'\)"):
        CsRank("close")  # type: ignore[arg-type]
