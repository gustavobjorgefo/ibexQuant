# ibexQuant\scripts\check_features.py

"""
Manual walkthrough of the feature graph (ADR 0021) on real B3 data.

Not a test — a plain script for eyeballing the range-based compositions
(``price_anchor``, ``parkinson_ewma_volatility``, ``low_excursion``,
``low_excursion_z``) on a point-in-time universe from the local data root:

1. the graph: each feature's lookback and node tree;
2. values: warm-up and latest values, and the cross-section of the last
   session;
3. no look-ahead: values up to a date are unchanged when the panel ends there;
4. parity: ``evaluate_incremental`` against ``evaluate`` for the whole graph;
5. scale: each asset's prices multiplied by its own factor move the level
   and nothing else;
6. universe: time-series features run over each asset's whole history.

Run it by hand after touching ``ibexQuant.features``; nothing here is enforced
by CI. It needs a data root prepared by ``ibexquant`` (ADR 0016).

Parameters are common market values (EMA span 2, RiskMetrics decay 0.94); a
strategy's own parameters live in the research repository (ADR 0021, D2.16).

Usage
-----
python scripts/check_features.py
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Final

import numpy as np
import pandas as pd

from ibexQuant.data import B3Dataset
from ibexQuant.data.panel import Panel
from ibexQuant.features.core import Feature, evaluate, evaluate_incremental
from ibexQuant.features.nodes import (
    Field,
    low_excursion,
    low_excursion_z,
    parkinson_ewma_volatility,
    price_anchor,
)

UNIVERSE: Final[str] = "IBXX"
START: Final[str] = "2025-01-01"
END: Final[str] = "2025-12-31"
WARMUP: Final[int] = 150

SPAN: Final[float] = 2
DECAY: Final[float] = 0.94

PRICE_FIELDS: Final[tuple[str, ...]] = ("open", "high", "low", "close")
# Each asset gets its own factor, as a corporate event rescales one history.
SCALE_FACTOR_RANGE: Final[tuple[float, float]] = (0.2, 10.0)
SHOWN_ASSETS: Final[int] = 5
TAIL_ROWS: Final[int] = 3

type Labeler = Callable[[pd.DataFrame], pd.DataFrame]


# --- Features ---


def build_features() -> dict[str, Feature]:
    """Build the four compositions; names are labels for this script only (D2.15)."""
    close, high, low = Field("close"), Field("high"), Field("low")
    anchor = price_anchor(close, SPAN)
    volatility = parkinson_ewma_volatility(high, low, DECAY)
    excursion = low_excursion(low, anchor)
    return {
        "price_anchor": anchor,
        "parkinson_ewma_volatility": volatility,
        "low_excursion": excursion,
        "low_excursion_z": low_excursion_z(excursion, volatility),
    }


# --- Panel helpers ---


def truncate(panel: Panel, position: int) -> Panel:
    """Keep the bars up to and including *position*."""
    fields = {name: panel.field(name).iloc[: position + 1] for name in panel.fields}
    return Panel(fields, panel.universe_mask.iloc[: position + 1])


def rescale_prices(panel: Panel, factors: pd.Series) -> Panel:
    """Multiply each asset's price fields by its own factor."""
    fields = {
        name: panel.field(name).mul(factors, axis=1) if name in PRICE_FIELDS else panel.field(name)
        for name in panel.fields
    }
    return Panel(fields, panel.universe_mask)


def max_difference(first: pd.DataFrame, second: pd.DataFrame) -> float:
    """Largest absolute difference, requiring NaN in the same cells."""
    if not first.isna().equals(second.isna()):
        return float("inf")
    difference = (first - second).abs().to_numpy()
    return float(np.nanmax(difference)) if np.isfinite(difference).any() else 0.0


# --- Display helpers ---


def section(title: str) -> None:
    """Print a section header."""
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def warm_up(frame: pd.DataFrame) -> str:
    """Leading NaN per asset, as min / median / max across assets."""
    leading = frame.notna().cummax().eq(False).sum()
    return f"min {leading.min()}, median {int(leading.median())}, max {leading.max()}"


# --- Walkthrough ---


def show_graph(features: dict[str, Feature]) -> None:
    """Section 1: lookback and node tree."""
    section("1. The graph (ADR 0021, D2.1, D2.18)")
    for name, feature in features.items():
        print(f"{name:<28} lookback {feature.lookback:>4}")
    print(f"\nlow_excursion_z, as written by the compositions:\n{features['low_excursion_z']!r}")


def show_values(
    features: dict[str, Feature], values: dict[str, pd.DataFrame], panel: Panel, label: Labeler
) -> None:
    """Section 2: warm-up, latest rows and the last cross-section."""
    section("2. Values")
    last_members = panel.universe_mask.iloc[-1]
    shown = list(last_members[last_members].index[:SHOWN_ASSETS])
    for name, feature in features.items():
        frame = values[name]
        print(f"\n--- {name} (lookback {feature.lookback}) ---")
        print(f"leading NaN (warm-up): {warm_up(frame)}")
        print(label(frame[shown]).tail(TAIL_ROWS).round(4).to_string())
        cross_section = frame.iloc[-1][last_members].dropna()
        quantiles = cross_section.quantile([0.05, 0.5, 0.95]).round(4).to_dict()
        print(f"last session, {len(cross_section)} members: quantiles {quantiles}")


def check_no_look_ahead(features: dict[str, Feature], panel: Panel) -> None:
    """Section 3: the value at t ignores later bars."""
    section("3. No look-ahead (ADR 0021, D2.10, test 2)")
    position = len(panel.index) // 2
    cut = truncate(panel, position)
    print(
        f"panel cut at {panel.index[position].date()} ({position + 1} of {len(panel.index)} bars)"
    )
    for name, feature in features.items():
        full_row = evaluate(feature, panel).iloc[[position]]
        cut_row = evaluate(feature, cut).iloc[[position]]
        print(f"{name:<28} max |full - cut| at the cut = {max_difference(full_row, cut_row):.1e}")


def check_parity(features: dict[str, Feature], panel: Panel) -> None:
    """Section 4: incremental against batch, for the whole graph."""
    section("4. Parity (ADR 0021, D2.10, test 3)")
    for name, feature in features.items():
        started = time.perf_counter()
        incremental = evaluate_incremental(feature, panel)
        elapsed = time.perf_counter() - started
        difference = max_difference(incremental, evaluate(feature, panel))
        print(f"{name:<28} max |incremental - batch| = {difference:.1e}   ({elapsed:.1f} s)")


def check_scale(
    features: dict[str, Feature], values: dict[str, pd.DataFrame], panel: Panel
) -> None:
    """Section 5: a level scales with its asset's factor, an invariant does not move."""
    low, high = SCALE_FACTOR_RANGE
    section(f"5. Scale (ADR 0021, D2.10 test 4): one factor per asset in [{low}, {high}]")
    columns = panel.field("close").columns
    factors = pd.Series(np.geomspace(low, high, len(columns)), index=columns)
    rescaled = rescale_prices(panel, factors)
    for name, feature in features.items():
        result = evaluate(feature, rescaled)
        as_level = max_difference(result.div(factors, axis=1), values[name])
        as_invariant = max_difference(result, values[name])
        print(
            f"{name:<28} max |rescaled / factor - original| = {as_level:.1e}   "
            f"max |rescaled - original| = {as_invariant:.1e}"
        )
    print("price_anchor is a level (first column ~0); the other three are invariant (second ~0).")


def show_universe(values: dict[str, pd.DataFrame], panel: Panel) -> None:
    """Section 6: features exist outside the mask; consumers apply it."""
    section("6. Universe (ADR 0021, D2.8)")
    excursion_z = values["low_excursion_z"]
    mask = panel.universe_mask
    valid = excursion_z.notna()
    members = int(mask.iloc[-1].sum())
    print(f"assets in the panel: {mask.shape[1]}, members on the last session: {members}")
    print(f"valid low_excursion_z cells inside the mask:  {int((valid & mask).to_numpy().sum())}")
    print(f"valid low_excursion_z cells outside the mask: {int((valid & ~mask).to_numpy().sum())}")
    print(
        "Time-series features run over each asset's whole history, so an asset enters the "
        "universe warmed up; the strategy applies the mask."
    )


def run(panel: Panel, label: Labeler) -> None:
    """Run every section on *panel*; *label* renames security ids for display."""
    features = build_features()
    values = {name: evaluate(feature, panel) for name, feature in features.items()}
    show_graph(features)
    show_values(features, values, panel, label)
    check_no_look_ahead(features, panel)
    check_parity(features, panel)
    check_scale(features, values, panel)
    show_universe(values, panel)


def main() -> None:
    """Load the panel from the data root and run the walkthrough."""
    dataset = B3Dataset.open()
    panel = dataset.panel(UNIVERSE, START, END, warmup=WARMUP)
    print(panel)
    run(panel, dataset.label)


if __name__ == "__main__":
    main()
