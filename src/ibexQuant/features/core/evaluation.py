# ibexQuant\src\ibexQuant\features\core\evaluation.py

"""
Execution of a feature graph over a panel, in batch and bar by bar.

Responsibilities
----------------
- :func:`evaluate`: compute a feature over a whole panel with the batch
  kernels, each node once.
- :func:`evaluate_incremental`: replay the panel bar by bar through the
  incremental states. It is the reference implementation of the
  incremental mode: parity tests, checks on real data and the Phase 7
  engine are measured against it (ADR 0021, D2.7).

Contract
--------
- Nodes run in dependency order. A node shared inside one graph (equal
  keys) runs once per call; nothing is kept between calls.
- Cross-sectional nodes receive ``panel.universe_mask``; no other kind
  sees the mask (D2.8).
- In incremental mode, all assets of a timestamp are processed together;
  time-series nodes update one state per asset and the other kinds apply
  their ``compute`` to the bar's row.
- Every node output must keep the panel's index and symbols; a node that
  breaks this raises instead of misaligning silently.

What does not belong here
-------------------------
- Caching across calls, naming and the model matrix — the ``FeatureSet``
  of Phase 3.
- Live execution — the streaming engine of Phase 7. ``evaluate_incremental``
  is deliberately slow and simple.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ibexQuant.data.panel import SYMBOL_LEVEL, Panel
from ibexQuant.features.core.feature import (
    CrossSectionalFeature,
    ElementwiseFeature,
    Feature,
    SourceFeature,
    TimeSeriesFeature,
    require_feature,
)
from ibexQuant.features.kernels.state import IncrementalState

# --- Public API ---


def evaluate(feature: Feature, panel: Panel) -> pd.DataFrame:
    """
    Compute *feature* over the whole panel with the batch kernels.

    Parameters
    ----------
    feature : Feature
        The node to compute; its inputs are computed first.
    panel : Panel
        The data, with its universe mask.

    Returns
    -------
    pd.DataFrame
        Timestamp x symbol, aligned with the panel.

    Raises
    ------
    TypeError
        If *feature* is not a :class:`Feature` or *panel* not a
        :class:`Panel`, or a node returns something other than a DataFrame.
    KeyError
        If a ``Field`` names a field the panel does not have.
    ValueError
        If a node returns a DataFrame not aligned with the panel.
    """
    feature = require_feature("feature", feature)
    _require_panel(panel)

    results: dict[Feature, pd.DataFrame] = {}
    for node in _dependency_order(feature):
        values = [results[source] for source in node.inputs]
        result = _compute_batch(node, values, panel)
        results[node] = _require_aligned(node, result, panel.index, panel.symbols)
    return results[feature]


def evaluate_incremental(feature: Feature, panel: Panel) -> pd.DataFrame:
    """
    Compute *feature* bar by bar, as live execution would.

    Time-series nodes are fed one observation per asset through fresh
    incremental states; source, element-wise and cross-sectional nodes
    receive the current bar's row only. No node ever sees a later bar.

    Parameters
    ----------
    feature : Feature
        The node to compute.
    panel : Panel
        The data, replayed in index order.

    Returns
    -------
    pd.DataFrame
        Timestamp x symbol, aligned with the panel. Equal to
        :func:`evaluate` within the numerical tolerance of ADR 0008.

    Raises
    ------
    TypeError, KeyError, ValueError
        As :func:`evaluate`.
    """
    feature = require_feature("feature", feature)
    _require_panel(panel)

    order = _dependency_order(feature)
    symbols = pd.Index(panel.symbols, name=SYMBOL_LEVEL)
    fields: dict[Feature, np.ndarray] = {
        node: node.read(panel).to_numpy() for node in order if isinstance(node, SourceFeature)
    }
    states: dict[Feature, tuple[IncrementalState, ...]] = {
        node: tuple(node.make_state() for _ in symbols)
        for node in order
        if isinstance(node, TimeSeriesFeature)
    }
    mask = panel.universe_mask.to_numpy()

    output = np.full(panel.shape, np.nan)
    for position in range(len(panel.index)):
        bar_index = panel.index[position : position + 1]
        bar: dict[Feature, np.ndarray] = {}
        for node in order:
            if isinstance(node, SourceFeature):
                bar[node] = fields[node][position]
            elif isinstance(node, TimeSeriesFeature):
                observations = bar[node.source]
                bar[node] = np.array(
                    [
                        state.update(float(value))
                        for state, value in zip(states[node], observations, strict=True)
                    ]
                )
            else:
                frames = [_row_frame(bar[source], bar_index, symbols) for source in node.inputs]
                mask_row = _row_frame(mask[position], bar_index, symbols)
                result = _compute_row(node, frames, mask_row)
                bar[node] = _require_aligned(node, result, bar_index, panel.symbols).to_numpy()[0]
        output[position] = bar[feature]

    return pd.DataFrame(output, index=panel.index, columns=symbols)


# --- Graph traversal ---


def _dependency_order(feature: Feature) -> list[Feature]:
    """
    List the distinct nodes of the graph, every node after its inputs.

    Depth-first post-order, inputs visited in their declared order, so the
    order is deterministic. Nodes are distinct by key, so a node shared by
    several branches appears once. The graph is acyclic by construction
    (D2.2), so no cycle check is needed.
    """
    order: list[Feature] = []
    visited: set[Feature] = set()
    stack: list[tuple[Feature, bool]] = [(feature, False)]
    while stack:
        node, inputs_done = stack.pop()
        if inputs_done:
            order.append(node)
            continue
        if node in visited:
            continue
        visited.add(node)
        stack.append((node, True))
        stack.extend((source, False) for source in reversed(node.inputs))
    return order


# --- Node execution ---


def _compute_batch(node: Feature, values: list[pd.DataFrame], panel: Panel) -> object:
    """Run one node in batch mode, dispatching on its kind."""
    if isinstance(node, SourceFeature):
        return node.read(panel)
    if isinstance(node, TimeSeriesFeature):
        return node.compute(values[0])
    if isinstance(node, CrossSectionalFeature):
        return node.compute(values[0], panel.universe_mask)
    if isinstance(node, ElementwiseFeature):
        return node.compute(*values)
    raise TypeError(_unknown_kind(node))


def _compute_row(node: Feature, values: list[pd.DataFrame], mask_row: pd.DataFrame) -> object:
    """Run one stateless node on a single bar."""
    if isinstance(node, CrossSectionalFeature):
        return node.compute(values[0], mask_row)
    if isinstance(node, ElementwiseFeature):
        return node.compute(*values)
    raise TypeError(_unknown_kind(node))


def _unknown_kind(node: Feature) -> str:
    return (
        f"{type(node).__name__} must subclass one of SourceFeature, ElementwiseFeature, "
        "TimeSeriesFeature or CrossSectionalFeature, not Feature directly."
    )


def _row_frame(values: np.ndarray, bar_index: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    """Wrap one bar's values as a one-row DataFrame."""
    return pd.DataFrame(values[np.newaxis, :], index=bar_index, columns=symbols)


# --- Validation ---


def _require_panel(panel: object) -> None:
    if not isinstance(panel, Panel):
        raise TypeError(f"panel must be a Panel, got {type(panel)!r}.")


def _require_aligned(
    node: Feature,
    result: object,
    index: pd.DatetimeIndex,
    symbols: tuple[str, ...],
) -> pd.DataFrame:
    """Require a node's output to keep the expected index and symbols."""
    if not isinstance(result, pd.DataFrame):
        raise TypeError(f"{node!r} returned {type(result)!r} instead of a pd.DataFrame.")
    if not result.index.equals(index) or tuple(result.columns) != symbols:
        raise ValueError(f"{node!r} returned a DataFrame not aligned with the panel.")
    return result
