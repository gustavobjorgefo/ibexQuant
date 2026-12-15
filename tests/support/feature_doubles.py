# ibexQuant\tests\support\feature_doubles.py

"""
Minimal nodes of each kind, for testing the contract and the evaluator.

They stand in for the concrete nodes, so the core is tested on its own.
Defined outside ``ibexQuant``, they are ignored by the registry check of the
contract battery.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ibexQuant._validation import require_integer
from ibexQuant.features.core.feature import (
    CrossSectionalFeature,
    ElementwiseFeature,
    Feature,
    TimeSeriesFeature,
    require_feature,
)
from ibexQuant.features.kernels import RollingSumState, cs_rank, rolling_sum
from ibexQuant.features.kernels.state import IncrementalState

# Every ``Counted.compute`` call appends here; tests clear it first.
COMPUTE_CALLS: list[str] = []


@dataclass(frozen=True, eq=False)
class Summed(TimeSeriesFeature):
    """Rolling sum: a time-series node with a validated parameter."""

    source: Feature
    window: int

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "window", require_integer("window", self.window, minimum=1))

    @property
    def own_lookback(self) -> int:
        return self.window - 1

    @property
    def parameters(self) -> tuple[object, ...]:
        return (self.window,)

    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        return rolling_sum(values, self.window)

    def make_state(self) -> IncrementalState:
        return RollingSumState(self.window)


@dataclass(frozen=True, eq=False)
class Ranked(CrossSectionalFeature):
    """Cross-sectional rank."""

    source: Feature

    @property
    def parameters(self) -> tuple[object, ...]:
        return ()

    def compute(self, values: pd.DataFrame, universe_mask: pd.DataFrame) -> pd.DataFrame:
        return cs_rank(values, universe_mask)


@dataclass(frozen=True, eq=False)
class Ratio(ElementwiseFeature):
    """Element-wise node with two inputs."""

    numerator: Feature
    denominator: Feature

    def __post_init__(self) -> None:
        require_feature("numerator", self.numerator)
        require_feature("denominator", self.denominator)

    @property
    def inputs(self) -> tuple[Feature, ...]:
        return (self.numerator, self.denominator)

    @property
    def parameters(self) -> tuple[object, ...]:
        return ()

    def compute(self, *values: pd.DataFrame) -> pd.DataFrame:
        numerator, denominator = values
        return numerator / denominator


@dataclass(frozen=True, eq=False)
class Counted(ElementwiseFeature):
    """Element-wise identity that records each batch or row computation."""

    source: Feature
    label: str = field(default="counted")

    @property
    def inputs(self) -> tuple[Feature, ...]:
        return (self.source,)

    @property
    def parameters(self) -> tuple[object, ...]:
        return (self.label,)

    def compute(self, *values: pd.DataFrame) -> pd.DataFrame:
        COMPUTE_CALLS.append(self.label)
        return values[0]


@dataclass(frozen=True, eq=False)
class Shifted(ElementwiseFeature):
    """Broken node: drops the last row, so its output is misaligned."""

    source: Feature

    @property
    def inputs(self) -> tuple[Feature, ...]:
        return (self.source,)

    @property
    def parameters(self) -> tuple[object, ...]:
        return ()

    def compute(self, *values: pd.DataFrame) -> pd.DataFrame:
        return values[0].iloc[:-1]


@dataclass(frozen=True, eq=False)
class Flattened(ElementwiseFeature):
    """Broken node: returns an array instead of a DataFrame."""

    source: Feature

    @property
    def inputs(self) -> tuple[Feature, ...]:
        return (self.source,)

    @property
    def parameters(self) -> tuple[object, ...]:
        return ()

    def compute(self, *values: pd.DataFrame) -> pd.DataFrame:
        return values[0].to_numpy()  # type: ignore[return-value]


@dataclass(frozen=True, eq=False)
class Kindless(Feature):
    """Broken node: subclasses ``Feature`` directly instead of a kind."""

    source: Feature

    @property
    def inputs(self) -> tuple[Feature, ...]:
        return (self.source,)

    @property
    def own_lookback(self) -> int:
        return 0

    @property
    def parameters(self) -> tuple[object, ...]:
        return ()
