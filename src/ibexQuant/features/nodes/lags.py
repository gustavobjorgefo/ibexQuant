# ibexQuant\src\ibexQuant\features\nodes\lags.py

"""
Lag node.

Provides :class:`Lag`, bound to :func:`~ibexQuant.features.kernels.lags.lag`
and :class:`~ibexQuant.features.kernels.lags.LagState`.

Contract
--------
- ``Lag(source, k)`` is the value of *k* observations ago, not *k*
  sessions ago (ADR 0008, D1.2); own lookback *k*.
- It is how a composition uses yesterday's value of another node, as S002's
  ``low / Lag(anchor, 1)``; the lag propagates through the lookback
  (ADR 0021, D2.1).
- Scale (0005, D0.3a): as its input.

What does not belong here
-------------------------
Calendar lags ("a week ago") — a different node, not provided.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ibexQuant._validation import require_integer
from ibexQuant.features.core.feature import Feature, TimeSeriesFeature
from ibexQuant.features.kernels import LagState, lag

if TYPE_CHECKING:
    import pandas as pd

    from ibexQuant.features.kernels.state import IncrementalState


@dataclass(frozen=True, eq=False)
class Lag(TimeSeriesFeature):
    """
    Value of *periods* observations ago.

    Parameters
    ----------
    source : Feature
        Input values.
    periods : int
        Observations back, at least 1.
    """

    source: Feature
    periods: int

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "periods", require_integer("periods", self.periods, minimum=1))

    # --- Feature contract ---

    @property
    def own_lookback(self) -> int:
        """int: ``periods``."""
        return self.periods

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: ``(periods,)``."""
        return (self.periods,)

    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply ``lag``."""
        return lag(values, self.periods)

    def make_state(self) -> IncrementalState:
        """Return a new ``LagState``."""
        return LagState(self.periods)
