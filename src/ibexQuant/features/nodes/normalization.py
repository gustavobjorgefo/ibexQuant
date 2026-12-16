# ibexQuant\src\ibexQuant\features\nodes\normalization.py

"""
Rolling z-score node.

Provides :class:`RollingZScore`, bound to
:func:`~ibexQuant.features.kernels.normalization.rolling_zscore` and its
state.

Contract
--------
- The window ends at *t* and includes the current value, as in the kernel;
  own lookback ``window - 1``; ``window >= max(2, ddof + 1)``.
- A window with zero dispersion yields ``NaN``.
- Scale (0005, D0.3a): invariant, so valid directly over adjusted prices.

What does not belong here
-------------------------
The previous-window variant — a composition with ``Lag``, not a node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ibexQuant._validation import require_integer
from ibexQuant.features.core.feature import Feature, TimeSeriesFeature
from ibexQuant.features.kernels import RollingZScoreState, rolling_zscore

if TYPE_CHECKING:
    import pandas as pd

    from ibexQuant.features.kernels.state import IncrementalState


@dataclass(frozen=True, eq=False)
class RollingZScore(TimeSeriesFeature):
    """
    Z-score of the current value within its last *window* observations.

    Parameters
    ----------
    source : Feature
        Input values.
    window : int
        Observations per window, at least ``max(2, ddof + 1)``.
    ddof : int, default 1
        Delta degrees of freedom of the standard deviation.
    """

    source: Feature
    window: int
    ddof: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        ddof = require_integer("ddof", self.ddof, minimum=0)
        object.__setattr__(self, "ddof", ddof)
        object.__setattr__(
            self, "window", require_integer("window", self.window, minimum=max(2, ddof + 1))
        )

    # --- Feature contract ---

    @property
    def own_lookback(self) -> int:
        """int: ``window - 1``."""
        return self.window - 1

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: ``(window, ddof)``."""
        return (self.window, self.ddof)

    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply ``rolling_zscore``."""
        return rolling_zscore(values, self.window, self.ddof)

    def make_state(self) -> IncrementalState:
        """Return a new ``RollingZScoreState``."""
        return RollingZScoreState(self.window, self.ddof)
