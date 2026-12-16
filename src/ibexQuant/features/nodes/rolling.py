# ibexQuant\src\ibexQuant\features\nodes\rolling.py

"""
Fixed-window nodes: rolling sum and rolling standard deviation.

Provides :class:`RollingSum` and :class:`RollingStd`, bound to
:func:`~ibexQuant.features.kernels.rolling.rolling_sum` and
:func:`~ibexQuant.features.kernels.rolling.rolling_std` and their states.

Contract
--------
- The window counts observations (ADR 0008, D1.2); own lookback
  ``window - 1``.
- Parameters follow the kernels' rules: ``window >= 1`` for the sum,
  ``window >= ddof + 1`` and ``ddof >= 0`` for the standard deviation.
- Scale (0005, D0.3a): both scale with their input. Over returns they are
  invariant; over prices they are levels.

What does not belong here
-------------------------
The windows themselves — see :mod:`ibexQuant.features.kernels.rolling`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ibexQuant._validation import require_integer
from ibexQuant.features.core.feature import Feature, TimeSeriesFeature
from ibexQuant.features.kernels import RollingStdState, RollingSumState, rolling_std, rolling_sum

if TYPE_CHECKING:
    import pandas as pd

    from ibexQuant.features.kernels.state import IncrementalState


@dataclass(frozen=True, eq=False)
class RollingSum(TimeSeriesFeature):
    """
    Sum of the last *window* observations.

    Over log returns, it is the momentum of the window.

    Parameters
    ----------
    source : Feature
        Input values.
    window : int
        Observations per window, at least 1.
    """

    source: Feature
    window: int

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "window", require_integer("window", self.window, minimum=1))

    # --- Feature contract ---

    @property
    def own_lookback(self) -> int:
        """int: ``window - 1``."""
        return self.window - 1

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: ``(window,)``."""
        return (self.window,)

    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply ``rolling_sum``."""
        return rolling_sum(values, self.window)

    def make_state(self) -> IncrementalState:
        """Return a new ``RollingSumState``."""
        return RollingSumState(self.window)


@dataclass(frozen=True, eq=False)
class RollingStd(TimeSeriesFeature):
    """
    Standard deviation of the last *window* observations, around their mean.

    Parameters
    ----------
    source : Feature
        Input values.
    window : int
        Observations per window, at least ``ddof + 1``.
    ddof : int, default 1
        Delta degrees of freedom; 1 is the sample standard deviation.
    """

    source: Feature
    window: int
    ddof: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        ddof = require_integer("ddof", self.ddof, minimum=0)
        object.__setattr__(self, "ddof", ddof)
        object.__setattr__(
            self, "window", require_integer("window", self.window, minimum=ddof + 1)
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
        """Apply ``rolling_std``."""
        return rolling_std(values, self.window, self.ddof)

    def make_state(self) -> IncrementalState:
        """Return a new ``RollingStdState``."""
        return RollingStdState(self.window, self.ddof)
