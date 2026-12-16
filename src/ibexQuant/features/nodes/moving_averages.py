# ibexQuant\src\ibexQuant\features\nodes\moving_averages.py

"""
Moving average nodes.

Provides :class:`Sma` and :class:`Ema`, bound to
:func:`~ibexQuant.features.kernels.moving_averages.sma` and
:func:`~ibexQuant.features.kernels.moving_averages.ema` and their states.

Contract
--------
- ``Sma``: own lookback ``window - 1``, ``window >= 1``.
- ``Ema``: one canonical ``alpha`` with ``from_span``, ``from_halflife`` and
  ``from_decay`` (ADR 0021, D2.14); own lookback
  ``exponential_lookback(alpha, tolerance)``.
- Scale (0005, D0.3a): both scale with their input. An average of prices is
  a level, admitted only under 0021, D2.17 (S002's anchor is
  ``Ema.from_span(close, 2)``); a ratio such as ``close / Sma(close, 20)``
  is invariant.

What does not belong here
-------------------------
The averages themselves — see
:mod:`ibexQuant.features.kernels.moving_averages`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ibexQuant._validation import require_integer
from ibexQuant.features.core.feature import Feature, TimeSeriesFeature
from ibexQuant.features.kernels import EmaState, SmaState, ema, sma
from ibexQuant.features.nodes._exponential import ExponentialFeature

if TYPE_CHECKING:
    import pandas as pd

    from ibexQuant.features.kernels.state import IncrementalState


@dataclass(frozen=True, eq=False)
class Sma(TimeSeriesFeature):
    """
    Simple moving average of the last *window* observations.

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
        """Apply ``sma``."""
        return sma(values, self.window)

    def make_state(self) -> IncrementalState:
        """Return a new ``SmaState``."""
        return SmaState(self.window)


@dataclass(frozen=True, eq=False)
class Ema(ExponentialFeature):
    """
    Exponential moving average, ``ema_t = (1 - alpha) * ema_{t-1} + alpha * x_t``.

    Prefer the named constructors to a raw ``alpha``::

        Ema.from_span(close, 2)  # alpha = 2 / 3
        Ema.from_halflife(close, 10)

    Parameters
    ----------
    source : Feature
        Input values.
    alpha : float
        Smoothing factor in ``(0, 1)``.
    tolerance : float, default ``DEFAULT_EXPONENTIAL_TOLERANCE``
        Maximum weight of the starting point at the first value.
    """

    # --- Feature contract ---

    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply ``ema``."""
        return ema(values, self.alpha, self.tolerance)

    def make_state(self) -> IncrementalState:
        """Return a new ``EmaState``."""
        return EmaState(self.alpha, self.tolerance)
