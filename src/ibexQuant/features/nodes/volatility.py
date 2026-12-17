# ibexQuant\src\ibexQuant\features\nodes\volatility.py

"""
Volatility nodes.

Provides :class:`HistoricalVolatility` and :class:`EwmaVolatility`, bound to
:func:`~ibexQuant.features.kernels.volatility.historical_volatility` and
:func:`~ibexQuant.features.kernels.volatility.ewma_volatility` and their
states.

Contract
--------
- ``HistoricalVolatility`` computes exactly what ``RollingStd`` does, under
  the domain name; it is a distinct node, with its own key, as the kernel is
  a distinct entry point.
- ``EwmaVolatility`` is RiskMetrics: zero mean, starting from the first
  squared input (ADR 0008, D1.8). It takes any series of returns, including
  a range-based term such as Parkinson's (S002, F1). Use
  ``EwmaVolatility.from_decay(source, 0.94)`` for the daily RiskMetrics
  value; 0.94 is a decay, not an alpha (D1.7).
- Scale (0005, D0.3a): invariant over returns.
- Timing: the value at *t* includes the input of *t* (see the kernels).

What does not belong here
-------------------------
The estimators — see :mod:`ibexQuant.features.kernels.volatility`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ibexQuant.features.kernels import (
    EwmaVolatilityState,
    HistoricalVolatilityState,
    ewma_volatility,
    historical_volatility,
)
from ibexQuant.features.nodes._exponential import ExponentialFeature
from ibexQuant.features.nodes.rolling import RollingStd

if TYPE_CHECKING:
    import pandas as pd

    from ibexQuant.features.kernels.state import IncrementalState


@dataclass(frozen=True, eq=False)
class HistoricalVolatility(RollingStd):
    """
    Close-to-close volatility: standard deviation of the last *window* returns.

    Parameters
    ----------
    source : Feature
        Returns, typically ``LogReturn(Field("close"))``.
    window : int
        Returns per window, at least ``ddof + 1``.
    ddof : int, default 1
        Delta degrees of freedom.
    """

    # --- Feature contract ---

    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply ``historical_volatility``."""
        return historical_volatility(values, self.window, self.ddof)

    def make_state(self) -> IncrementalState:
        """Return a new ``HistoricalVolatilityState``."""
        return HistoricalVolatilityState(self.window, self.ddof)


@dataclass(frozen=True, eq=False)
class EwmaVolatility(ExponentialFeature):
    """
    RiskMetrics volatility, ``sigma2_t = (1 - alpha) * sigma2_{t-1} + alpha * r_t ** 2``.

    Parameters
    ----------
    source : Feature
        Returns, or any zero-mean series whose square measures variance.
    alpha : float
        Smoothing factor in ``(0, 1)``. Prefer ``from_decay``.
    tolerance : float, default ``DEFAULT_EXPONENTIAL_TOLERANCE``
        Maximum weight of the starting point at the first value.
    """

    # --- Feature contract ---

    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply ``ewma_volatility``."""
        return ewma_volatility(values, self.alpha, self.tolerance)

    def make_state(self) -> IncrementalState:
        """Return a new ``EwmaVolatilityState``."""
        return EwmaVolatilityState(self.alpha, self.tolerance)
