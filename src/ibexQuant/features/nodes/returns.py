# ibexQuant\src\ibexQuant\features\nodes\returns.py

"""
Return nodes.

Provides :class:`SimpleReturn` and :class:`LogReturn`, bound to
:func:`~ibexQuant.features.kernels.returns.simple_returns` and
:func:`~ibexQuant.features.kernels.returns.log_returns` and their states.

Contract
--------
- Own lookback 1: a return needs the previous observation, not the
  previous session (ADR 0008, D1.2).
- Scale invariant (0005, D0.3a): a ratio of two prices.
- Non-positive prices raise ``ValueError`` in both modes, as the kernels do.

What does not belong here
-------------------------
The arithmetic — see :mod:`ibexQuant.features.kernels.returns`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ibexQuant.features.core.feature import Feature, TimeSeriesFeature
from ibexQuant.features.kernels import (
    LogReturnState,
    SimpleReturnState,
    log_returns,
    simple_returns,
)

if TYPE_CHECKING:
    import pandas as pd

    from ibexQuant.features.kernels.state import IncrementalState


@dataclass(frozen=True, eq=False)
class SimpleReturn(TimeSeriesFeature):
    """
    Simple return over the previous observation, ``p_t / p_{t-1} - 1``.

    Parameters
    ----------
    source : Feature
        Prices, typically ``Field("close")``.
    """

    source: Feature

    # --- Feature contract ---

    @property
    def own_lookback(self) -> int:
        """int: 1, the previous observation."""
        return 1

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: Empty."""
        return ()

    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply ``simple_returns``."""
        return simple_returns(values)

    def make_state(self) -> IncrementalState:
        """Return a new ``SimpleReturnState``."""
        return SimpleReturnState()


@dataclass(frozen=True, eq=False)
class LogReturn(TimeSeriesFeature):
    """
    Log return over the previous observation, ``ln(p_t / p_{t-1})``.

    Parameters
    ----------
    source : Feature
        Prices, typically ``Field("close")``.
    """

    source: Feature

    # --- Feature contract ---

    @property
    def own_lookback(self) -> int:
        """int: 1, the previous observation."""
        return 1

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: Empty."""
        return ()

    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply ``log_returns``."""
        return log_returns(values)

    def make_state(self) -> IncrementalState:
        """Return a new ``LogReturnState``."""
        return LogReturnState()
