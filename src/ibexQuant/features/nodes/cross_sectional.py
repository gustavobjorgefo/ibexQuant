# ibexQuant\src\ibexQuant\features\nodes\cross_sectional.py

"""
Cross-sectional nodes.

Provides :class:`CsRank` and :class:`CsZScore`, bound to
:func:`~ibexQuant.features.kernels.cross_sectional.cs_rank` and
:func:`~ibexQuant.features.kernels.cross_sectional.cs_zscore`.

Contract
--------
- A value at *t* depends only on row *t*: own lookback 0, no incremental
  state. The incremental mode is the kernel applied to the bar's row
  (ADR 0008, amendment; ADR 0021, D2.5).
- The universe mask comes from the panel, passed by the evaluator; nodes
  have no mask parameter (D2.8). An asset outside the universe at *t* is
  excluded from that row's statistics and is ``NaN`` in the output, and so
  is an asset with a missing value. Rows with too few eligible assets, or
  with zero dispersion for the z-score, are ``NaN``.
- Scale (0005, D0.3a): invariant only over an input that is invariant per
  asset (returns, ratios, z-scores). A corporate event rescales one asset's
  adjusted history, so ranking or standardizing price levels across assets
  changes with it: ``CsRank(Field("close"))`` is forbidden on an adjusted
  panel (ADR 0021, amendment of 2026-12-17).

What does not belong here
-------------------------
Building the universe — DATA's (ADR 0015).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ibexQuant._validation import require_integer
from ibexQuant.features.core.feature import CrossSectionalFeature, Feature
from ibexQuant.features.kernels import cs_rank, cs_zscore

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True, eq=False)
class CsRank(CrossSectionalFeature):
    """
    Rank within the row, normalized to ``[0, 1]`` as ``(rank - 1) / (n - 1)``.

    The lowest eligible value is 0, the highest 1 and the median 0.5,
    whatever the size of the universe; ties take their average rank.

    Parameters
    ----------
    source : Feature
        Values to rank across assets.
    """

    source: Feature

    # --- Feature contract ---

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: Empty."""
        return ()

    def compute(self, values: pd.DataFrame, universe_mask: pd.DataFrame) -> pd.DataFrame:
        """Apply ``cs_rank`` with the panel's mask."""
        return cs_rank(values, universe_mask)


@dataclass(frozen=True, eq=False)
class CsZScore(CrossSectionalFeature):
    """
    Distance from the row mean, in row standard deviations.

    Parameters
    ----------
    source : Feature
        Values to standardize across assets.
    ddof : int, default 1
        Delta degrees of freedom of the row standard deviation.
    """

    source: Feature
    ddof: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "ddof", require_integer("ddof", self.ddof, minimum=0))

    # --- Feature contract ---

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: ``(ddof,)``."""
        return (self.ddof,)

    def compute(self, values: pd.DataFrame, universe_mask: pd.DataFrame) -> pd.DataFrame:
        """Apply ``cs_zscore`` with the panel's mask."""
        return cs_zscore(values, universe_mask, self.ddof)
