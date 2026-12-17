# ibexQuant\src\ibexQuant\features\nodes\__init__.py

"""
Concrete feature nodes, one module per family, mirroring ``kernels``.

Each node binds a kernel and its incremental state to the ``Feature``
contract. See ``docs/decisions/0021-feature-abstraction.md``.

- Source: :class:`Field`.
- Time series: :class:`SimpleReturn`, :class:`LogReturn`,
  :class:`RollingSum`, :class:`RollingStd`, :class:`HistoricalVolatility`,
  :class:`Sma`, :class:`Ema`, :class:`EwmaVolatility`, :class:`Lag`,
  :class:`RollingZScore`.
- Element-wise: :class:`Add`, :class:`Sub`, :class:`Mul`, :class:`Div`,
  :class:`Neg` (built by the operators ``+ - * /`` and unary ``-``) and
  :class:`Log`.
- Cross-sectional: :class:`CsRank`, :class:`CsZScore`.
- Compositions (functions returning node graphs): :func:`price_anchor`,
  :func:`parkinson_term`, :func:`parkinson_ewma_volatility`,
  :func:`low_excursion`, :func:`low_excursion_z`.
"""

from __future__ import annotations

from ibexQuant.features.nodes.arithmetic import Add, Div, Log, Mul, Neg, Sub
from ibexQuant.features.nodes.compositions import (
    low_excursion,
    low_excursion_z,
    parkinson_ewma_volatility,
    parkinson_term,
    price_anchor,
)
from ibexQuant.features.nodes.cross_sectional import CsRank, CsZScore
from ibexQuant.features.nodes.lags import Lag
from ibexQuant.features.nodes.moving_averages import Ema, Sma
from ibexQuant.features.nodes.normalization import RollingZScore
from ibexQuant.features.nodes.returns import LogReturn, SimpleReturn
from ibexQuant.features.nodes.rolling import RollingStd, RollingSum
from ibexQuant.features.nodes.source import Field
from ibexQuant.features.nodes.volatility import EwmaVolatility, HistoricalVolatility

__all__ = [
    "Add",
    "CsRank",
    "CsZScore",
    "Div",
    "Ema",
    "EwmaVolatility",
    "Field",
    "HistoricalVolatility",
    "Lag",
    "Log",
    "LogReturn",
    "Mul",
    "Neg",
    "RollingStd",
    "RollingSum",
    "RollingZScore",
    "SimpleReturn",
    "Sma",
    "Sub",
    "low_excursion",
    "low_excursion_z",
    "parkinson_ewma_volatility",
    "parkinson_term",
    "price_anchor",
]
