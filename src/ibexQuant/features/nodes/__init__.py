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
"""

from __future__ import annotations

from ibexQuant.features.nodes.lags import Lag
from ibexQuant.features.nodes.moving_averages import Ema, Sma
from ibexQuant.features.nodes.normalization import RollingZScore
from ibexQuant.features.nodes.returns import LogReturn, SimpleReturn
from ibexQuant.features.nodes.rolling import RollingStd, RollingSum
from ibexQuant.features.nodes.source import Field
from ibexQuant.features.nodes.volatility import EwmaVolatility, HistoricalVolatility

__all__ = [
    "Ema",
    "EwmaVolatility",
    "Field",
    "HistoricalVolatility",
    "Lag",
    "LogReturn",
    "RollingStd",
    "RollingSum",
    "RollingZScore",
    "SimpleReturn",
    "Sma",
]
