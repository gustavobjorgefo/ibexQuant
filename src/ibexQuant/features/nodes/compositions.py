# ibexQuant\src\ibexQuant\features\nodes\compositions.py

"""
Named compositions: features built from other nodes.

Each function returns a node graph; nothing new is computed here, so the
lookback, key and parity of a composition follow from the nodes it builds
(ADR 0021, D2.16). Every parameter is required: a strategy's values live in
the research repository, which imports these functions and applies them.

The range-based family
----------------------
Four compositions describe where the day's low falls relative to a smoothed
price and to the typical intraday range (strategy S002, features F0-F3)::

    anchor = price_anchor(close, span)  # F0, a level
    volatility = parkinson_ewma_volatility(high, low, decay)  # F1
    excursion = low_excursion(low, anchor)  # F2
    excursion_z = low_excursion_z(excursion, volatility)  # F3

Timing (D2.17): ``low_excursion`` compares the low of *t* with the anchor of
*t - 1*, and ``low_excursion_z`` divides by the volatility of *t - 1*, so
neither uses the day's own close or range in its reference. Both sit on row
*t* and can inform decisions from *t + 1* on.

Scale (0005, D0.3a): ``price_anchor`` is a level, admitted only under 0021,
D2.17; the other three are invariant.
"""

from __future__ import annotations

import math
from typing import Final

from ibexQuant.features.core.feature import Feature, require_feature
from ibexQuant.features.nodes.arithmetic import Log
from ibexQuant.features.nodes.lags import Lag
from ibexQuant.features.nodes.moving_averages import Ema
from ibexQuant.features.nodes.volatility import EwmaVolatility

# Parkinson (1980): E[ln(high / low) ** 2] = 4 ln 2 * sigma ** 2 for a
# driftless Brownian motion, so ln(high / low) / (2 sqrt(ln 2)) has the
# variance of a return over the session.
PARKINSON_SCALE: Final[float] = 2.0 * math.sqrt(math.log(2.0))


def price_anchor(close: Feature, span: float) -> Feature:
    """
    Smoothed reference price, an EMA of the close.

    Parameters
    ----------
    close : Feature
        Closing prices, typically ``Field("close")``.
    span : float
        EMA span, greater than 1.

    Returns
    -------
    Feature
        ``Ema.from_span(close, span)``. A price level: not scale invariant
        (ADR 0021, D2.17).
    """
    require_feature("close", close)
    return Ema.from_span(close, span)


def parkinson_term(high: Feature, low: Feature) -> Feature:
    """
    The day's range as a return-scale quantity, ``ln(high / low) / (2 sqrt(ln 2))``.

    Parameters
    ----------
    high, low : Feature
        Session high and low prices.

    Returns
    -------
    Feature
        A non-negative series whose square estimates the session variance
        (Parkinson, 1980). Scale invariant.
    """
    require_feature("high", high)
    require_feature("low", low)
    return Log(high / low) / PARKINSON_SCALE


def parkinson_ewma_volatility(high: Feature, low: Feature, decay: float) -> Feature:
    """
    RiskMetrics volatility of the Parkinson term.

    Parameters
    ----------
    high, low : Feature
        Session high and low prices.
    decay : float
        RiskMetrics decay in ``(0, 1)``; 0.94 is the daily standard.

    Returns
    -------
    Feature
        ``EwmaVolatility.from_decay(parkinson_term(high, low), decay)``: the
        typical intraday range, in return units. Scale invariant.
    """
    return EwmaVolatility.from_decay(parkinson_term(high, low), decay)


def low_excursion(low: Feature, anchor: Feature) -> Feature:
    """
    How far the day's low went below the previous anchor, ``ln(low_t / anchor_{t-1})``.

    Parameters
    ----------
    low : Feature
        Session low prices.
    anchor : Feature
        Reference price on the same scale as *low*, typically
        :func:`price_anchor`.

    Returns
    -------
    Feature
        Negative when the low is below yesterday's anchor. Scale invariant.
    """
    require_feature("low", low)
    require_feature("anchor", anchor)
    return Log(low / Lag(anchor, 1))


def low_excursion_z(excursion: Feature, volatility: Feature) -> Feature:
    """
    The excursion in units of the previous volatility, ``excursion_t / volatility_{t-1}``.

    Parameters
    ----------
    excursion : Feature
        Typically :func:`low_excursion`.
    volatility : Feature
        Typically :func:`parkinson_ewma_volatility`.

    Returns
    -------
    Feature
        ``NaN`` where the previous volatility is zero (D2.13). Scale invariant.
    """
    require_feature("excursion", excursion)
    require_feature("volatility", volatility)
    return excursion / Lag(volatility, 1)
