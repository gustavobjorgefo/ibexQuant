# ibexQuant\src\ibexQuant\features\nodes\_exponential.py

"""
Shared parameterization of the exponential nodes (ADR 0021, D2.14).

Exponential kernels take one ``alpha`` in the pandas sense (ADR 0008, D1.7).
Nodes store that single canonical ``alpha``, plus the ``tolerance`` that sets
their warm-up, and offer named constructors for the ways people think about
decay:

- ``from_span(source, span)`` — ``alpha = 2 / (span + 1)``;
- ``from_halflife(source, halflife)`` — ``alpha = 1 - 0.5 ** (1 / halflife)``;
- ``from_decay(source, decay)`` — RiskMetrics' lambda, ``alpha = 1 - decay``.

Every form of the same smoothing gives the same ``alpha``, hence the same key:
``Ema.from_span(close, 2)`` and ``Ema(close, alpha=2 / 3)`` are one node. The
constructor's name makes the decay/alpha confusion of D1.7 impossible.

What does not belong here
-------------------------
The conversions themselves — see :mod:`ibexQuant.features.kernels.exponential`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from ibexQuant._validation import require_real
from ibexQuant.features.core.feature import Feature, TimeSeriesFeature
from ibexQuant.features.kernels import (
    DEFAULT_EXPONENTIAL_TOLERANCE,
    alpha_from_decay,
    alpha_from_halflife,
    alpha_from_span,
    exponential_lookback,
)


@dataclass(frozen=True, eq=False)
class ExponentialFeature(TimeSeriesFeature):
    """
    Base of the exponential nodes: one canonical ``alpha`` and a tolerance.

    Parameters
    ----------
    source : Feature
        Input values.
    alpha : float
        Smoothing factor in ``(0, 1)``, in the pandas sense.
    tolerance : float, default ``DEFAULT_EXPONENTIAL_TOLERANCE``
        Maximum weight of the starting point when the first value is
        emitted, in ``(0, 1)``. It sets the lookback and is part of the key.
    """

    source: Feature
    alpha: float
    tolerance: float = DEFAULT_EXPONENTIAL_TOLERANCE

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "alpha", require_real("alpha", self.alpha, above=0.0, below=1.0))
        object.__setattr__(
            self,
            "tolerance",
            require_real("tolerance", self.tolerance, above=0.0, below=1.0),
        )

    # --- Named constructors ---

    @classmethod
    def from_span(
        cls,
        source: Feature,
        span: float,
        tolerance: float = DEFAULT_EXPONENTIAL_TOLERANCE,
    ) -> Self:
        """
        Build the node from a span, ``alpha = 2 / (span + 1)``.

        Parameters
        ----------
        source : Feature
            Input values.
        span : float
            Span, greater than 1.
        tolerance : float, default ``DEFAULT_EXPONENTIAL_TOLERANCE``
            See the class.
        """
        return cls(source, alpha_from_span(span), tolerance)

    @classmethod
    def from_halflife(
        cls,
        source: Feature,
        halflife: float,
        tolerance: float = DEFAULT_EXPONENTIAL_TOLERANCE,
    ) -> Self:
        """
        Build the node from a half-life, in observations.

        Parameters
        ----------
        source : Feature
            Input values.
        halflife : float
            Observations for a weight to halve, positive.
        tolerance : float, default ``DEFAULT_EXPONENTIAL_TOLERANCE``
            See the class.
        """
        return cls(source, alpha_from_halflife(halflife), tolerance)

    @classmethod
    def from_decay(
        cls,
        source: Feature,
        decay: float,
        tolerance: float = DEFAULT_EXPONENTIAL_TOLERANCE,
    ) -> Self:
        """
        Build the node from RiskMetrics' decay factor, ``alpha = 1 - decay``.

        Parameters
        ----------
        source : Feature
            Input values.
        decay : float
            Weight kept by the previous estimate, in ``(0, 1)``; 0.94 is the
            daily RiskMetrics value (``alpha = 0.06``).
        tolerance : float, default ``DEFAULT_EXPONENTIAL_TOLERANCE``
            See the class.
        """
        return cls(source, alpha_from_decay(decay), tolerance)

    # --- Feature contract ---

    @property
    def own_lookback(self) -> int:
        """int: ``exponential_lookback(alpha, tolerance)``."""
        return exponential_lookback(self.alpha, self.tolerance)

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: ``(alpha, tolerance)``."""
        return (self.alpha, self.tolerance)
