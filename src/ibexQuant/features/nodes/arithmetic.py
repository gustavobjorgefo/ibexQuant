# ibexQuant\src\ibexQuant\features\nodes\arithmetic.py

"""
Element-wise arithmetic nodes.

Provides :class:`Add`, :class:`Sub`, :class:`Mul`, :class:`Div`, :class:`Neg`
and :class:`Log`. The first five are what the operators ``+ - * /`` and
unary ``-`` of :class:`~ibexQuant.features.core.feature.Feature` build
(ADR 0021, D2.12)::

    Log(high / low) / (2 * math.sqrt(math.log(2)))

Contract
--------
- Every node combines the values of one cell (same asset, same bar); own
  lookback 0, no state (D2.5).
- A binary operand is a :class:`Feature` or a finite real number, and at
  least one is a :class:`Feature`. A number is a parameter: it enters the key
  with its position, so ``x / 2`` and ``2 / x`` are different nodes.
- Undefined cases (D2.13): division by zero yields ``NaN``, never ``inf``;
  a literal zero divisor fails at construction; ``Log`` of a non-positive
  value raises ``ValueError`` in both modes, since it signals a data error;
  ``NaN`` in any input yields ``NaN``.
- Scale (0005, D0.3a) follows the algebra: a ratio of two prices is
  invariant, a difference of prices is a level, ``Log`` needs an invariant
  input to be meaningful. Each case states its expectation in the contract
  battery.

What does not belong here
-------------------------
Comparison nodes: ``==`` is identity (D2.3), and no comparison is needed
yet (D2.12).
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

import numpy as np
import pandas as pd

from ibexQuant._validation import require_real
from ibexQuant.features.core.feature import ElementwiseFeature, Feature, require_feature

if TYPE_CHECKING:
    from collections.abc import Iterator

type Operand = Feature | float


def _require_operand(name: str, value: object) -> Operand:
    """Return a Feature unchanged, or a real number as a finite ``float``."""
    if isinstance(value, Feature):
        return value
    try:
        return require_real(name, value)
    except TypeError:
        raise TypeError(
            f"{name} must be a Feature or a real number, got {type(value)!r}."
        ) from None


@dataclass(frozen=True, eq=False)
class BinaryFeature(ElementwiseFeature):
    """
    Base of the binary arithmetic nodes.

    Parameters
    ----------
    left, right : Feature or float
        Operands; at least one is a :class:`Feature`.
    """

    left: Operand
    right: Operand

    def __post_init__(self) -> None:
        left = _require_operand("left", self.left)
        right = _require_operand("right", self.right)
        if not isinstance(left, Feature) and not isinstance(right, Feature):
            raise TypeError(f"{type(self).__name__} needs at least one Feature operand.")
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "right", right)

    # --- Feature contract ---

    @property
    def inputs(self) -> tuple[Feature, ...]:
        """tuple[Feature, ...]: The operands that are features, in order."""
        return tuple(operand for operand in self._operands if isinstance(operand, Feature))

    @property
    def parameters(self) -> tuple[object, ...]:
        """
        tuple[object, ...]: One slot per operand.

        The number for a literal operand, ``None`` for a feature operand, so
        the position of a literal is part of the key.
        """
        return tuple(None if isinstance(value, Feature) else value for value in self._operands)

    def compute(self, *values: pd.DataFrame) -> pd.DataFrame:
        """Rebuild both operands from the inputs' values and apply the operation."""
        frames = iter(values)
        return self._apply(self._resolve(self.left, frames), self._resolve(self.right, frames))

    # --- Operation ---

    @property
    def _operands(self) -> tuple[Operand, Operand]:
        return (self.left, self.right)

    @abstractmethod
    def _apply(self, left: pd.DataFrame | float, right: pd.DataFrame | float) -> pd.DataFrame: ...

    @staticmethod
    def _resolve(operand: Operand, frames: Iterator[pd.DataFrame]) -> pd.DataFrame | float:
        return next(frames) if isinstance(operand, Feature) else operand


@dataclass(frozen=True, eq=False)
class Add(BinaryFeature):
    """``left + right``, cell by cell."""

    def _apply(self, left: pd.DataFrame | float, right: pd.DataFrame | float) -> pd.DataFrame:
        return cast(pd.DataFrame, left + right)


@dataclass(frozen=True, eq=False)
class Sub(BinaryFeature):
    """``left - right``, cell by cell."""

    def _apply(self, left: pd.DataFrame | float, right: pd.DataFrame | float) -> pd.DataFrame:
        return cast(pd.DataFrame, left - right)


@dataclass(frozen=True, eq=False)
class Mul(BinaryFeature):
    """``left * right``, cell by cell."""

    def _apply(self, left: pd.DataFrame | float, right: pd.DataFrame | float) -> pd.DataFrame:
        return cast(pd.DataFrame, left * right)


@dataclass(frozen=True, eq=False)
class Div(BinaryFeature):
    """
    ``left / right``, cell by cell; ``NaN`` where ``right`` is zero.

    Raises
    ------
    ValueError
        At construction, if ``right`` is the literal ``0``.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.right == 0.0:
            raise ValueError("Division by a literal zero; the result would be undefined.")

    def _apply(self, left: pd.DataFrame | float, right: pd.DataFrame | float) -> pd.DataFrame:
        quotient = cast(pd.DataFrame, left / right)
        if isinstance(right, pd.DataFrame):
            # x / 0 is inf and 0 / 0 is NaN in pandas: both become NaN.
            quotient = quotient.where(right != 0.0)
        return quotient


@dataclass(frozen=True, eq=False)
class Neg(ElementwiseFeature):
    """
    ``-source``, cell by cell.

    Parameters
    ----------
    source : Feature
        Input values.
    """

    source: Feature

    def __post_init__(self) -> None:
        require_feature("source", self.source)

    # --- Feature contract ---

    @property
    def inputs(self) -> tuple[Feature, ...]:
        """tuple[Feature, ...]: ``(source,)``."""
        return (self.source,)

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: Empty."""
        return ()

    def compute(self, *values: pd.DataFrame) -> pd.DataFrame:
        """Negate the input."""
        return -values[0]


@dataclass(frozen=True, eq=False)
class Log(ElementwiseFeature):
    """
    Natural logarithm, cell by cell.

    Parameters
    ----------
    source : Feature
        Strictly positive values, typically a ratio such as ``high / low``.

    Raises
    ------
    ValueError
        At evaluation, if any value is zero or negative (D2.13).
    """

    source: Feature

    def __post_init__(self) -> None:
        require_feature("source", self.source)

    # --- Feature contract ---

    @property
    def inputs(self) -> tuple[Feature, ...]:
        """tuple[Feature, ...]: ``(source,)``."""
        return (self.source,)

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: Empty."""
        return ()

    def compute(self, *values: pd.DataFrame) -> pd.DataFrame:
        """Take the logarithm, rejecting non-positive values."""
        source = values[0]
        non_positive = source.le(0.0)
        if non_positive.to_numpy().any():
            symbols = list(source.columns[non_positive.any()])
            raise ValueError(
                f"Log needs strictly positive values; non-positive values in {symbols}."
            )
        # NumPy ufuncs return a DataFrame for a DataFrame (__array_ufunc__),
        # but the stubs type them as ndarray.
        return cast(pd.DataFrame, np.log(source))


BINARY_OPERATORS: Final[dict[str, type[BinaryFeature]]] = {
    "+": Add,
    "-": Sub,
    "*": Mul,
    "/": Div,
}
