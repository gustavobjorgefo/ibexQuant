# ibexQuant\src\ibexQuant\features\core\feature.py

"""
The ``Feature`` contract and the four kinds of node.

A feature describes a computation; it never performs one when created.
Each node knows its inputs, its parameters and which kernel computes it, and
nodes compose into an acyclic graph from which order, sharing and warm-up
follow (ADR 0021).

Responsibilities
----------------
- :class:`Feature`: identity (``key``, ``==``, ``hash``) and the lookback
  propagated through the inputs.
- The four kinds, each with the signature it needs (ADR 0021, D2.5):

  - :class:`SourceFeature` — no input, reads a panel field (``Field``);
  - :class:`ElementwiseFeature` — one or more inputs, combined cell by cell;
  - :class:`TimeSeriesFeature` — one input, computed along time, with one
    incremental state per asset;
  - :class:`CrossSectionalFeature` — one input, compared across assets
    within each bar, with the universe mask.

  Only time-series nodes keep a past. The others run incrementally by
  applying their batch ``compute`` to the current bar's row.

- :func:`require_feature`, the input check every node runs at construction.

Contract
--------
- Concrete nodes are ``@dataclass(frozen=True, eq=False)``: immutable, with
  equality and hashing inherited from :class:`Feature` and defined by the
  key (D2.2, D2.3).
- ``lookback`` counts past observations beyond the current one, and
  propagates as ``own_lookback + max(lookback of the inputs)`` (D2.1).
- ``key`` holds exactly what determines the output: the class's qualified
  name, its ``version``, its canonical parameters and the keys of its
  inputs. Equal keys imply identical outputs (D2.3).
- A node validates its parameters and inputs when created (D2.4).
- The value of any node at *t* uses only observations up to *t* (D2.17).

What does not belong here
-------------------------
- Executing a graph — see :mod:`ibexQuant.features.core.evaluation`.
- Concrete nodes — see :mod:`ibexQuant.features.nodes`.
- The mathematics — see :mod:`ibexQuant.features.kernels`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from ibexQuant.data.panel import Panel
    from ibexQuant.features.kernels.state import IncrementalState

type FeatureKey = tuple[object, ...]


def require_feature(name: str, value: object) -> Feature:
    """
    Require a :class:`Feature` instance.

    Parameters
    ----------
    name : str
        Parameter name, used in the error message.
    value : object
        Candidate input of a node.

    Returns
    -------
    Feature
        *value*, unchanged.

    Raises
    ------
    TypeError
        If *value* is not a :class:`Feature`. A string gets a hint, since
        passing a column name was the convention of the previous design.
    """
    if isinstance(value, Feature):
        return value

    hint = f" Wrap column names in Field, e.g. Field({value!r})." if isinstance(value, str) else ""
    raise TypeError(f"{name} must be a Feature, got {type(value)!r}.{hint}")


class Feature(ABC):
    """
    Abstract description of a computation over a :class:`~ibexQuant.data.panel.Panel`.

    Subclass one of the four kinds, never :class:`Feature` directly.

    Attributes
    ----------
    version : int
        Class-level version, part of the key. Bump it whenever the output of
        the node changes for the same parameters, including a change in the
        kernel it calls (ADR 0021, D2.3).
    """

    version: ClassVar[int] = 1

    # --- Abstract interface ---

    @property
    @abstractmethod
    def inputs(self) -> tuple[Feature, ...]:
        """tuple[Feature, ...]: The nodes this node is computed from, in order."""
        ...

    @property
    @abstractmethod
    def own_lookback(self) -> int:
        """int: Past observations this node needs beyond its inputs' warm-up."""
        ...

    @property
    @abstractmethod
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: Validated parameters, in canonical form."""
        ...

    # --- Derived properties ---

    @cached_property
    def lookback(self) -> int:
        """
        int: Past observations needed beyond the current one.

        ``own_lookback`` plus the deepest lookback among the inputs. On data
        without gaps, it equals the number of leading ``NaN`` of the output.
        """
        deepest = max((source.lookback for source in self.inputs), default=0)
        return self.own_lookback + deepest

    @cached_property
    def key(self) -> FeatureKey:
        """
        tuple: Identity of the computation, for deduplication and caching.

        ``(qualified class name, version, parameters, keys of the inputs)``.
        Floats are kept exact: a collision between different features would
        be silent, while a duplicate key only repeats a computation.
        """
        node_class = type(self)
        identity = f"{node_class.__module__}.{node_class.__qualname__}"
        input_keys = tuple(source.key for source in self.inputs)
        return (identity, self.version, self.parameters, input_keys)

    # --- Identity ---

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Feature):
            return NotImplemented
        return self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    # --- Arithmetic operators (ADR 0021, D2.12) ---
    #
    # Each operator builds a node; nothing is computed. Comparison operators
    # are deliberately absent: ``==`` is identity.

    def __add__(self, other: object) -> Feature:
        if not _is_operand(other):
            return NotImplemented
        return _combine("+", self, other)

    def __radd__(self, other: object) -> Feature:
        if not _is_operand(other):
            return NotImplemented
        return _combine("+", other, self)

    def __sub__(self, other: object) -> Feature:
        if not _is_operand(other):
            return NotImplemented
        return _combine("-", self, other)

    def __rsub__(self, other: object) -> Feature:
        if not _is_operand(other):
            return NotImplemented
        return _combine("-", other, self)

    def __mul__(self, other: object) -> Feature:
        if not _is_operand(other):
            return NotImplemented
        return _combine("*", self, other)

    def __rmul__(self, other: object) -> Feature:
        if not _is_operand(other):
            return NotImplemented
        return _combine("*", other, self)

    def __truediv__(self, other: object) -> Feature:
        if not _is_operand(other):
            return NotImplemented
        return _combine("/", self, other)

    def __rtruediv__(self, other: object) -> Feature:
        if not _is_operand(other):
            return NotImplemented
        return _combine("/", other, self)

    def __neg__(self) -> Feature:
        # Local import: the arithmetic nodes subclass this module's kinds.
        from ibexQuant.features.nodes.arithmetic import Neg

        return Neg(self)


def _is_operand(value: object) -> bool:
    """Whether an operator accepts *value*: a Feature or a real number (not ``bool``)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (Feature, int, float, np.integer, np.floating))


def _combine(operator: str, left: object, right: object) -> Feature:
    """Build the arithmetic node of *operator*."""
    # Local import: the arithmetic nodes subclass this module's kinds.
    from ibexQuant.features.nodes.arithmetic import BINARY_OPERATORS

    return BINARY_OPERATORS[operator](left, right)  # type: ignore[arg-type]


class SourceFeature(Feature):
    """
    A leaf of the graph: reads one field of the panel.

    Its incremental mode is the field's value at the current bar.
    """

    # --- Kind contract ---

    @property
    def inputs(self) -> tuple[Feature, ...]:
        """tuple[Feature, ...]: Always empty."""
        return ()

    @property
    def own_lookback(self) -> int:
        """int: Always 0."""
        return 0

    @abstractmethod
    def read(self, panel: Panel) -> pd.DataFrame:
        """
        Return the field this node reads, timestamp x symbol.

        Parameters
        ----------
        panel : Panel
            The panel being evaluated.

        Returns
        -------
        pd.DataFrame
            Aligned with the panel's index and symbols.
        """
        ...


class ElementwiseFeature(Feature):
    """
    A node combining the values of one cell: same asset, same bar.

    It keeps no past. Its incremental mode is :meth:`compute` applied to a
    one-row DataFrame, so batch and incremental share one function.
    """

    # --- Kind contract ---

    @property
    def own_lookback(self) -> int:
        """int: Always 0."""
        return 0

    @abstractmethod
    def compute(self, *values: pd.DataFrame) -> pd.DataFrame:
        """
        Combine the inputs' values, cell by cell.

        Parameters
        ----------
        *values : pd.DataFrame
            One DataFrame per input, in the order of :attr:`inputs`, all with
            the same index and columns.

        Returns
        -------
        pd.DataFrame
            Same index and columns as the inputs.
        """
        ...


class TimeSeriesFeature(Feature):
    """
    A node computed along time, asset by asset, from exactly one input.

    Concrete subclasses declare a dataclass field ``source``. The base class
    validates it in ``__post_init__``; subclasses that override
    ``__post_init__`` call ``super().__post_init__()``.
    """

    # Declared by every concrete subclass as its first dataclass field.
    source: Feature

    def __post_init__(self) -> None:
        require_feature("source", self.source)

    # --- Kind contract ---

    @property
    def inputs(self) -> tuple[Feature, ...]:
        """tuple[Feature, ...]: The single input, ``(source,)``."""
        return (self.source,)

    @abstractmethod
    def compute(self, values: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the batch kernel to the input's values.

        Parameters
        ----------
        values : pd.DataFrame
            The input's values, timestamp x symbol.

        Returns
        -------
        pd.DataFrame
            Same index and columns as *values*.
        """
        ...

    @abstractmethod
    def make_state(self) -> IncrementalState:
        """
        Create a new, empty incremental state for one asset.

        Returns
        -------
        IncrementalState
            A fresh state on every call; executors create one per asset.
        """
        ...


class CrossSectionalFeature(Feature):
    """
    A node comparing assets within each bar, from exactly one input.

    It keeps no past and has no incremental state (ADR 0008, amendment of
    2026-09-28): its incremental mode is :meth:`compute` applied to a
    one-row DataFrame. Concrete subclasses declare a dataclass field
    ``source``, validated here as in :class:`TimeSeriesFeature`.
    """

    # Declared by every concrete subclass as its first dataclass field.
    source: Feature

    def __post_init__(self) -> None:
        require_feature("source", self.source)

    # --- Kind contract ---

    @property
    def inputs(self) -> tuple[Feature, ...]:
        """tuple[Feature, ...]: The single input, ``(source,)``."""
        return (self.source,)

    @property
    def own_lookback(self) -> int:
        """int: Always 0."""
        return 0

    @abstractmethod
    def compute(self, values: pd.DataFrame, universe_mask: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the cross-sectional kernel to the input's values.

        Parameters
        ----------
        values : pd.DataFrame
            The input's values, timestamp x symbol.
        universe_mask : pd.DataFrame
            The panel's boolean mask, aligned with *values* (ADR 0021, D2.8).

        Returns
        -------
        pd.DataFrame
            Same index and columns as *values*.
        """
        ...
