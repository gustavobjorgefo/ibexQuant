# ibexQuant\src\ibexQuant\features\nodes\source.py

"""
Source node: the leaf of every feature graph.

Responsibilities
----------------
- :class:`Field`, which reads one field of the panel (``"close"``,
  ``"low"``, ``"volume"``...).

Contract
--------
- ``Field`` has no input and a lookback of 0.
- The field name is checked when the node is created (a non-empty string)
  and again when it is evaluated, by the panel, which raises ``KeyError``
  for a name it does not have: a node cannot know the panel in advance
  (ADR 0021, D2.4).
- Scale (0005, D0.3a): a price field is a level; any other field, such as
  volume, is unchanged when prices are rescaled.

What does not belong here
-------------------------
Loading or aligning data — see ``ibexQuant.data``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ibexQuant.features.core.feature import SourceFeature

if TYPE_CHECKING:
    import pandas as pd

    from ibexQuant.data.panel import Panel


@dataclass(frozen=True, eq=False)
class Field(SourceFeature):
    """
    Read one field of the panel.

    Parameters
    ----------
    name : str
        Field name, one of ``Panel.fields``.

    Raises
    ------
    TypeError
        If *name* is not a string.
    ValueError
        If *name* is empty.

    Examples
    --------
    >>> close = Field("close")
    >>> close.lookback
    0
    """

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be a string, got {type(self.name)!r}.")
        if not self.name:
            raise ValueError("name must not be empty.")

    # --- Feature contract ---

    @property
    def parameters(self) -> tuple[object, ...]:
        """tuple[object, ...]: ``(name,)``."""
        return (self.name,)

    def read(self, panel: Panel) -> pd.DataFrame:
        """
        Return the field from *panel*.

        Parameters
        ----------
        panel : Panel
            The panel being evaluated.

        Returns
        -------
        pd.DataFrame
            The field, timestamp x symbol.

        Raises
        ------
        KeyError
            If the panel has no field with this name.
        """
        return panel.field(self.name)
