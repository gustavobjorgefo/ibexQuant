# ibexQuant\src\ibexQuant\features\nodes\__init__.py

"""
Concrete feature nodes, one module per family, mirroring ``kernels``.

Each node binds a kernel and its incremental state to the ``Feature``
contract. See ``docs/decisions/0021-feature-abstraction.md``.
"""

from __future__ import annotations

from ibexQuant.features.nodes.source import Field

__all__ = ["Field"]
