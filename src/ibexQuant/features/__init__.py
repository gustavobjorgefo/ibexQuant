# ibexQuant\src\ibexQuant\features\__init__.py

"""
Feature engineering for ibexQuant.

Subpackages
-----------
kernels
    Pure numerical functions over wide DataFrames, each paired with an
    incremental state for bar-by-bar execution.
core
    The ``Feature`` contract, its four kinds of node, and the evaluation of
    a feature graph over a panel, in batch and bar by bar.
nodes
    Concrete nodes binding each kernel to the ``Feature`` contract.

See ``docs/decisions/0001-feature-engineering-architecture.md`` and
``docs/decisions/0021-feature-abstraction.md``.
"""
