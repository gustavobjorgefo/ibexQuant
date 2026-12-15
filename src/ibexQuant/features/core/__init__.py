# ibexQuant\src\ibexQuant\features\core\__init__.py

"""
The feature contract and its execution.

``Feature`` and its four kinds describe computations; ``evaluate`` and
``evaluate_incremental`` run them over a panel, in batch and bar by bar.
See ``docs/decisions/0021-feature-abstraction.md``.
"""

from __future__ import annotations

from ibexQuant.features.core.evaluation import evaluate, evaluate_incremental
from ibexQuant.features.core.feature import (
    CrossSectionalFeature,
    ElementwiseFeature,
    Feature,
    FeatureKey,
    SourceFeature,
    TimeSeriesFeature,
    require_feature,
)

__all__ = [
    "CrossSectionalFeature",
    "ElementwiseFeature",
    "Feature",
    "FeatureKey",
    "SourceFeature",
    "TimeSeriesFeature",
    "evaluate",
    "evaluate_incremental",
    "require_feature",
]
