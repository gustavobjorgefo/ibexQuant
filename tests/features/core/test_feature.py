# ibexQuant\tests\features\core\test_feature.py

"""Tests for the Feature contract: lookback, key, identity, immutability (ADR 0021)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from support.feature_doubles import Counted, Ranked, Ratio, Summed

from ibexQuant.features.core.feature import Feature, require_feature
from ibexQuant.features.nodes import Field

CLOSE = Field("close")
OPEN = Field("open")


class Recalibrated(Summed):
    """The same computation after a change in its output (D2.3)."""

    version = 2


# --- lookback (D2.1) ---


def test_source_has_no_lookback() -> None:
    assert CLOSE.lookback == 0


def test_lookback_adds_own_to_input() -> None:
    assert Summed(Summed(CLOSE, 3), 5).lookback == 4 + 2


def test_lookback_takes_deepest_input() -> None:
    assert Ratio(Summed(CLOSE, 20), Summed(OPEN, 5)).lookback == 19


def test_stateless_kinds_add_nothing() -> None:
    deep = Summed(CLOSE, 10)
    assert Ranked(deep).lookback == deep.lookback
    assert Counted(deep).lookback == deep.lookback


# --- key and identity (D2.3) ---


def test_key_holds_class_version_parameters_and_inputs() -> None:
    node = Summed(CLOSE, 5)
    assert node.key == (
        "support.feature_doubles.Summed",
        1,
        (5,),
        (("ibexQuant.features.nodes.source.Field", 1, ("close",), ()),),
    )


def test_normalized_parameters_give_one_node() -> None:
    first, second = Summed(CLOSE, np.int64(5)), Summed(Field("close"), 5)
    assert type(first.window) is int
    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1


def test_different_parameters_or_inputs_differ() -> None:
    node = Summed(CLOSE, 5)
    assert node != Summed(CLOSE, 6)
    assert node != Summed(OPEN, 5)


def test_input_order_is_part_of_identity() -> None:
    assert Ratio(CLOSE, OPEN) != Ratio(OPEN, CLOSE)


def test_version_is_part_of_the_key() -> None:
    assert Recalibrated(CLOSE, 5).key[1] == 2


def test_class_identity_includes_the_module() -> None:
    assert Recalibrated(CLOSE, 5) != Summed(CLOSE, 5)


def test_a_feature_never_equals_another_type() -> None:
    assert CLOSE != "close"
    assert CLOSE != ("ibexQuant.features.nodes.source.Field", 1, ("close",), ())


# --- immutability (D2.2) ---


def test_nodes_are_frozen() -> None:
    node = Summed(CLOSE, 5)
    with pytest.raises(FrozenInstanceError):
        node.window = 60  # type: ignore[misc]


def test_validation_runs_at_construction() -> None:
    with pytest.raises(ValueError, match="window must be >= 1"):
        Summed(CLOSE, 0)


# --- inputs (D2.4, D2.5) ---


def test_kinds_expose_their_inputs() -> None:
    assert CLOSE.inputs == ()
    assert Summed(CLOSE, 3).inputs == (CLOSE,)
    assert Ranked(CLOSE).inputs == (CLOSE,)
    assert Ratio(CLOSE, OPEN).inputs == (CLOSE, OPEN)


def test_require_feature_returns_the_feature() -> None:
    assert require_feature("source", CLOSE) is CLOSE


def test_column_name_instead_of_node_is_explained() -> None:
    with pytest.raises(TypeError, match=r"Field\('close'\)"):
        Summed("close", 3)  # type: ignore[arg-type]


def test_cross_sectional_source_is_checked() -> None:
    with pytest.raises(TypeError, match="source must be a Feature"):
        Ranked(None)  # type: ignore[arg-type]


def test_non_string_input_has_no_hint() -> None:
    with pytest.raises(TypeError, match=r"got <class 'int'>\.$"):
        require_feature("source", 3)


def test_feature_is_abstract() -> None:
    with pytest.raises(TypeError, match="abstract"):
        Feature()  # type: ignore[abstract]
