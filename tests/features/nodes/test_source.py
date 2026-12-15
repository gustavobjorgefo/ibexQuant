# ibexQuant\tests\features\nodes\test_source.py

"""Tests for the Field node."""

from __future__ import annotations

import pytest

from ibexQuant.features.nodes import Field


def test_field_identity_is_its_name() -> None:
    assert Field("close") == Field("close")
    assert Field("close") != Field("open")


def test_field_has_no_inputs_and_no_lookback() -> None:
    close = Field("close")
    assert close.inputs == ()
    assert close.lookback == 0
    assert close.parameters == ("close",)


def test_field_repr_is_readable() -> None:
    assert repr(Field("close")) == "Field(name='close')"


def test_field_name_must_be_a_string() -> None:
    with pytest.raises(TypeError, match="name must be a string"):
        Field(3)  # type: ignore[arg-type]


def test_field_name_must_not_be_empty() -> None:
    with pytest.raises(ValueError, match="name must not be empty"):
        Field("")
