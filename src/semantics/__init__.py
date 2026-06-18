"""Semantic definitions for abstract interpretation."""

from .abstract_semantic import AbstractSemantic
from .power_set_bounded_box_abstract_semantics import PowerSetBoundedBoxAbstractSemantic

__all__ = [
    "AbstractSemantic",
    "PowerSetBoundedBoxAbstractSemantic",
]
