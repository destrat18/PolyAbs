#!/usr/bin/env python3
"""
Abstract Domain Framework

This module provides the base abstract domain interface and common operations
for abstract interpretation. It defines the lattice structure and operations
required for all abstract domains.
"""

from abc import ABC, abstractmethod
from typing import Union


class AbstractDomain(ABC):
    """Base class for all abstract domains in the lattice hierarchy"""

    @abstractmethod
    def join(self, other: "AbstractDomain") -> "AbstractDomain":
        """Least upper bound (union) operation"""
        pass

    @abstractmethod
    def meet(self, other: "AbstractDomain") -> "AbstractDomain":
        """Greatest lower bound (intersection) operation"""
        pass

    @abstractmethod
    def widen(self, other: "AbstractDomain") -> "AbstractDomain":
        """Widening operator for convergence guarantee"""
        pass

    @abstractmethod
    def narrow(self, other: "AbstractDomain") -> "AbstractDomain":
        """Narrowing operator for precision improvement"""
        pass

    @abstractmethod
    def is_bottom(self) -> bool:
        """Check if this represents the empty set (⊥)"""
        pass

    @abstractmethod
    def is_top(self) -> bool:
        """Check if this represents the universal set (⊤)"""
        pass

    @abstractmethod
    def subseteq(self, other: "AbstractDomain") -> bool:
        """Check if this is a subset of other (⊆)"""
        pass

    @abstractmethod
    def is_inside(self, other: "AbstractDomain") -> bool:
        """Check if this element is inside the other domain"""
        pass

    @abstractmethod
    def is_outside(self, other: "AbstractDomain") -> bool:
        """Check if this element is outside the other domain"""
        pass

    @abstractmethod
    def add(self, other: "AbstractDomain") -> "AbstractDomain":
        """Abstract addition operation"""
        pass

    @abstractmethod
    def sub(self, other: "AbstractDomain") -> "AbstractDomain":
        """Abstract subtraction operation"""
        pass

    @abstractmethod
    def mul(self, other: "AbstractDomain") -> "AbstractDomain":
        """Abstract multiplication operation"""
        pass

    @abstractmethod
    def contains(self, value: Union[int, float]) -> bool:
        """Check if a concrete value is contained in this abstract element"""
        pass

    @abstractmethod
    def to_string(self) -> str:
        """String representation of the abstract element"""
        pass

    def can_merge(self, other: "AbstractDomain") -> bool:
        """
        Check if this element can be merged with another element.

        Two elements can be merged if they are adjacent (e.g., intervals [a,b] and [b,c]
        can be merged into [a,c]). Default implementation returns False.

        Args:
            other: Another abstract domain element

        Returns:
            True if the elements can be merged
        """
        return False

    def merge(self, other: "AbstractDomain") -> "AbstractDomain":
        """
        Merge this element with another adjacent element.

        This method should only be called if can_merge returns True.
        Default implementation raises NotImplementedError.

        Args:
            other: Another abstract domain element to merge with

        Returns:
            Merged abstract domain element

        Raises:
            NotImplementedError: If merging is not supported for this domain
        """
        raise NotImplementedError(f"Merge not implemented for {type(self).__name__}")
