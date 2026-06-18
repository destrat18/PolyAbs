#!/usr/bin/env python3
"""
Bounded Interval Domain Implementation

This module implements a bounded interval abstract domain for abstract interpretation.
Unlike the standard interval domain, this domain uses configurable bounds for the
top element instead of [-inf, +inf]. This allows for more precise analysis when
the value ranges are known to be bounded.
"""

import math
from collections import deque
from typing import Dict, List, Optional, Set, Tuple, Union


class BoundsExceededException(Exception):
    """Exception raised when a variable value exceeds the bounded interval domain bounds."""

    def __init__(
        self,
        variable_name: str,
        value_bounds: Tuple[float, float],
        global_bounds: Tuple[float, float],
        operation: str = "",
    ):
        """
        Initialize the bounds exceeded exception.

        Args:
            variable_name: Name of the variable that exceeded bounds
            value_bounds: The computed bounds (lower, upper) that exceeded the global bounds
            global_bounds: The global bounds (lower, upper) for the domain
            operation: Description of the operation that caused the bounds to be exceeded
        """
        self.variable_name = variable_name
        self.value_bounds = value_bounds
        self.global_bounds = global_bounds
        self.operation = operation

        message = (
            f"Variable '{variable_name}' exceeded bounded domain limits. "
            f"Computed bounds: [{value_bounds[0]}, {value_bounds[1]}], "
            f"Global bounds: [{global_bounds[0]}, {global_bounds[1]}]"
        )
        if operation:
            message += f" during operation: {operation}"

        super().__init__(message)


# Note: No need for isfinite; global bounds may be ±∞ per formalism

from .abstract_domain import AbstractDomain

# Optional: only needed when evaluating expressions with this domain
try:  # pragma: no cover
    from .interval_domain import AbstractState, IntervalEvaluator
except Exception:  # pragma: no cover
    AbstractState = None  # type: ignore
    IntervalEvaluator = None  # type: ignore
from ..parser import (
    BinOpNode,
    ComparisonNode,
    ConditionNode,
    ExprNode,
    NumNode,
    VarDeclStmt,
    VarNode,
)

# Optional imports for AST Interval/Set nodes
try:  # pragma: no cover
    from ..parser import IntervalNode, SetNode
except Exception:  # pragma: no cover
    IntervalNode = None  # type: ignore
    SetNode = None  # type: ignore


class BoundedIntervalDomain(AbstractDomain):
    """Bounded interval abstract domain implementation"""

    _precision_digits: Optional[int] = 3

    def __init__(
        self,
        lower: float,
        upper: float,
        global_lower_bound: float,
        global_upper_bound: float,
    ):
        """
        Initialize a bounded interval domain.

        Args:
            lower: Lower bound of this specific interval
            upper: Upper bound of this specific interval
            global_lower_bound: Global lower bound for the domain (used for top element)
            global_upper_bound: Global upper bound for the domain (used for top element)

        Note: This domain follows the box-domain formalism and permits ±∞ global bounds.
        """
        if global_lower_bound >= global_upper_bound:
            raise ValueError("Global lower bound must be less than global upper bound")

        # Store global bounds
        self.global_lower_bound = global_lower_bound
        self.global_upper_bound = global_upper_bound

        # Clamp initial bounds to globals
        self.lower = max(min(lower, global_upper_bound), global_lower_bound)
        self.upper = max(min(upper, global_upper_bound), global_lower_bound)

        # Round bounds if precision is specified
        self.lower, self.upper = self._round_bounds_static(
            self.lower, self.upper, self._precision_digits
        )

    # --- Utility helpers adopting the box-domain formalism ---
    @staticmethod
    def _round_bounds_static(
        lower: float, upper: float, precision_digits: Optional[int]
    ) -> Tuple[float, float]:
        """Round lower bound down and upper bound up to precision digits, handling infinities."""
        if precision_digits is not None:
            factor = 10**precision_digits
            if not math.isinf(lower):
                lower = math.floor(lower * factor) / factor
            if not math.isinf(upper):
                upper = math.ceil(upper * factor) / factor
        return lower, upper

    def _clamp_pair(self, lo: float, up: float) -> Tuple[float, float]:
        """Clamp [lo, up] to the current global bounds (supports ±∞ bounds)."""
        return (
            max(min(float(lo), self.global_upper_bound), self.global_lower_bound),
            max(min(float(up), self.global_upper_bound), self.global_lower_bound),
        )

    def _assert_same_globals(self, other: "BoundedIntervalDomain") -> None:
        """Enforce one fixed global bound Bi per variable across the analysis."""
        if not isinstance(other, BoundedIntervalDomain):
            raise TypeError(
                f"Operation requires BoundedIntervalDomain, got {type(other)}"
            )
        if (
            self.global_lower_bound != other.global_lower_bound
            or self.global_upper_bound != other.global_upper_bound
        ):
            raise ValueError(
                "Operands must have identical global bounds (Bi) for all operations"
            )

    @classmethod
    def bottom(
        cls,
        global_lower_bound: float,
        global_upper_bound: float,
    ) -> "BoundedIntervalDomain":
        """Create bottom element (empty interval).

        The returned interval satisfies lower > upper to represent the empty set.
        Global bounds may be finite or ±∞.
        """
        if global_lower_bound >= global_upper_bound:
            raise ValueError("Global lower bound must be less than global upper bound")

        # Create empty interval with lower > upper
        # Use ±∞ when available; otherwise nudge just outside [bmin, bmax]
        lower = (
            float("inf")
            if global_upper_bound == float("inf")
            else (global_upper_bound + 1.0)
        )
        upper = (
            float("-inf")
            if global_lower_bound == float("-inf")
            else (global_lower_bound - 1.0)
        )

        return cls(lower, upper, global_lower_bound, global_upper_bound)

    @classmethod
    def top(
        cls,
        global_lower_bound: float,
        global_upper_bound: float,
    ) -> "BoundedIntervalDomain":
        """Create top element with specified global bounds (may be ±∞)"""
        if global_lower_bound >= global_upper_bound:
            raise ValueError("Global lower bound must be less than global upper bound")

        return cls(
            global_lower_bound,
            global_upper_bound,
            global_lower_bound,
            global_upper_bound,
        )

    @classmethod
    def constant(
        cls,
        value,
        global_lower_bound: float,
        global_upper_bound: float,
    ) -> "BoundedIntervalDomain":
        """
        Create interval representing a single constant or AST literal.

        Supported inputs:
        - int/float: point interval clamped to global bounds
        - IntervalNode: [lower.value, upper.value] clamped
        - SetNode: hull of all elements (NumNode or IntervalNode) clamped
        """
        if global_lower_bound >= global_upper_bound:
            raise ValueError("Global lower bound must be less than global upper bound")

        def clamp_pair(lo: float, up: float) -> Tuple[float, float]:
            return (
                max(min(float(lo), global_upper_bound), global_lower_bound),
                max(min(float(up), global_upper_bound), global_lower_bound),
            )

        # Numeric constant
        if isinstance(value, (int, float)):
            lo, up = clamp_pair(value, value)
            lo, up = cls._round_bounds_static(lo, up, cls._precision_digits)
            return cls(lo, up, global_lower_bound, global_upper_bound)

        # AST IntervalNode
        if IntervalNode is not None and isinstance(value, IntervalNode):
            lo, up = clamp_pair(value.lower.value, value.upper.value)
            lo, up = cls._round_bounds_static(lo, up, cls._precision_digits)
            return cls(lo, up, global_lower_bound, global_upper_bound)

        # AST SetNode -> conservative hull
        if SetNode is not None and isinstance(value, SetNode):
            if not value.elements:
                return cls.bottom(global_lower_bound, global_upper_bound)
            lowers = []
            uppers = []
            for e in value.elements:
                if IntervalNode is not None and isinstance(e, IntervalNode):
                    lowers.append(float(e.lower.value))
                    uppers.append(float(e.upper.value))
                elif isinstance(e, NumNode):
                    v = float(e.value)
                    lowers.append(v)
                    uppers.append(v)
                else:
                    # Unknown element type; return bounded top
                    return cls.top(global_lower_bound, global_upper_bound)
            lo, up = clamp_pair(min(lowers), max(uppers))
            lo, up = cls._round_bounds_static(lo, up, cls._precision_digits)
            return cls(lo, up, global_lower_bound, global_upper_bound)

        # Fallback: try numeric coercion
        try:
            v = float(value)
            lo, up = clamp_pair(v, v)
            lo, up = cls._round_bounds_static(lo, up, cls._precision_digits)
            return cls(lo, up, global_lower_bound, global_upper_bound)
        except Exception:
            return cls.top(global_lower_bound, global_upper_bound)

    def is_bottom(self) -> bool:
        """Check if this is the bottom element (empty set)"""
        return self.lower > self.upper

    def is_top(self) -> bool:
        """Check if this is the top element (bounded universal interval)"""
        return (
            self.lower == self.global_lower_bound
            and self.upper == self.global_upper_bound
        )

    def subseteq(self, other: "BoundedIntervalDomain") -> bool:
        """Check if this interval is contained in other"""
        self._assert_same_globals(other)
        if self.is_bottom():
            return True
        if other.is_bottom():
            return False
        return self.lower >= other.lower and self.upper <= other.upper

    def is_inside(self, other: "BoundedIntervalDomain") -> bool:
        """Check if this interval is inside the other interval (subset)."""
        return self.subseteq(other)

    def is_outside(self, other: "BoundedIntervalDomain") -> bool:
        """Check if this interval does not intersect the other interval."""
        self._assert_same_globals(other)
        if self.is_bottom() or other.is_bottom():
            return False
        return self.upper <= other.lower or self.lower >= other.upper

    def join(self, other: "BoundedIntervalDomain") -> "BoundedIntervalDomain":
        """Least upper bound - hull of two intervals"""
        self._assert_same_globals(other)
        if self.is_bottom():
            return BoundedIntervalDomain(
                other.lower,
                other.upper,
                self.global_lower_bound,
                self.global_upper_bound,
            )
        if other.is_bottom():
            return BoundedIntervalDomain(
                self.lower, self.upper, self.global_lower_bound, self.global_upper_bound
            )

        new_lower = min(self.lower, other.lower)
        new_upper = max(self.upper, other.upper)
        new_lower, new_upper = self._clamp_pair(new_lower, new_upper)

        new_lower, new_upper = self._round_bounds_static(
            new_lower, new_upper, self._precision_digits
        )

        return BoundedIntervalDomain(
            new_lower, new_upper, self.global_lower_bound, self.global_upper_bound
        )

    def meet(self, other: "BoundedIntervalDomain") -> "BoundedIntervalDomain":
        """Greatest lower bound - intersection of intervals"""
        self._assert_same_globals(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                self.global_lower_bound, self.global_upper_bound
            )

        new_lower = max(self.lower, other.lower)
        new_upper = min(self.upper, other.upper)

        new_lower, new_upper = self._round_bounds_static(
            new_lower, new_upper, self._precision_digits
        )

        return BoundedIntervalDomain(
            new_lower, new_upper, self.global_lower_bound, self.global_upper_bound
        )

    def widen(self, other: "BoundedIntervalDomain") -> "BoundedIntervalDomain":
        """
        Widening operator for intervals.

        Implements:
            x^\sharp ∇ y^\sharp =
                [a, b]       if c >= a, d <= b
                [a, +∞)      if c >= a, d > b
                (-∞, b]      if c < a, d <= b
                (-∞, +∞)     if c < a, d > b
                y^\sharp     if x^\sharp = ⊥
                x^\sharp     if y^\sharp = ⊥
        """
        self._assert_same_globals(other)
        if self.is_bottom():
            return BoundedIntervalDomain(
                other.lower,
                other.upper,
                self.global_lower_bound,
                self.global_upper_bound,
            )
        if other.is_bottom():
            return BoundedIntervalDomain(
                self.lower, self.upper, self.global_lower_bound, self.global_upper_bound
            )

        a, b = self.lower, self.upper
        c, d = other.lower, other.upper

        # Case 1: c >= a, d <= b
        if c >= a and d <= b:
            new_lower = a
            new_upper = b
        # Case 2: c >= a, d > b
        elif c >= a and d > b:
            new_lower = a
            new_upper = self.global_upper_bound
        # Case 3: c < a, d <= b
        elif c < a and d <= b:
            new_lower = self.global_lower_bound
            new_upper = b
        # Case 4: c < a, d > b
        else:  # c < a and d > b
            new_lower = self.global_lower_bound
            new_upper = self.global_upper_bound

        # print(
        #     f"########## Widening: [{a}, {b}] ∇ [{c}, {d}] => [{new_lower}, {new_upper}]"
        # )

        new_lower, new_upper = self._round_bounds_static(
            new_lower, new_upper, self._precision_digits
        )

        return BoundedIntervalDomain(
            new_lower, new_upper, self.global_lower_bound, self.global_upper_bound
        )

    def narrow(self, other: "BoundedIntervalDomain") -> "BoundedIntervalDomain":
        """Narrowing operator for precision improvement"""
        self._assert_same_globals(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                self.global_lower_bound, self.global_upper_bound
            )

        # Narrow bounds using other's finite bounds
        new_lower = (
            other.lower
            if self.lower == self.global_lower_bound
            and other.lower != self.global_lower_bound
            else self.lower
        )
        new_upper = (
            other.upper
            if self.upper == self.global_upper_bound
            and other.upper != self.global_upper_bound
            else self.upper
        )

        new_lower, new_upper = self._round_bounds_static(
            new_lower, new_upper, self._precision_digits
        )

        return BoundedIntervalDomain(
            new_lower, new_upper, self.global_lower_bound, self.global_upper_bound
        )

    def add(self, other: "BoundedIntervalDomain") -> "BoundedIntervalDomain":
        """Bounded interval addition"""
        self._assert_same_globals(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                self.global_lower_bound, self.global_upper_bound
            )

        new_lower = self.lower + other.lower
        new_upper = self.upper + other.upper
        new_lower, new_upper = self._clamp_pair(new_lower, new_upper)

        new_lower, new_upper = self._round_bounds_static(
            new_lower, new_upper, self._precision_digits
        )

        return BoundedIntervalDomain(
            new_lower, new_upper, self.global_lower_bound, self.global_upper_bound
        )

    def sub(self, other: "BoundedIntervalDomain") -> "BoundedIntervalDomain":
        """Bounded interval subtraction"""
        self._assert_same_globals(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                self.global_lower_bound, self.global_upper_bound
            )

        new_lower = self.lower - other.upper
        new_upper = self.upper - other.lower
        new_lower, new_upper = self._clamp_pair(new_lower, new_upper)

        new_lower, new_upper = self._round_bounds_static(
            new_lower, new_upper, self._precision_digits
        )

        return BoundedIntervalDomain(
            new_lower, new_upper, self.global_lower_bound, self.global_upper_bound
        )

    def mul(self, other: "BoundedIntervalDomain") -> "BoundedIntervalDomain":
        """Bounded interval multiplication using all combinations of bounds"""
        self._assert_same_globals(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                self.global_lower_bound, self.global_upper_bound
            )

        # Calculate all products of bounds (all values are finite in bounded domain)
        products = [
            self.lower * other.lower,
            self.lower * other.upper,
            self.upper * other.lower,
            self.upper * other.upper,
        ]

        new_lower = min(products)
        new_upper = max(products)

        new_lower, new_upper = self._clamp_pair(new_lower, new_upper)

        new_lower, new_upper = self._round_bounds_static(
            new_lower, new_upper, self._precision_digits
        )

        return BoundedIntervalDomain(
            new_lower, new_upper, self.global_lower_bound, self.global_upper_bound
        )

    def div(self, other: "BoundedIntervalDomain") -> "BoundedIntervalDomain":
        """Bounded interval division (careful with zero)"""
        self._assert_same_globals(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                self.global_lower_bound, self.global_upper_bound
            )

        # Check if divisor contains zero
        if other.contains(0):
            if other.lower == 0 and other.upper == 0:
                # Division by exactly zero
                return self.__class__.bottom(
                    self.global_lower_bound, self.global_upper_bound
                )
            else:
                # Division by interval containing zero - return bounded top
                return self.__class__.top(
                    self.global_lower_bound, self.global_upper_bound
                )

        # Safe division - multiply by reciprocal interval
        reciprocals = [1.0 / other.lower, 1.0 / other.upper]

        recip_lower = min(reciprocals)
        recip_upper = max(reciprocals)

        recip_lower, recip_upper = self._round_bounds_static(
            recip_lower, recip_upper, self._precision_digits
        )

        recip_interval = BoundedIntervalDomain(
            recip_lower,
            recip_upper,
            self.global_lower_bound,
            self.global_upper_bound,
        )
        return self.mul(recip_interval)

    def contains(self, value: Union[int, float]) -> bool:
        """Check if value is in interval"""
        if self.is_bottom():
            return False
        return self.lower <= value <= self.upper

    def to_string(self) -> str:
        """String representation"""
        if self.is_bottom():
            return "⊥"
        if self.is_top():
            return f"⊤[{self.global_lower_bound}, {self.global_upper_bound}]"

        return f"[{self.lower}, {self.upper}]"

    def __str__(self) -> str:
        return self.to_string()

    def __repr__(self) -> str:
        return f"BoundedIntervalDomain({self.lower}, {self.upper}, {self.global_lower_bound}, {self.global_upper_bound})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, BoundedIntervalDomain):
            return False
        if self.is_bottom() and other.is_bottom():
            return True
        return (
            self.lower == other.lower
            and self.upper == other.upper
            and self.global_lower_bound == other.global_lower_bound
            and self.global_upper_bound == other.global_upper_bound
        )

    def __hash__(self) -> int:
        if self.is_bottom():
            return hash("bottom")
        return hash(
            (self.lower, self.upper, self.global_lower_bound, self.global_upper_bound)
        )

    def to_list(self) -> list:
        """Convert the interval to a list [lower, upper]"""
        if self.is_bottom():
            return []
        return [self.lower, self.upper]

    def can_merge(self, other: "BoundedIntervalDomain") -> bool:
        """
        Check if this interval can be merged with another interval.

        Two intervals can be merged if they are adjacent (touching at a point).
        For example, [1, 5] and [5, 10] can be merged into [1, 10].

        Args:
            other: Another bounded interval

        Returns:
            True if the intervals are adjacent and can be merged
        """
        if not isinstance(other, BoundedIntervalDomain):
            return False

        if self.is_bottom() or other.is_bottom():
            return False

        # Check that global bounds match
        if (
            self.global_lower_bound != other.global_lower_bound
            or self.global_upper_bound != other.global_upper_bound
        ):
            return False

        # Check if intervals are adjacent
        # Case 1: self.upper == other.lower (e.g., [1,5] and [5,10])
        # Case 2: other.upper == self.lower (e.g., [5,10] and [1,5])
        return self.upper == other.lower or other.upper == self.lower

    def merge(self, other: "BoundedIntervalDomain") -> "BoundedIntervalDomain":
        """
        Merge this interval with an adjacent interval.

        This should only be called if can_merge returns True.

        Args:
            other: Another adjacent interval

        Returns:
            Merged interval covering both intervals
        """
        if not isinstance(other, BoundedIntervalDomain):
            raise TypeError(f"Cannot merge BoundedIntervalDomain with {type(other)}")

        if self.is_bottom():
            return other
        if other.is_bottom():
            return self

        # Check that global bounds match
        if (
            self.global_lower_bound != other.global_lower_bound
            or self.global_upper_bound != other.global_upper_bound
        ):
            raise ValueError("Cannot merge intervals with different global bounds")

        # Merge by taking the hull (min lower, max upper)
        merged_lower = min(self.lower, other.lower)
        merged_upper = max(self.upper, other.upper)

        merged_lower, merged_upper = self._round_bounds_static(
            merged_lower, merged_upper, self._precision_digits
        )

        return BoundedIntervalDomain(
            merged_lower,
            merged_upper,
            self.global_lower_bound,
            self.global_upper_bound,
        )

    def round_to_decimals(self, digits: int) -> "BoundedIntervalDomain":
        """Round the lower and upper bounds to the specified number of decimal digits."""
        new_lower, new_upper = self._round_bounds_static(self.lower, self.upper, digits)
        return BoundedIntervalDomain(
            new_lower, new_upper, self.global_lower_bound, self.global_upper_bound
        )
