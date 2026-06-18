#!/usr/bin/env python3
"""
Bounded Box Abstract Semantics with Nodet Strategy

This semantic class handles non-linear operations conservatively by returning
the top interval (full range) when a non-linear operation is detected.
"""
from __future__ import annotations

from ..domains import BoundedBoxDomain, BoundedIntervalDomain
from ..nra_detection import is_nonlinear_operation
from ..parser import ExprNode
from .power_set_bounded_box_abstract_semantics import PowerSetBoundedBoxAbstractSemantic


class PowerSetBoundedBoxAbstractSemanticWithNodet(PowerSetBoundedBoxAbstractSemantic):
    """
    Abstract semantics that returns top interval for non-linear operations.

    When a non-linear operation (e.g., x*y, x/y, x^y) is detected, this semantic
    returns the top interval (the full range of possible values) instead of attempting
    to compute bounds. This is a conservative approach that ensures soundness.
    """

    def _eval_expr_on_single_box(
        self, box: BoundedBoxDomain, expr: ExprNode
    ) -> BoundedIntervalDomain:
        """
        Evaluate expression to a single interval under a single box.

        If the expression contains a non-linear operation, return the top interval.
        Otherwise, delegate to the parent class for standard interval arithmetic.

        Args:
            box: Single BoundedBoxDomain providing variable intervals
            expr: The expression to evaluate

        Returns:
            A bounded interval representing the result, or top if non-linear
        """
        # Check if the expression contains non-linear operations
        if is_nonlinear_operation(expr):
            # Return top interval (full range) for non-linear operations
            common_lo, common_up = self._extract_common_bounds_from_single_box(box)
            return BoundedIntervalDomain(common_lo, common_up, common_lo, common_up)

        # For linear operations, use the parent's standard interval arithmetic
        return super()._eval_expr_on_single_box(box, expr)
