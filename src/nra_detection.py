#!/usr/bin/env python3
"""
Non-linear Operation Detection

This module provides utility functions to detect whether an expression
contains non-linear operations (NRA - Non-linear Real Arithmetic).
"""

from typing import Set

from .parser import BinOpNode, ExprNode, NumNode, VarNode


def is_nonlinear_operation(expr: ExprNode) -> bool:
    """
    Determine if an expression contains non-linear operations.

    Non-linear operations include:
    - Multiplication where both operands contain variables
    - Division where the divisor contains a variable
    - Power/exponentiation operations with variable exponents

    Args:
        expr: Expression node to analyze

    Returns:
        True if the expression contains non-linear operations
    """
    if isinstance(expr, NumNode):
        return False

    if isinstance(expr, VarNode):
        return False

    if isinstance(expr, BinOpNode):
        left_has_vars = _contains_variables(expr.left)
        right_has_vars = _contains_variables(expr.right)

        # Multiplication is non-linear if both sides have variables
        if expr.op == "*":
            if left_has_vars and right_has_vars:
                return True

        # Division is non-linear if the divisor has variables
        if expr.op == "/":
            if right_has_vars:
                return True

        # Power/exponentiation is non-linear if exponent has variables
        if expr.op in ("^", "**", "pow"):
            if right_has_vars:
                return True

        # Recursively check operands
        return is_nonlinear_operation(expr.left) or is_nonlinear_operation(expr.right)

    # Unknown node type - conservatively assume it might be non-linear
    return False


def _contains_variables(expr: ExprNode) -> bool:
    """
    Check if an expression contains any variables.

    Args:
        expr: Expression node to analyze

    Returns:
        True if the expression contains at least one variable
    """
    if isinstance(expr, VarNode):
        return True

    if isinstance(expr, NumNode):
        return False

    if isinstance(expr, BinOpNode):
        return _contains_variables(expr.left) or _contains_variables(expr.right)

    # Unknown node type - conservatively assume it might have variables
    return False


def get_variables_in_expression(expr: ExprNode) -> Set[str]:
    """
    Extract all variable names from an expression.

    Args:
        expr: Expression node to analyze

    Returns:
        Set of variable names found in the expression
    """
    if isinstance(expr, VarNode):
        return {expr.name}

    if isinstance(expr, NumNode):
        return set()

    if isinstance(expr, BinOpNode):
        left_vars = get_variables_in_expression(expr.left)
        right_vars = get_variables_in_expression(expr.right)
        return left_vars | right_vars

    return set()
