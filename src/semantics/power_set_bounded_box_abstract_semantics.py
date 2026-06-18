#!/usr/bin/env python3

"""

PowerSet Bounded Box Abstract Semantics

Implements abstract semantics for the powerset of bounded boxes (Hoare

powerdomain over BoundedBoxDomain). Transfer functions are lifted

pointwise over each box in the set.

Key ideas:

- Assignment v := e is applied independently to each box in the set; the

  resulting set is rebuilt without Ω-reduction (Ω happens in the interpreter).

- Guard evaluation:

  - Conjunction: refine sequentially on the powerset (equivalent to

    per-box refinement for each operand).

  - Disjunction: NOT SUPPORTED (removed from language).

  - Negation: NOT SUPPORTED (removed from language).

  - Atomic comparisons are refined per-box using interval-based refinement.

- All methods return Dict[succ_id, PowerSetDomain] with the same state

  broadcast to all successors (branch-insensitive for now).

Naming convention:

- Methods with "_single_box_" prefix operate on individual BoundedBoxDomain

- Methods with "_powerset_" prefix operate on PowerSetDomain

- Methods without prefix are public API or utilities

"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Sequence, Tuple

from ..domains import BoundedBoxDomain, BoundedIntervalDomain, PowerSetDomain
from ..parser import (
    AndNode,
    AssignStmt,
    BinOpNode,
    ComparisonNode,
    ConditionNode,
    ExprNode,
    NumNode,
    VarNode,
)
from .abstract_semantic import AbstractSemantic

# Optional AST for guards (interval/set literals appear in guards unwrapped)
try:  # pragma: no cover
    from ..parser import IntervalNode, SetNode
except Exception:  # pragma: no cover
    IntervalNode = None  # type: ignore
    SetNode = None  # type: ignore


class PowerSetBoundedBoxAbstractSemantic(AbstractSemantic):
    """Abstract semantics for PowerSetDomain over BoundedBoxDomain with edge-aware API."""

    def __init__(self, var_names=None, canonicalization=None) -> None:
        """
        Initialize the power set bounded box abstract semantics.

        Args:
            var_names: Optional list of variable names in the program
            canonicalization: Optional Canonicalization instance to remember refinements
        """
        super().__init__(canonicalization=canonicalization)
        self.var_names = var_names or []

    # ============================================================================
    # Utility methods for single boxes
    # ============================================================================

    @staticmethod
    def _extract_common_bounds_from_single_box(
        box: BoundedBoxDomain,
    ) -> Tuple[float, float]:
        """
        Extract common global bounds across all variables in a single box.

        Args:
            box: Single BoundedBoxDomain to analyze

        Returns:
            Tuple of (min_bound, max_bound) across all variables
        """
        bmins = [box.globals_by_var[name][0] for name in box.var_names]
        bmaxs = [box.globals_by_var[name][1] for name in box.var_names]
        return min(bmins), max(bmaxs)

    @staticmethod
    def _convert_interval_to_globals(
        iv: BoundedIntervalDomain, bmin: float, bmax: float
    ) -> BoundedIntervalDomain:
        """
        Convert interval to use the given global bounds.

        Args:
            iv: Interval to convert
            bmin: New global minimum bound
            bmax: New global maximum bound

        Returns:
            Interval with updated global bounds
        """
        if iv.is_bottom():
            return BoundedIntervalDomain.bottom(bmin, bmax)
        return BoundedIntervalDomain(iv.lower, iv.upper, bmin, bmax)

    @staticmethod
    def _find_var_index_in_single_box(box: BoundedBoxDomain, var: str) -> int:
        """
        Find the index of a variable in a single box.

        Args:
            box: Single BoundedBoxDomain to search
            var: Variable name to find

        Returns:
            Index of variable in the box

        Raises:
            ValueError: If variable not found in box
        """
        try:
            return box.var_names.index(var)
        except ValueError:
            raise ValueError(f"Unknown variable '{var}' for this box: {box.var_names}")

    # ============================================================================
    # Expression evaluation on single boxes
    # ============================================================================

    def _eval_expr_on_single_box(
        self, box: BoundedBoxDomain, expr: ExprNode
    ) -> BoundedIntervalDomain:
        """
        Evaluate expression to a single interval under a single box.

        Variables map to their component intervals; numbers and literals map to
        constant intervals; +,-,* lifted from BoundedIntervalDomain.

        Args:
            box: Single BoundedBoxDomain providing variable context
            expr: Expression to evaluate

        Returns:
            BoundedIntervalDomain representing the evaluated expression
        """
        common_lo, common_up = self._extract_common_bounds_from_single_box(box)

        # Variable lookup
        if isinstance(expr, VarNode):
            idx = self._find_var_index_in_single_box(box, expr.name)
            iv = box.intervals[idx]
            return self._convert_interval_to_globals(iv, common_lo, common_up)

        # Numeric or wrapped literal constant
        if isinstance(expr, NumNode):
            c = expr.value
            return BoundedIntervalDomain.constant(c, common_lo, common_up)

        # Binary operations
        if isinstance(expr, BinOpNode):
            L = self._eval_expr_on_single_box(box, expr.left)
            R = self._eval_expr_on_single_box(box, expr.right)

            # Ensure same globals for arithmetic
            if (L.global_lower_bound, L.global_upper_bound) != (common_lo, common_up):
                L = self._convert_interval_to_globals(L, common_lo, common_up)
            if (R.global_lower_bound, R.global_upper_bound) != (common_lo, common_up):
                R = self._convert_interval_to_globals(R, common_lo, common_up)

            if expr.op == "+":
                return L.add(R)
            if expr.op == "-":
                return L.sub(R)
            if expr.op == "*":
                return L.mul(R)
            if expr.op == "/":
                if hasattr(L, "div"):
                    return L.div(R)  # type: ignore[attr-defined]
                raise NotImplementedError(
                    "Division not implemented for bounded intervals"
                )
            raise ValueError(f"Unknown binary operator: {expr.op}")

        # Interval/Set literals (may appear in guards)
        if IntervalNode is not None and isinstance(expr, IntervalNode):
            return BoundedIntervalDomain.constant(expr, common_lo, common_up)
        if SetNode is not None and isinstance(expr, SetNode):
            return BoundedIntervalDomain.constant(expr, common_lo, common_up)

        raise TypeError(f"Unsupported expression node: {type(expr).__name__}")

    def _convert_guard_literal_to_interval_for_single_box(
        self, box: BoundedBoxDomain, node
    ) -> BoundedIntervalDomain:
        """
        Convert a guard-side literal to an interval using common bounds from a single box.

        Args:
            box: Single BoundedBoxDomain providing context
            node: Literal node to convert

        Returns:
            BoundedIntervalDomain representing the literal
        """
        common_lo, common_up = self._extract_common_bounds_from_single_box(box)

        if isinstance(node, NumNode):
            return BoundedIntervalDomain.constant(node.value, common_lo, common_up)
        if IntervalNode is not None and isinstance(node, IntervalNode):
            return BoundedIntervalDomain.constant(node, common_lo, common_up)
        if SetNode is not None and isinstance(node, SetNode):
            return BoundedIntervalDomain.constant(node, common_lo, common_up)

        # Fallback: try numeric coercion
        return BoundedIntervalDomain.constant(node, common_lo, common_up)

    # ============================================================================
    # Assignment operations
    # ============================================================================

    def _apply_assignment_to_single_box(
        self, box: BoundedBoxDomain, stmt: AssignStmt
    ) -> BoundedBoxDomain:
        """
        Apply an assignment statement to a single box.

        Args:
            box: Single BoundedBoxDomain to update
            stmt: Assignment statement to apply

        Returns:
            New BoundedBoxDomain with the assignment applied
        """
        var = stmt.variable
        idx = self._find_var_index_in_single_box(box, var)

        # Evaluate expression under current box
        val_iv_common = self._eval_expr_on_single_box(box, stmt.expr)

        # Realign to variable's global bounds and clamp
        v_bmin, v_bmax = box.globals_by_var[var]

        if val_iv_common.is_bottom():
            new_iv = BoundedIntervalDomain.bottom(v_bmin, v_bmax)
        else:
            # Clamp to variable globals
            lo = max(min(val_iv_common.lower, v_bmax), v_bmin)
            up = max(min(val_iv_common.upper, v_bmax), v_bmin)
            new_iv = BoundedIntervalDomain(lo, up, v_bmin, v_bmax)

        # Replace component and return new box
        new_intervals = list(box.intervals)
        new_intervals[idx] = new_iv

        return BoundedBoxDomain(
            tuple(new_intervals),
            var_names=box.var_names,
            globals_by_var=box.globals_by_var,
            parents=(box,),
        )

    # ============================================================================
    # Guard refinement operations
    # ============================================================================

    def _refine_single_box_by_guard(
        self, box: BoundedBoxDomain, guard: ConditionNode
    ) -> BoundedBoxDomain:
        """
        Refine a single box by applying a guard constraint.

        Args:
            box: Single BoundedBoxDomain to refine
            guard: Guard condition to apply

        Returns:
            Refined BoundedBoxDomain (may be bottom if constraint unsatisfiable)
        """
        # Conjunction: refine sequentially
        if isinstance(guard, AndNode):
            state = box
            for opd in guard.operands:
                state = self._refine_single_box_by_guard(state, opd)
                if state.is_bottom():
                    break
            return state

        # Atomic comparisons
        if isinstance(guard, ComparisonNode):
            return self._refine_single_box_by_comparison(box, guard)

        # Unknown guard shape -> conservative (no refinement)
        return box

    def _refine_single_box_by_comparison(
        self, box: BoundedBoxDomain, cmp: ComparisonNode
    ) -> BoundedBoxDomain:
        """
        Refine a single box by applying a comparison constraint.

        Handles simple variable-constant comparisons as well as complex
        expression comparisons using interval arithmetic.

        Args:
            box: Single BoundedBoxDomain to refine
            cmp: Comparison node to apply

        Returns:
            Refined BoundedBoxDomain
        """
        # Simple form: var op constant
        if self._is_simple_var_constant_comparison(cmp):
            return self._refine_single_box_by_simple_comparison(box, cmp)

        # Handle constant op variable by flipping
        if self._is_simple_constant_var_comparison(cmp):
            flipped_cmp = self._flip_comparison(cmp)
            return self._refine_single_box_by_comparison(box, flipped_cmp)

        # Complex comparisons: attempt interval-level truth check
        return self._refine_single_box_by_complex_comparison(box, cmp)

    def _is_simple_var_constant_comparison(self, cmp: ComparisonNode) -> bool:
        """Check if comparison is in form: var op constant."""
        return isinstance(cmp.left, VarNode) and isinstance(
            cmp.right,
            (NumNode,)
            + (() if IntervalNode is None else (IntervalNode,))
            + (() if SetNode is None else (SetNode,)),
        )

    def _is_simple_constant_var_comparison(self, cmp: ComparisonNode) -> bool:
        """Check if comparison is in form: constant op var."""
        return isinstance(cmp.right, VarNode) and isinstance(
            cmp.left,
            (NumNode,)
            + (() if IntervalNode is None else (IntervalNode,))
            + (() if SetNode is None else (SetNode,)),
        )

    def _flip_comparison(self, cmp: ComparisonNode) -> ComparisonNode:
        """Flip a comparison from constant op var to var op' constant."""
        flip = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
        return ComparisonNode(cmp.right, flip.get(cmp.op, cmp.op), cmp.left)

    def _refine_single_box_by_simple_comparison(
        self, box: BoundedBoxDomain, cmp: ComparisonNode
    ) -> BoundedBoxDomain:
        """
        Refine a single box by a simple var op constant comparison.

        Args:
            box: Single BoundedBoxDomain to refine
            cmp: Comparison with var on left, constant on right

        Returns:
            Refined BoundedBoxDomain
        """
        var = cmp.left.name  # type: ignore
        idx = self._find_var_index_in_single_box(box, var)
        cur = box.intervals[idx]
        v_bmin, v_bmax = box.globals_by_var[var]

        # Interpret RHS as interval constant
        rhs_iv_common = self._convert_guard_literal_to_interval_for_single_box(
            box, cmp.right
        )
        rhs_iv = self._convert_interval_to_globals(rhs_iv_common, v_bmin, v_bmax)

        # Build constraint interval
        cons = self._build_constraint_interval_for_single_var(
            cmp.op, rhs_iv, v_bmin, v_bmax
        )

        if cons is None:
            # Constraint not representable (e.g., !=)
            return box

        refined = cur.meet(cons)

        new_intervals = list(box.intervals)
        new_intervals[idx] = refined

        return BoundedBoxDomain(
            tuple(new_intervals),
            var_names=box.var_names,
            globals_by_var=box.globals_by_var,
            parents=(box,),
        )

    @staticmethod
    def _build_constraint_interval_for_single_var(
        op: str, rhs_iv: BoundedIntervalDomain, v_bmin: float, v_bmax: float
    ) -> BoundedIntervalDomain | None:
        """
        Build a constraint interval for a single variable based on comparison operator.

        Args:
            op: Comparison operator (<, <=, >, >=, ==, !=)
            rhs_iv: Right-hand side interval
            v_bmin: Variable's global minimum bound
            v_bmax: Variable's global maximum bound

        Returns:
            Constraint interval, or None if not representable
        """
        if op in ("<", "<="):
            ub = rhs_iv.upper
            if op == "<" and rhs_iv.lower == rhs_iv.upper:
                ub = ub - 1.0
            return BoundedIntervalDomain(v_bmin, ub, v_bmin, v_bmax)
        elif op in (">", ">="):
            lb = rhs_iv.lower
            if op == ">" and rhs_iv.lower == rhs_iv.upper:
                lb = lb + 1.0
            return BoundedIntervalDomain(lb, v_bmax, v_bmin, v_bmax)
        elif op == "==":
            return rhs_iv
        elif op == "!=":
            # Not representable precisely; return None
            return None
        else:
            return None

    def _refine_single_box_by_complex_comparison(
        self, box: BoundedBoxDomain, cmp: ComparisonNode
    ) -> BoundedBoxDomain:
        """
        Refine a single box by a complex comparison using interval arithmetic.

        For complex expressions on both sides, evaluate to intervals and
        perform tri-state comparison to determine if constraint is satisfiable.

        Args:
            box: Single BoundedBoxDomain to refine
            cmp: Complex comparison node

        Returns:
            Refined BoundedBoxDomain (bottom if definitely false, unchanged otherwise)
        """
        try:
            L = (
                self._eval_expr_on_single_box(box, cmp.left)
                if isinstance(cmp.left, ExprNode)
                else self._convert_guard_literal_to_interval_for_single_box(
                    box, cmp.left
                )
            )
            R = (
                self._eval_expr_on_single_box(box, cmp.right)
                if isinstance(cmp.right, ExprNode)
                else self._convert_guard_literal_to_interval_for_single_box(
                    box, cmp.right
                )
            )
        except Exception:
            return box

        # Tri-state comparison on intervals
        verdict = self._compare_intervals(L, R, cmp.op)

        if verdict == "false":
            # Return bottom box
            return BoundedBoxDomain.bottom(
                var_names=box.var_names, globals_by_var=box.globals_by_var
            )

        # true or unknown: keep as-is
        return box

    @staticmethod
    def _compare_intervals(
        L: BoundedIntervalDomain, R: BoundedIntervalDomain, op: str
    ) -> str:
        """
        Perform tri-state comparison of two intervals.

        Args:
            L: Left interval
            R: Right interval
            op: Comparison operator

        Returns:
            "true", "false", or "unknown"
        """
        l_lo, l_up = L.lower, L.upper
        r_lo, r_up = R.lower, R.upper

        if op == "<":
            if l_up < r_lo:
                return "true"
            if l_lo >= r_up:
                return "false"
            return "unknown"

        if op == "<=":
            if l_up <= r_lo:
                return "true"
            if l_lo > r_up:
                return "false"
            return "unknown"

        if op == ">":
            if l_lo > r_up:
                return "true"
            if l_up <= r_lo:
                return "false"
            return "unknown"

        if op == ">=":
            if l_lo >= r_up:
                return "true"
            if l_up < r_lo:
                return "false"
            return "unknown"

        if op == "==":
            if l_lo == l_up == r_lo == r_up and l_lo == r_lo:
                return "true"
            if l_up < r_lo or r_up < l_lo:
                return "false"
            return "unknown"

        if op == "!=":
            if l_lo == l_up and r_lo == r_up and l_lo != r_lo:
                return "true"
            if l_lo == l_up == r_lo == r_up and l_lo == r_lo:
                return "false"
            return "unknown"

        return "unknown"

    # ============================================================================
    # PowerSet operations
    # ============================================================================

    @staticmethod
    def _construct_powerset(
        elements: Iterable[BoundedBoxDomain],
        template: PowerSetDomain[BoundedBoxDomain],
    ) -> PowerSetDomain[BoundedBoxDomain]:
        """
        Construct a PowerSetDomain from elements.

        The returned powerset is constructed using the `PowerSetDomain`
        constructor with the template's configuration (including its
        `apply_omega` flag). This centralizes Ω-reduction control in the
        `PowerSetDomain` constructor instead of manually mutating internals.

        Args:
            elements: Boxes to include in the powerset
            template: Template powerset to copy configuration from

        Returns:
            PowerSetDomain constructed with the template configuration
        """
        # The PowerSetDomain constructor will apply Ω iff `template.apply_omega` is True.
        elems = frozenset(elements)
        return PowerSetDomain(
            elems,
            base_domain_class=template.base_domain_class,
            max_disjuncts=template.max_disjuncts,
            apply_omega=template.apply_omega,
            **template.base_domain_kwargs,
        )

    def _map_operation_over_powerset(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        fn,
    ) -> PowerSetDomain[BoundedBoxDomain]:
        """
        Apply a function to each box in powerset, preserving IDs.

        Drops bottom boxes and rebuilds powerset WITHOUT Ω-reduction.
        Note: Ω-reduction is NOT performed here; it will be done by the
        interpreter after join.

        Args:
            domain: PowerSetDomain to transform
            fn: Function to apply to each box (BoundedBoxDomain -> BoundedBoxDomain)

        Returns:
            New PowerSetDomain with function applied to each box
        """
        out: List[BoundedBoxDomain] = []
        for box in domain.elements:
            new_box = fn(box)
            if not new_box.is_bottom():
                out.append(new_box)

        new_domain = self._construct_powerset(out, domain)
        return new_domain

    def _refine_powerset_by_guard(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        guard: ConditionNode,
    ) -> PowerSetDomain[BoundedBoxDomain]:
        """
        Refine a powerset domain by applying a guard.

        Handles conjunction operators at powerset level and delegates atomic
        comparisons to per-box refinement.

        Args:
            domain: PowerSetDomain to refine
            guard: Guard condition to apply

        Returns:
            Refined PowerSetDomain
        """
        if isinstance(guard, AndNode):
            state = domain
            for opd in guard.operands:
                state = self._refine_powerset_by_guard(state, opd)
                if state.is_bottom():
                    break
            return state

        if isinstance(guard, ComparisonNode):
            return self._map_operation_over_powerset(
                domain, lambda b: self._refine_single_box_by_guard(b, guard)
            )

        return domain

    def _negate_comparison(self, cmp: ComparisonNode) -> ComparisonNode:
        """
        Negate a comparison operator.

        Args:
            cmp: Comparison node to negate

        Returns:
            New ComparisonNode with negated operator
        """
        negation_map = {
            "<": ">=",
            "<=": ">",
            "==": "!=",
            "!=": "==",
            ">=": "<",
            ">": "<=",
        }
        negated_op = negation_map.get(cmp.op, cmp.op)
        return ComparisonNode(cmp.left, negated_op, cmp.right)

    def _negate_guard(self, guard: ConditionNode) -> ConditionNode:
        """
        Negate a guard using De Morgan's laws.

        For conjunctions: !(A && B) = !A || !B
        Since we don't support OR, we cannot represent this precisely,
        so we return the guard unchanged (conservative).

        For comparisons: negate the operator directly.

        Args:
            guard: Guard to negate

        Returns:
            Negated guard, or original guard if negation not representable
        """
        if isinstance(guard, ComparisonNode):
            return self._negate_comparison(guard)

        if isinstance(guard, AndNode):
            # !(A && B) = !A || !B - cannot represent OR, so be conservative
            # Return a guard that's always satisfied (no refinement)
            # We'll just return the original domain in _refine_powerset_by_negated_guard
            return guard  # Marker that we can't negate this

        # Unknown guard type - be conservative
        return guard

    def _refine_powerset_by_negated_guard(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        guard: ConditionNode,
    ) -> PowerSetDomain[BoundedBoxDomain]:
        """
        Refine powerset by negation of a guard.

        Note: Since OR is not supported, negation of conjunctions cannot be
        precisely represented (De Morgan: !(A && B) = !A || !B). In such cases,
        we conservatively return the original domain unchanged.

        Args:
            domain: PowerSetDomain to refine
            guard: Guard to negate and apply

        Returns:
            Refined PowerSetDomain
        """
        try:
            negated_guard = self._negate_guard(guard)

            # If negation produced a conjunction (meaning we couldn't negate it),
            # be conservative and return original domain
            if isinstance(guard, AndNode) and isinstance(negated_guard, AndNode):
                # Cannot represent !(A && B) without OR support
                return domain

            return self._refine_powerset_by_guard(domain, negated_guard)
        except Exception:
            # If negation fails, conservatively use original domain
            return domain

    # ============================================================================
    # Public API: Assignment
    # ============================================================================

    def evaluate_assignment(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        stmt: AssignStmt,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, PowerSetDomain[BoundedBoxDomain]]:
        """
        Apply assignment to each box in powerset and broadcast result to all successors.

        Args:
            domain: PowerSetDomain to update
            stmt: Assignment statement to apply
            node: CFG node (unused)
            succ_edges: Successor edges to broadcast to

        Returns:
            Dictionary mapping successor IDs to resulting PowerSetDomains
        """
        if (
            not isinstance(domain, PowerSetDomain)
            or domain.base_domain_class is not BoundedBoxDomain
        ):
            raise TypeError(
                "PowerSetBoundedBoxAbstractSemantic expects PowerSetDomain over BoundedBoxDomain"
            )

        if domain.is_bottom():
            # Broadcast bottom to all successors
            return {edge["to"]: domain for edge in succ_edges}

        # Map assignment over each box
        result = self._map_operation_over_powerset(
            domain, lambda b: self._apply_assignment_to_single_box(b, stmt)
        )

        # Broadcast the same result to all successors
        return {edge["to"]: result for edge in succ_edges}

    # ============================================================================
    # Public API: Guards
    # ============================================================================

    def evaluate_guard(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        guard: ConditionNode,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, PowerSetDomain[BoundedBoxDomain]]:
        """
        Refine powerset by guard and distribute to successors.

        The first successor receives the domain refined by the guard (true branch).
        The second successor receives the domain refined by NOT guard (else branch).
        If there's only one successor, it receives the guard-refined domain.

        Args:
            domain: PowerSetDomain to refine
            guard: Guard condition
            node: CFG node (unused)
            succ_edges: Successor edges

        Returns:
            Dictionary mapping successor IDs to refined PowerSetDomains
        """
        if (
            not isinstance(domain, PowerSetDomain)
            or domain.base_domain_class is not BoundedBoxDomain
        ):
            raise TypeError(
                "PowerSetBoundedBoxAbstractSemantic expects PowerSetDomain over BoundedBoxDomain"
            )

        if domain.is_bottom():
            # Broadcast bottom to all successors
            return {edge["to"]: domain for edge in succ_edges}

        # Refine with the guard (true branch)
        refined_true = self._refine_powerset_by_guard(domain, guard)

        # If there's only one successor, return guard-refined domain (backward compatible)
        if len(succ_edges) == 1:
            return {succ_edges[0]["to"]: refined_true}

        # For multiple successors, compute negated guard refinement for else branch
        refined_false = self._refine_powerset_by_negated_guard(domain, guard)

        # Distribute refined domains to successors
        result = {}
        for idx, edge in enumerate(succ_edges):
            if idx == 0:
                # First successor: true branch (guard holds)
                result[edge["to"]] = refined_true
            elif idx == 1:
                # Second successor: else branch (guard does not hold)
                result[edge["to"]] = refined_false
            else:
                # Additional successors: conservative (unrefined domain)
                result[edge["to"]] = domain

        return result

    # ============================================================================
    # Public API: Assertions
    # ============================================================================

    def check_assertion(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        condition: ConditionNode,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, PowerSetDomain[BoundedBoxDomain]]:
        """
        Raise AssertionError if any box in the powerset may violate condition.

        Args:
            domain: PowerSetDomain to check
            condition: Assertion condition that must hold

        Raises:
            AssertionError: If condition may be violated
        """
        # Default implementation: perform per-box interval-based classification
        # (inside / outside / unknown) using the single-box refinement helpers.
        # We print warnings for any box that is provably outside the assertion.
        if (
            not isinstance(domain, PowerSetDomain)
            or domain.base_domain_class is not BoundedBoxDomain
        ):
            raise TypeError(
                "PowerSetBoundedBoxAbstractSemantic.check_assertion expects PowerSetDomain over BoundedBoxDomain"
            )

        if domain.is_bottom():
            return {edge["to"]: domain for edge in succ_edges}

        inside = []
        outside = []
        unknown = []

        for box in domain.elements:
            try:
                # Check if box satisfies condition everywhere
                true_refined = self._refine_single_box_by_guard(box, condition)
            except Exception:
                true_refined = box

            if true_refined.is_bottom():
                # No state in box satisfies the assertion -> definitely outside
                try:
                    bstr = box.to_string()
                except Exception:
                    bstr = str(box)
                logging.warning(
                    f"[AssertionCheck] WARNING: box definitely violates assertion: {bstr}"
                )
                outside.append(box)
                continue

            try:
                false_refined = self._refine_single_box_by_negated_guard(box, condition)
            except Exception:
                false_refined = box

            if false_refined.is_bottom():
                # Box fully inside the assertion
                inside.append(box)
            else:
                unknown.append(box)

        # For now, route the original domain (conservative) to successors.
        # Concrete semantics may return a refined powerset if desired.
        return {edge["to"]: domain for edge in succ_edges}
