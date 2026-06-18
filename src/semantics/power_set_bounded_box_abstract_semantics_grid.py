#!/usr/bin/env python3

"""
Bounded Box Abstract Semantics with Handelman Strategy

This semantic class handles non-linear operations using Handelman linearization
to compute tighter bounds instead of falling back to top intervals.
"""

from __future__ import annotations

import logging
import time
from itertools import product
from typing import Dict, List, Optional, Sequence, Union

import sympy as sym

from ..domains import (
    BoundedBoxDomain,
    BoundedIntervalDomain,
    PowerSetBoundedBoxDomain,
    PowerSetDomain,
)
from ..nra.bounds import find_lower_upper_bound
from ..nra_detection import get_variables_in_expression, is_nonlinear_operation
from ..parser import BinOpNode, ConditionNode, ExprNode, NumNode, PowersetNode, VarNode
from .power_set_bounded_box_abstract_semantics import PowerSetBoundedBoxAbstractSemantic


class PowerSetBoundedBoxAbstractSemanticWithGrid(PowerSetBoundedBoxAbstractSemantic):
    """
    Abstract semantics using Handelman linearization for non-linear operations.
    """

    def __init__(
        self,
        var_names=None,
        degree=2,
        globals_by_var=None,
        max_guard_box_refinement_count_per_iteration=0,
        max_assertion_refinement_count_per_iteration=0,
        canonicalization=None,
        box_checker=None,
        split_on_largest_dimension_only=False,
    ):
        super().__init__(var_names=var_names, canonicalization=canonicalization)
        self.degree = degree
        self.globals_by_var = globals_by_var or {}
        self.max_guard_box_refinement_count_per_iteration = (
            max_guard_box_refinement_count_per_iteration
        )
        self.max_assertion_refinement_count_per_iteration = (
            max_assertion_refinement_count_per_iteration
        )
        self.box_checker = box_checker
        self.split_on_largest_dimension_only = split_on_largest_dimension_only

    def _expr_to_sympy(self, expr: ExprNode) -> sym.Expr:
        """Convert expression AST to SymPy expression."""
        if isinstance(expr, VarNode):
            return sym.Symbol(expr.name)
        if isinstance(expr, NumNode):
            return sym.S(expr.value)
        if isinstance(expr, BinOpNode):
            left = self._expr_to_sympy(expr.left)
            right = self._expr_to_sympy(expr.right)
            if expr.op == "+":
                return left + right
            elif expr.op == "-":
                return left - right
            elif expr.op == "*":
                return left * right
            elif expr.op == "/":
                return left / right
            elif expr.op == "^" or expr.op == "**":
                return left**right
            else:
                raise ValueError(f"Unknown binary operator: {expr.op}")
        raise TypeError(f"Unsupported expression node: {type(expr).__name__}")

    def _eval_expr_on_single_box(
        self, box: BoundedBoxDomain, expr: ExprNode
    ) -> BoundedIntervalDomain:
        """Evaluate expression using Handelman bounds for non-linear operations."""
        if is_nonlinear_operation(expr):
            try:
                ts = time.time()
                sympy_expr = self._expr_to_sympy(expr)
                expr_vars_names = get_variables_in_expression(expr)

                bounds = []
                for var_name in expr_vars_names:
                    idx = box.var_names.index(var_name)
                    interval = box.intervals[idx]
                    bounds.append([float(interval.lower), float(interval.upper)])

                # Prefer using the external BoxChecker if provided (uses workers/cache).
                try:
                    lower, upper = self.box_checker.compute_bounds(
                        box, sympy_expr, self.degree
                    )
                except Exception:
                    lower = None
                    upper = None

                common_lo, common_up = self._extract_common_bounds_from_single_box(box)

                if lower is None or upper is None:
                    return BoundedIntervalDomain(
                        common_lo, common_up, common_lo, common_up
                    )

                lower = max(min(lower, common_up), common_lo)
                upper = max(min(upper, common_up), common_lo)
                logging.info(
                    f"Handelman bound for expr {expr} on box {box}: [{lower}, {upper}] (timestamp={time.time()-ts:.6f})"
                )
                return BoundedIntervalDomain(lower, upper, common_lo, common_up)

            except Exception:
                common_lo, common_up = self._extract_common_bounds_from_single_box(box)
                return BoundedIntervalDomain(common_lo, common_up, common_lo, common_up)

        return super()._eval_expr_on_single_box(box, expr)

    def _pick_n_largest_boxes(
        self, boxes: List[BoundedBoxDomain], n: int
    ) -> List[BoundedBoxDomain]:
        """Pick N largest boxes by diameter, excluding point boxes."""
        if not boxes or n <= 0:
            return []
        # Filter out point boxes since they cannot be refined further
        non_point_boxes = [b for b in boxes if not b.is_point()]
        if not non_point_boxes:
            return []
        sorted_boxes = sorted(non_point_boxes, key=lambda b: b.diameter(), reverse=True)
        return sorted_boxes[:n]

    def _update_canonicalization(
        self, parent: BoundedBoxDomain, children: List[BoundedBoxDomain], domain
    ):
        """Update canonicalization mapping."""
        if self.canonicalization is not None:
            try:
                mapped_ps = self._construct_powerset(children, domain)
                self.canonicalization.add_mapping(parent, mapped_ps)
            except Exception:
                pass

    def _split_boxes(
        self,
        boxes: List[BoundedBoxDomain],
        num_refinements: int = 1,
        breakpoints: Optional[Dict[int, List[float]]] = None,
    ) -> Dict[BoundedBoxDomain, List[BoundedBoxDomain]]:
        """
        Split each box in the list on all dimensions, creating sub-boxes based on custom breakpoints
        or midpoints if no breakpoints are provided.

        Args:
            boxes: List of boxes to split.
            num_refinements: Number of refinements (currently not used, reserved for future iterative splitting).
            breakpoints: A dictionary mapping dimension indices to lists of breakpoints for splitting.

        Returns:
            Dict mapping each original box to its list of new split boxes.
        """
        split_dict = {}
        for box in boxes:
            if box.is_bottom():
                # Cannot split bottom box
                split_dict[box] = [box]
                continue

            # For each dimension, determine the sub-intervals
            dim_choices = []
            if self.split_on_largest_dimension_only:
                diameters = [
                    float(interval.upper) - float(interval.lower)
                    for interval in box.intervals
                ]
                largest_dim = None
                if any(d > 0 for d in diameters):
                    max_diam = max(diameters)
                    largest_dim = diameters.index(max_diam)

            for dim_idx, interval in enumerate(box.intervals):
                lower = float(interval.lower)
                upper = float(interval.upper)

                if self.split_on_largest_dimension_only:
                    if largest_dim is not None and dim_idx == largest_dim:
                        if upper - lower > 0:
                            if breakpoints and dim_idx in breakpoints:
                                # Use custom breakpoints for this dimension
                                custom_breakpoints = sorted(breakpoints[dim_idx])
                                sub_intervals = []
                                prev = lower
                                for bp in custom_breakpoints:
                                    if prev < bp < upper:
                                        sub_intervals.append((prev, bp))
                                        prev = bp
                                sub_intervals.append((prev, upper))
                            else:
                                # Default to midpoint splitting
                                mid = (lower + upper) / 2.0
                                sub_intervals = [(lower, mid), (mid, upper)]
                            dim_choices.append(sub_intervals)
                        else:
                            dim_choices.append([(lower, upper)])
                    else:
                        dim_choices.append([(lower, upper)])
                else:
                    if upper - lower > 0:
                        if breakpoints and dim_idx in breakpoints:
                            # Use custom breakpoints for this dimension
                            custom_breakpoints = sorted(breakpoints[dim_idx])
                            sub_intervals = []
                            prev = lower
                            for bp in custom_breakpoints:
                                if prev < bp < upper:
                                    sub_intervals.append((prev, bp))
                                    prev = bp
                            sub_intervals.append((prev, upper))
                        else:
                            # Default to midpoint splitting
                            mid = (lower + upper) / 2.0
                            sub_intervals = [(lower, mid), (mid, upper)]
                        dim_choices.append(sub_intervals)
                    else:
                        dim_choices.append([(lower, upper)])

            # Generate all combinations of sub-intervals
            new_boxes = []
            for combo in product(*dim_choices):
                new_intervals = []
                # Use the original box intervals to obtain per-dimension globals
                for dim_idx, (lo, up) in enumerate(combo):
                    orig_iv = box.intervals[dim_idx]
                    new_intervals.append(
                        BoundedIntervalDomain(
                            lo,
                            up,
                            orig_iv.global_lower_bound,
                            orig_iv.global_upper_bound,
                        )
                    )
                new_box = BoundedBoxDomain(
                    tuple(new_intervals),
                    var_names=box.var_names,
                    globals_by_var=box.globals_by_var,
                    parents=(box,),
                )
                new_boxes.append(new_box)

            split_dict[box] = new_boxes
        return split_dict

    def evaluate_guard(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        guard: ConditionNode,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, PowerSetDomain[BoundedBoxDomain]]:
        """
        Evaluate guard with box refinement.

        1. Check all boxes initially
        2. Select N largest unknown boxes, refine them once
        3. Check the 2*N new boxes
        4. Update inside/outside/unknown lists
        5. Distribute: inside+unknown → true, outside+unknown → else
        """
        if (
            not isinstance(domain, PowerSetDomain)
            or domain.base_domain_class is not BoundedBoxDomain
        ):
            raise TypeError("Expected PowerSetDomain over BoundedBoxDomain")

        if domain.is_bottom():
            return {edge["to"]: domain for edge in succ_edges}

        guard_str = getattr(guard, "to_str", lambda: str(guard))()
        logging.debug(f"\n[Guard {guard_str}] ==== Guard Check ====")
        logging.debug(f"[Guard {guard_str}] Guard: {guard_str}")
        logging.debug(f"[Guard {guard_str}] Number of boxes: {len(domain.elements)}")

        # Step 1: Check all boxes
        all_boxes = list(domain.elements)
        results = self.box_checker.check_boxes(
            boxes=all_boxes, condition=guard, handelman_degree=self.degree
        )

        inside_list = []
        outside_list = []
        unknown_list = []

        for idx, (box, result) in enumerate(zip(all_boxes, results)):
            res = result[0] if isinstance(result, tuple) else result
            if res == "inside":
                inside_list.append(box)
                logging.debug(f"[Guard {guard_str}]   Inside box: {str(box)}")
            elif res == "outside":
                outside_list.append(box)
                logging.debug(f"[Guard {guard_str}]   Outside box: {str(box)}")
            else:
                unknown_list.append(box)
                logging.debug(f"[Guard {guard_str}]   Unknown box: {str(box)}")
            logging.debug(f"[Guard {guard_str}] Box {idx+1}/{len(all_boxes)}: {res}")

        logging.debug(
            f"[Guard {guard_str}] Initial: inside={len(inside_list)}, outside={len(outside_list)}, unknown={len(unknown_list)}"
        )

        # Step 2: Select N largest unknown boxes and refine once
        if self.max_guard_box_refinement_count_per_iteration > 0 and unknown_list:
            boxes_to_refine = self._pick_n_largest_boxes(
                unknown_list, self.max_guard_box_refinement_count_per_iteration
            )

            # Split all selected boxes
            split_dict = self._split_boxes(boxes_to_refine, num_refinements=1)
            refined_children = []
            for removed_box, new_boxes in split_dict.items():
                unknown_list = [b for b in unknown_list if b != removed_box]
                refined_children.extend(new_boxes)
                self._update_canonicalization(removed_box, new_boxes, domain)
                logging.info(
                    f"[Guard {guard_str}] Refinement: split {str(removed_box)} into {', '.join(str(box) for box in new_boxes)}"
                )

            # Step 3: Check the refined boxes
            if refined_children:
                logging.debug(
                    f"[Guard {guard_str}] Checking {len(refined_children)} refined boxes..."
                )
                refined_results = self.box_checker.check_boxes(
                    boxes=refined_children,
                    condition=guard,
                    handelman_degree=self.degree,
                )

                # Step 4: Update lists based on refined results
                for child, result in zip(refined_children, refined_results):
                    res = result[0] if isinstance(result, tuple) else result
                    if res == "inside":
                        inside_list.append(child)
                    elif res == "outside":
                        outside_list.append(child)
                    else:
                        unknown_list.append(child)
                    logging.debug(f"[Guard {guard_str}]   Refined box -> {res}")

        logging.info(
            f"[Guard {guard_str}] Final: inside={len(inside_list)}, outside={len(outside_list)}, unknown={len(unknown_list)}"
        )
        total = len(inside_list) + len(outside_list) + len(unknown_list)
        logging.debug(f"[Guard {guard_str}] Total: {total} boxes\n")

        # Step 5: Distribute to branches
        true_boxes = inside_list + unknown_list
        else_boxes = outside_list + unknown_list

        true_domain = self._construct_powerset(true_boxes, domain)
        else_domain = self._construct_powerset(else_boxes, domain)

        if len(succ_edges) == 1:
            return {succ_edges[0]["to"]: true_domain}

        result = {}
        for idx, edge in enumerate(succ_edges):
            if idx == 0:
                result[edge["to"]] = true_domain
            elif idx == 1:
                result[edge["to"]] = else_domain
            else:
                result[edge["to"]] = domain
        return result

    def check_assertion(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        condition: Union[ConditionNode, PowersetNode],
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, PowerSetDomain[BoundedBoxDomain]]:
        """Check assertion and dispatch to specific handlers."""
        if isinstance(condition, ConditionNode):
            return self._check_condition_assertion(domain, condition, node, succ_edges)
        elif isinstance(condition, PowersetNode):
            return self._check_powerset_assertion(domain, condition, node, succ_edges)
        else:
            return {edge["to"]: domain for edge in succ_edges}

    def _check_condition_assertion(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        condition: ConditionNode,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, PowerSetDomain[BoundedBoxDomain]]:
        """
        Check condition assertion with refinement.

        1. Check all boxes initially
        2. Refine N largest unknown boxes (without re-checking)
        3. Forward all boxes to all successors
        """
        if (
            not isinstance(domain, PowerSetDomain)
            or domain.base_domain_class is not BoundedBoxDomain
        ):
            raise TypeError("Expected PowerSetDomain over BoundedBoxDomain")

        if domain.is_bottom():
            return {edge["to"]: domain for edge in succ_edges}

        cond_str = getattr(condition, "to_str", lambda: str(condition))()
        logging.debug(f"\n[Assertion {cond_str}] ==== Assertion Check ====")
        logging.debug(f"[Assertion {cond_str}] Condition: {cond_str}")
        logging.debug(f"[Assertion {cond_str}] Number of boxes: {len(domain.elements)}")

        # Step 1: Check all boxes
        all_boxes = list(domain.elements)
        results = self.box_checker.check_boxes(
            boxes=all_boxes, condition=condition, handelman_degree=self.degree
        )

        inside_list = []
        outside_list = []
        unknown_list = []

        for idx, (box, result) in enumerate(zip(all_boxes, results)):
            res = result[0] if isinstance(result, tuple) else result
            if res == "inside":
                inside_list.append(box)
            elif res == "outside":
                outside_list.append(box)
            else:
                unknown_list.append(box)
            logging.debug(f"[Assertion {cond_str}] Box {idx+1}/{len(all_boxes)}: {res}")

        logging.debug(
            f"[Assertion {cond_str}] Initial: inside={len(inside_list)}, outside={len(outside_list)}, unknown={len(unknown_list)}"
        )

        # Step 2: Refine unknown boxes without re-checking
        if self.max_assertion_refinement_count_per_iteration > 0 and unknown_list:
            boxes_to_refine = self._pick_n_largest_boxes(
                unknown_list, self.max_assertion_refinement_count_per_iteration
            )

            # Pass breakpoints to the splitting logic
            split_dict = self._split_boxes(
                boxes_to_refine, num_refinements=1, breakpoints=None
            )
            for removed_box, new_boxes in split_dict.items():
                unknown_list = [b for b in unknown_list if b != removed_box]
                unknown_list.extend(new_boxes)
                self._update_canonicalization(removed_box, new_boxes, domain)
                logging.info(
                    f"[Assertion {cond_str}] Refined box {str(removed_box)} -> children: {', '.join(str(box) for box in new_boxes)} (not re-checked)"
                )

        logging.info(
            f"[Assertion {cond_str}] Final: inside={len(inside_list)}, outside={len(outside_list)}, unknown={len(unknown_list)}"
        )
        total = len(inside_list) + len(outside_list) + len(unknown_list)
        logging.debug(f"[Assertion {cond_str}] Total: {total} boxes\n")

        # Step 3: Forward all boxes to all successors
        all_result_boxes = inside_list + outside_list + unknown_list
        result_domain = self._construct_powerset(all_result_boxes, domain)
        return {edge["to"]: result_domain for edge in succ_edges}

    def _check_powerset_assertion(
        self,
        domain: PowerSetDomain[BoundedBoxDomain],
        condition: PowersetNode,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, PowerSetDomain[BoundedBoxDomain]]:
        """Check powerset assertion with refinement."""
        if (
            not isinstance(domain, PowerSetDomain)
            or domain.base_domain_class is not BoundedBoxDomain
        ):
            raise TypeError("Expected PowerSetDomain over BoundedBoxDomain")

        if domain.is_bottom():
            return {edge["to"]: domain for edge in succ_edges}

        cond_str = getattr(condition, "to_str", lambda: str(condition))()
        logging.debug(f"\n[Assertion {cond_str}] ==== Powerset Assertion Check ====")
        logging.debug(f"[Assertion {cond_str}] Condition: {cond_str}")
        logging.debug(f"[Assertion {cond_str}] Number of boxes: {len(domain.elements)}")

        # Ensure all boxes in condition.boxes have the correct globals_by_var
        updated_boxes = []
        for box in condition.boxes:
            intervals = [
                (interval.lower.value, interval.upper.value)
                for interval in box.intervals
            ]
            updated_box = BoundedBoxDomain(
                intervals=intervals,
                var_names=self.var_names,
                globals_by_var=self.globals_by_var,
            )
            updated_boxes.append(updated_box)

        condition_powerset = PowerSetBoundedBoxDomain(
            value=updated_boxes,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
        )

        inside_elements, outside_elements, unknown_elements = (
            PowerSetDomain.classify_elements_against_powerset(
                domain.elements, condition_powerset
            )
        )

        for elem in inside_elements:
            logging.debug(f"[Assertion {cond_str}] Inside: {str(elem)}")
        for elem in outside_elements:
            logging.debug(f"[Assertion {cond_str}] Outside: {str(elem)}")
        for elem in unknown_elements:
            logging.debug(f"[Assertion {cond_str}] Unknown: {str(elem)}")

        logging.debug(
            f"[Assertion {cond_str}] Summary: inside={len(inside_elements)}, outside={len(outside_elements)}, unknown={len(unknown_elements)}"
        )

        final_inside = list(inside_elements)
        final_outside = list(outside_elements)
        final_unknown = list(unknown_elements)

        if self.max_assertion_refinement_count_per_iteration > 0 and final_unknown:
            refinements_done = 0

            for r in range(self.max_assertion_refinement_count_per_iteration):
                if not final_unknown:
                    break

                largest = max(final_unknown, key=lambda b: b.diameter())
                try:
                    final_unknown.remove(largest)
                except ValueError:
                    continue

                overlapping_cond = None
                for cond_box in condition_powerset.elements:
                    overlaps = True
                    for i in range(len(self.var_names)):
                        dom_int = largest.intervals[i]
                        cond_int = cond_box.intervals[i]
                        if (
                            dom_int.upper < cond_int.lower
                            or cond_int.upper < dom_int.lower
                        ):
                            overlaps = False
                            break
                    if overlaps:
                        overlapping_cond = cond_box
                        break

                if overlapping_cond is None:
                    final_unknown.append(largest)
                    continue

                # Use breakpoints from the overlapping condition box
                breakpoints = {}
                for i, interval in enumerate(overlapping_cond.intervals):
                    breakpoints[i] = [float(interval.lower), float(interval.upper)]

                # Use the new _split_boxes function for splitting
                split_dict = self._split_boxes([largest], breakpoints=breakpoints)
                new_boxes = split_dict[largest]

                final_unknown.extend(new_boxes)
                self._update_canonicalization(largest, new_boxes, domain)
                refinements_done += 1
                logging.info(
                    f"[Assertion {cond_str}] Refinement {r+1}: split {str(largest)} (diam={largest.diameter():.6g}) into {', '.join(str(box) for box in new_boxes)}"
                )

            logging.debug(
                f"[Assertion {cond_str}] After {refinements_done} refinements: inside={len(final_inside)}, outside={len(final_outside)}, unknown={len(final_unknown)}"
            )

        union_boxes = final_inside + final_outside + final_unknown
        union_domain = self._construct_powerset(union_boxes, domain)
        return {edge["to"]: union_domain for edge in succ_edges}
