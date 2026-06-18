#!/usr/bin/env python3
"""
PowerSet Abstract Domain

This module implements a powerset abstract domain that lifts any base abstract domain
to allow finite disjunctions of elements. This enables more precise analysis through
disjunctive reasoning while maintaining the abstract interpretation framework.

The powerset domain ℘(D) over a base domain D consists of finite sets of elements
from D, with operations lifted element-wise from the base domain.
"""

import logging
import math
from multiprocessing import Pool, cpu_count
from typing import (
    FrozenSet,
    Generic,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    Union,
)

from .abstract_domain import AbstractDomain
from .bounded_box_domain import BoundedBoxDomain
from .bounded_box_domain import BoundsType as BoxBoundsType
from .bounded_interval_domain import BoundedIntervalDomain

# Optional AST types
try:  # pragma: no cover
    from ..parser import (
        BoxNode,
        IntervalNode,
        NumNode,
        PowersetNode,
        SetNode,
        VarDeclStmt,
        VarsDeclStmt,
    )
except Exception:  # pragma: no cover
    IntervalNode = None  # type: ignore
    SetNode = None  # type: ignore
    NumNode = None  # type: ignore
    BoxNode = None  # type: ignore
    PowersetNode = None  # type: ignore
    VarsDeclStmt = None  # type: ignore
    VarDeclStmt = None  # type: ignore

T = TypeVar("T", bound=AbstractDomain)


def _parallel_meet_with_elem1(elem1, other_elements):
    """Helper function for parallel narrowing: compute meets of elem1 with all other_elements."""
    results = []
    for elem2 in other_elements:
        narrowed_elem = elem1.meet(elem2)
        if narrowed_elem is not None and not narrowed_elem.is_bottom():
            results.append(narrowed_elem)
    return results


def _meet_box_task(cand_box):
    """
    Worker task to meet a single box with its parents.
    If no parents exist, returns the box unchanged and logs a warning.

    Args:
        cand_box: The candidate BoundedBoxDomain to process.

    Returns:
        List[BoundedBoxDomain]: A list containing the met boxes, or the original box if no parents.
    """
    if cand_box.is_bottom():
        return []

    results = []

    # 1. Parent-Guided Meet
    if hasattr(cand_box, "parents") and cand_box.parents:
        parent_found = False
        for parent in cand_box.parents:
            if parent.is_bottom():
                continue

            parent_found = True
            # Use meet() for narrowing intersection
            met_box = cand_box.meet(parent)
            if not met_box.is_bottom():
                results.append(met_box)
            else:
                results.append(cand_box)

        # If parents existed but all meets were bottom, keep the child
        if parent_found and not results:
            results.append(cand_box)

    # 2. Missing Parents (Warning Case)
    else:
        # Keep box as is and warn
        logging.warning(
            f"Narrowing (via meet) skipped for box (no parents): {cand_box}"
        )
        results.append(cand_box)

    return results


class PowerSetDomain(AbstractDomain, Generic[T]):
    """
    PowerSet abstract domain that wraps an underlying abstract domain.

    This domain represents finite sets of abstract elements from the base domain,
    enabling disjunctive analysis. Operations are lifted from the base domain by
    applying them element-wise and reducing the result to maintain non-redundancy.

    Attributes:
        elements: A frozen set of base domain elements
        base_domain_class: The class of the underlying domain for creating new instances
        max_disjuncts: Maximum number of disjuncts to maintain (for complexity control), None for infinite
    """

    def __init__(
        self,
        elements: Optional[Union[Set[T], FrozenSet[T], T, list]] = None,
        base_domain_class: Optional[type] = None,
        max_disjuncts: Optional[int] = None,
        apply_omega: bool = True,
        **base_domain_kwargs,
    ):
        """
        Initialize a PowerSet domain element.

        Args:
            elements: Initial set of base domain elements, can be:
                - None: creates bottom element
                - AbstractDomain instance: single element
                - Set/FrozenSet of AbstractDomain: multiple elements
                - [a, b]: single interval [a, b] (requires base_domain_class)
                - [[a1, b1], [a2, b2], ...]: multiple intervals (requires base_domain_class)
                - AST literals: IntervalNode, SetNode, or NumNode wrapping these
            base_domain_class: The class of the underlying abstract domain
            max_disjuncts: Maximum number of disjuncts before applying hull operation, None for infinite
            **base_domain_kwargs: Additional keyword arguments to pass to the base domain constructor
                (e.g., global_lower_bound and global_upper_bound for BoundedIntervalDomain)

        Raises:
            ValueError: If the provided elements contain redundancy (bottom elements or subsumed elements)

        Examples:
            >>> PowerSetDomain(None, IntervalDomain)  # Bottom
            >>> PowerSetDomain([1, 5], IntervalDomain)  # Single interval [1, 5]
            >>> PowerSetDomain([[1, 5], [10, 15]], IntervalDomain)  # Two intervals
            >>> PowerSetDomain([1, 5], BoundedIntervalDomain, global_lower_bound=-100, global_upper_bound=100)
        """
        self.max_disjuncts = max_disjuncts
        self.base_domain_class = base_domain_class
        self.base_domain_kwargs = base_domain_kwargs
        # Whether to automatically apply the Ω operator (remove redundancies)
        # If False, the domain will preserve redundant elements and skip reductions.
        self.apply_omega = apply_omega

        # Normalize AST literal inputs
        elements = self._normalize_elements(elements)

        if elements is None:
            # Bottom element: empty set
            self._elements: FrozenSet[T] = frozenset()
        elif isinstance(elements, list):
            # List input: either [a, b] or [[a1, b1], [a2, b2], ...]
            if base_domain_class is None:
                raise ValueError(
                    "base_domain_class must be provided when using list input"
                )
            self._elements = self._parse_list_input(elements, base_domain_class)
        elif isinstance(elements, AbstractDomain):
            # Single element wrapped in a set
            self._elements = frozenset([elements])
        elif isinstance(elements, (set, frozenset)):
            # Set of elements
            self._elements = frozenset(elements)
        else:
            raise TypeError(f"Invalid type for elements: {type(elements)}")

        # Normalize to canonical, non-redundant representation (Ω operator)
        if self.apply_omega:
            self._elements = self._omega(self._elements)

    def _normalize_elements(self, elements):
        """
        Convert AST literal inputs into base domain elements when possible.
        Supports:
        - elements being IntervalNode/SetNode/NumNode that carry AST literals
        - list inputs remain as-is for existing parsing path
        """
        if elements is None:
            return None

        # If AST literal passed directly, convert via base domain class constant()
        if self.base_domain_class is not None:
            # Support plain numeric constants directly
            if isinstance(elements, (int, float)):
                return self.base_domain_class.constant(
                    elements, **self.base_domain_kwargs
                )

            # Helper to convert a single AST literal or number to a base element(s)
            def elem_to_base_set(elem):
                # NumNode may wrap IntervalNode/SetNode due to parser for assignments
                if NumNode is not None and isinstance(elem, NumNode):
                    inner = elem.value
                    # If NumNode wraps a SetNode, expand into multiple base elements
                    if SetNode is not None and isinstance(inner, SetNode):
                        return {
                            self.base_domain_class.constant(
                                e, **self.base_domain_kwargs
                            )
                            for e in inner.elements
                        }
                    # Otherwise, treat as a single constant (number or IntervalNode)
                    return {
                        self.base_domain_class.constant(
                            inner, **self.base_domain_kwargs
                        )
                    }

                # Interval literal -> single base element
                if IntervalNode is not None and isinstance(elem, IntervalNode):
                    return {
                        self.base_domain_class.constant(elem, **self.base_domain_kwargs)
                    }

                # Set literal -> expand to multiple base elements
                if SetNode is not None and isinstance(elem, SetNode):
                    return {
                        self.base_domain_class.constant(e, **self.base_domain_kwargs)
                        for e in elem.elements
                    }

                # Box literal -> single base element
                if BoxNode is not None and isinstance(elem, BoxNode):
                    return {
                        self.base_domain_class.constant(elem, **self.base_domain_kwargs)
                    }

                # Already base element or list input (defer)
                return {elem}

            # Handle a single AST literal directly
            if NumNode is not None and isinstance(elements, NumNode):
                base_set = elem_to_base_set(elements)
                # If multiple, return as a python set for direct powerset construction
                return set(base_set)
            if IntervalNode is not None and isinstance(elements, IntervalNode):
                return next(iter(elem_to_base_set(elements)))
            if SetNode is not None and isinstance(elements, SetNode):
                return set(elem_to_base_set(elements))

            # Box and Powerset literals for box domains
            if BoxNode is not None and isinstance(elements, BoxNode):
                return self.base_domain_class.constant(
                    elements, **self.base_domain_kwargs
                )
            if PowersetNode is not None and isinstance(elements, PowersetNode):
                return {
                    self.base_domain_class.constant(b, **self.base_domain_kwargs)
                    for b in elements.boxes
                }

            # Collection of AST literals -> flatten into a set of base elements
            if isinstance(elements, (list, set, frozenset)):
                # Leave list of numeric pairs [a,b] to existing path
                if elements and all(not isinstance(x, (list, tuple)) for x in elements):
                    base_union: Set[T] = set()
                    for x in elements:
                        base_union.update(elem_to_base_set(x))
                    return base_union

        return elements

    @property
    def elements(self) -> FrozenSet[T]:
        """Get the set of base domain elements"""
        return self._elements

    @staticmethod
    def _is_single_interval(obj) -> bool:
        """Check if object is a single interval [a, b]"""
        if not isinstance(obj, list):
            return False
        if len(obj) != 2:
            return False
        # Check if both elements are numbers (not lists)
        return all(isinstance(x, (int, float)) for x in obj)

    def _parse_list_input(
        self, elements: list, base_domain_class: type
    ) -> FrozenSet[T]:
        """
        Parse list input and convert to frozenset of domain elements.

        Args:
            elements: Either [a, b] for single interval or [[a1, b1], [a2, b2], ...] for multiple
            base_domain_class: The domain class to instantiate

        Returns:
            FrozenSet of domain elements
        """
        if self._is_single_interval(elements):
            # Single interval: [a, b]
            interval = base_domain_class(
                elements[0], elements[1], **self.base_domain_kwargs
            )
            return frozenset([interval])
        else:
            # Multiple intervals: [[a1, b1], [a2, b2], ...]
            interval_set = set()
            for iv in elements:
                if not isinstance(iv, (list, tuple)) or len(iv) != 2:
                    raise ValueError(f"Each interval must be [lower, upper], got: {iv}")
                if not all(isinstance(x, (int, float)) for x in iv):
                    raise ValueError(f"Interval bounds must be numbers, got: {iv}")
                interval_set.add(
                    base_domain_class(iv[0], iv[1], **self.base_domain_kwargs)
                )

            # Reduce to get non-redundant set (if enabled)
            fs = frozenset(interval_set)
            if self.apply_omega:
                return self._omega(fs)
            return fs

    def _check_non_redundancy(self) -> None:
        """
        Check that the elements are non-redundant.

        Raises:
            ValueError: If elements contain bottom elements or subsumed elements
        """
        if not self._elements:
            # Empty set is valid (bottom)
            return

        # Check for bottom elements
        for elem in self._elements:
            if elem.is_bottom():
                raise ValueError("PowerSetDomain cannot contain bottom elements")

        # Check for subsumed elements
        for candidate in self._elements:
            for other in self._elements:
                if (
                    candidate is not other
                    and candidate.subseteq(other)
                    and not other.subseteq(candidate)
                ):
                    raise ValueError(
                        f"PowerSetDomain contains redundant elements: "
                        f"{candidate.to_string()} is subsumed by {other.to_string()}"
                    )

    def _omega(self, elements: Iterable[T]) -> FrozenSet[T]:
        """
        Ω operator: remove redundant boxes/elements per Hoare powerdomain order.

        Keeps only maximal elements w.r.t. subseteq and drops bottom elements.
        No merging or hull heuristics are applied, matching docs/box_domain.tex.

        Args:
            elements: Iterable of base domain elements

        Returns:
            FrozenSet of non-redundant, maximal elements
        """
        elems = [e for e in elements if not e.is_bottom()]
        if not elems:
            return frozenset()

        keep: List[T] = []
        for cand in elems:
            # if cand is strictly subsumed by any other, drop it
            subsumed = False
            for other in elems:
                if cand is other:
                    continue
                if cand.subseteq(other) and not other.subseteq(cand):
                    subsumed = True
                    break
            if not subsumed:
                keep.append(cand)
        # Optionally cap number of disjuncts by dropping arbitrary extras (stable set)
        if self.max_disjuncts is not None and len(keep) > self.max_disjuncts:
            keep = keep[: self.max_disjuncts]
        return frozenset(keep)

    def omega_reduce(self) -> "PowerSetDomain[T]":
        """
        Apply Ω-reduction to the current powerset: remove bottoms and subsumed elements.

        Returns a new PowerSetDomain with the reduced set of elements.
        This is the public API for the interpreter to call after join operations.

        Returns:
            New PowerSetDomain with Ω-reduced elements
        """
        if self.is_bottom():
            return self

        if not self.apply_omega:
            # Omega reductions are disabled for this instance
            return self

        reduced_elements = self._omega(self._elements)

        # Create new domain with reduced elements
        new_domain = PowerSetDomain(
            None,  # Start with bottom
            base_domain_class=self.base_domain_class,
            max_disjuncts=self.max_disjuncts,
            apply_omega=self.apply_omega,
            **self.base_domain_kwargs,
        )
        # Directly set elements to bypass constructor's automatic Ω
        new_domain._elements = reduced_elements

        # Propagate IDs for remaining elements

        return new_domain

    def _merge_adjacent(self, elements: FrozenSet[T]) -> FrozenSet[T]:
        """
        Merge adjacent elements in the set.

        For intervals, this merges elements like [1,5] and [5,10] into [1,10].

        Args:
            elements: Set of elements to check for merging

        Returns:
            Set with adjacent elements merged
        """
        if len(elements) <= 1:
            return elements

        working_set = set(elements)
        changed = True

        # Repeat until no more merges are possible
        while changed:
            changed = False
            merged_set = set()
            processed = set()

            for elem1 in working_set:
                if elem1 in processed:
                    continue

                # Try to find an element to merge with
                merged_with = None
                for elem2 in working_set:
                    if elem1 is elem2 or elem2 in processed:
                        continue

                    # Check both directions for merging
                    if elem1.can_merge(elem2):
                        # Merge the two elements
                        merged = elem1.merge(elem2)
                        merged_set.add(merged)
                        processed.add(elem1)
                        processed.add(elem2)
                        merged_with = elem2
                        changed = True
                        break

                if merged_with is None:
                    # No merge found, keep the element
                    merged_set.add(elem1)
                    processed.add(elem1)

            working_set = merged_set

        return frozenset(working_set)

    def _selective_hull(self, elements: FrozenSet[T]) -> FrozenSet[T]:
        """
        Apply selective hull to reduce the number of disjuncts.

        Uses an affinity-based approach: repeatedly merge the most "similar"
        pair of elements using the join operation until the size is within limits.

        Args:
            elements: Set of elements to reduce

        Returns:
            Reduced set with at most max_disjuncts elements
        """
        working_set = list(elements)

        while len(working_set) > self.max_disjuncts:
            # Find the pair with highest affinity (lowest join size heuristic)
            best_i, best_j = 0, 1
            best_affinity = float("inf")

            for i in range(len(working_set)):
                for j in range(i + 1, len(working_set)):
                    # Simple affinity heuristic: prefer elements that are "closer"
                    # For intervals, this could be based on distance between bounds
                    # Here we use a simple approach: elements that don't explode when joined
                    merged = working_set[i].join(working_set[j])

                    # Compute affinity score (lower is better)
                    # This is a placeholder - domain-specific implementations could be better
                    affinity = self._compute_affinity(
                        working_set[i], working_set[j], merged
                    )

                    if affinity < best_affinity:
                        best_affinity = affinity
                        best_i, best_j = i, j

            # Merge the best pair
            merged = working_set[best_i].join(working_set[best_j])

            # Remove the two elements and add the merged one
            new_set = []
            for k in range(len(working_set)):
                if k != best_i and k != best_j:
                    new_set.append(working_set[k])
            new_set.append(merged)
            working_set = new_set

        return frozenset(working_set)

    def _compute_affinity(self, elem1: T, elem2: T, merged: T) -> float:
        """
        Compute affinity between two elements.

        Lower values indicate higher affinity (elements should be merged).
        This is a simple heuristic that can be overridden for specific domains.

        Args:
                elem1: First element
                elem2: Second element
                merged: Result of joining elem1 and elem2

        Returns:
            Affinity score (lower = more similar)
        """
        # Simple heuristic: if elements are already close (merged is similar to originals)
        # they have high affinity. This is domain-agnostic.
        # Specific domains might want to override this.
        return 1.0

    def join(self, other: "PowerSetDomain[T]") -> "PowerSetDomain[T]":
        """
        Least upper bound under Hoare order: reduced union.

        Spec: P1 ⊔ₚ P2 = red(P1 ∪ P2), ignoring IDs for pairing.
        """
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot join PowerSetDomain with {type(other)}")

        union_elems = self._elements | other._elements
        if self.apply_omega:
            reduced = self._omega(union_elems)
        else:
            reduced = frozenset(union_elems)

        out = PowerSetDomain(
            reduced,
            self.base_domain_class,
            self.max_disjuncts,
            apply_omega=self.apply_omega,
            **self.base_domain_kwargs,
        )

        return out

    def meet(self, other: "PowerSetDomain[T]") -> "PowerSetDomain[T]":
        """
        Greatest lower bound (intersection) operation.

        The meet computes all pairwise intersections of elements from both sets.
        S₁ ⊓ S₂ = ρ({d₁ ⊓ d₂ | d₁ ∈ S₁, d₂ ∈ S₂})

        Args:
            other: Another powerset domain element

        Returns:
            Intersection result
        """
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot meet PowerSetDomain with {type(other)}")

        # Compute pairwise meets
        result_elements: Set[T] = set()
        for elem1 in self._elements:
            for elem2 in other._elements:
                intersected = elem1.meet(elem2)
                if not intersected.is_bottom():
                    result_elements.add(intersected)

        # Ω to remove subsumed boxes (if enabled)
        if self.apply_omega:
            reduced = self._omega(result_elements)
        else:
            reduced = frozenset(result_elements)

        return PowerSetDomain(
            reduced,
            self.base_domain_class,
            self.max_disjuncts,
            apply_omega=self.apply_omega,
            **self.base_domain_kwargs,
        )

    def _hausdorff_distance_boxes(
        self, box_a: BoundedBoxDomain, box_b: BoundedBoxDomain
    ) -> float:
        """Compute Hausdorff distance for axis-aligned boxes using L2 metric."""
        # Closed-form restatement of the hyperrectangle Hausdorff metric:
        # d_H(A,B) = sqrt(sum_i max(|a_i^- - b_i^-|, |a_i^+ - b_i^+|)^2).
        # We enforce identical variable ordering so each componentwise comparison
        # corresponds to the ith interval in the above definition.
        if box_a.var_names != box_b.var_names:
            raise ValueError(
                "Boxes must share variable ordering for Hausdorff distance"
            )
        squared_sum = 0.0
        for interval_a, interval_b in zip(box_a.intervals, box_b.intervals):
            lower_gap = abs(float(interval_a.lower) - float(interval_b.lower))
            upper_gap = abs(float(interval_a.upper) - float(interval_b.upper))
            delta = max(lower_gap, upper_gap)
            squared_sum += delta * delta
        return math.sqrt(squared_sum)

    def _apply_k_collapsor(self, elements: FrozenSet[T], k: int) -> FrozenSet[T]:
        """Greedy k-collapsor using Hausdorff-guided merges for box domains."""
        if k < 1:
            raise ValueError("k must be positive for the powerset k-collapsor")
        if len(elements) <= k:
            return elements
        boxes: List[T] = list(elements)
        if not all(isinstance(box, BoundedBoxDomain) for box in boxes):
            raise TypeError("All elements must be BoundedBoxDomain instances")
        working: List[BoundedBoxDomain] = [box for box in boxes]  # type: ignore[list-item]
        while len(working) > k:
            best_pair: Optional[Tuple[int, int]] = None
            best_distance = math.inf
            for i in range(len(working)):
                for j in range(i + 1, len(working)):
                    dist = self._hausdorff_distance_boxes(working[i], working[j])
                    if dist < best_distance:
                        best_distance = dist
                        best_pair = (i, j)
            if best_pair is None:
                break
            hi, lo = max(best_pair), min(best_pair)
            box_hi = working.pop(hi)
            box_lo = working.pop(lo)
            merged_box = box_lo.join(box_hi)
            working.append(merged_box)

        return frozenset(working)

    def widen(
        self, other: "PowerSetDomain[T]", k: Optional[int] = None
    ) -> "PowerSetDomain[T]":
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot widen PowerSetDomain with {type(other)}")

        combined_elements = self._elements | other._elements
        non_box = next(
            (
                elem
                for elem in combined_elements
                if not isinstance(elem, BoundedBoxDomain)
            ),
            None,
        )
        if non_box is not None:
            raise TypeError(
                "PowerSetDomain widening currently supports BoundedBoxDomain elements, got"
                f" {non_box.__class__.__name__}"
            )

        # Handle trivial cases.
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self

        effective_k = k
        if effective_k is not None and effective_k < 1:
            raise ValueError("k must be positive for widening")

        p2_elements = other._elements
        if effective_k is not None and len(p2_elements) > effective_k:
            p2_elements = self._apply_k_collapsor(p2_elements, effective_k)

        widened_elements: Set[T] = set()
        for box2 in p2_elements:
            matched = False
            for box1 in self._elements:
                if box1.subseteq(box2):
                    widened_elements.add(box1.widen(box2))
                    matched = True
            if not matched:
                widened_elements.add(box2)

        if self.apply_omega:
            reduced = self._omega(widened_elements)
        else:
            reduced = frozenset(widened_elements)

        return PowerSetDomain(
            reduced,
            self.base_domain_class,
            self.max_disjuncts,
            apply_omega=self.apply_omega,
            **self.base_domain_kwargs,
        )

    # # Naive extrapolation
    # def widen(self, other: "PowerSetDomain[T]") -> "PowerSetDomain[T]":
    #     if not isinstance(other, PowerSetDomain):
    #         raise TypeError(f"Cannot widen PowerSetDomain with {type(other)}")

    #     out_elems: Set[T] = set()

    #     # For each element a1 in self, widen with all elements a2 in other
    #     for a1 in self._elements:
    #         widened_candidates = []

    #         for a2 in other._elements:
    #             w = a1.widen(a2)
    #             if not w.is_bottom():
    #                 widened_candidates.append(w)

    #         if widened_candidates:
    #             # Join all widened candidates to get a single widened element for a1
    #             widened_agg = widened_candidates[0]
    #             for wc in widened_candidates[1:]:
    #                 widened_agg = widened_agg.join(wc)
    #             out_elems.add(widened_agg)
    #         else:
    #             # No candidates: possibly keep a1 or widen to top conservatively
    #             out_elems.add(a1)  # or widen to top instead

    #     # Also check for elements in other that are new (not widening from old)
    #     # You can add those directly, or handle separately if desired

    #     # Apply omega reduction if enabled
    #     if self.apply_omega:
    #         reduced = self._omega(out_elems)
    #     else:
    #         reduced = frozenset(out_elems)

    #     out = PowerSetDomain(
    #         reduced,
    #         self.base_domain_class,
    #         self.max_disjuncts,
    #         apply_omega=self.apply_omega,
    #         **self.base_domain_kwargs,
    #     )
    #     return out

    def narrow_aggressive(
        self, other: "PowerSetDomain[T]", max_workers: Optional[int] = None
    ) -> "PowerSetDomain[T]":
        """
        Narrowing operator for precision improvement.

        Args:
            other: Another powerset domain element
            max_workers: Maximum number of worker processes for parallelization. If None or 1, uses sequential execution.

        Returns:
            Narrowed result
        """
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot narrow PowerSetDomain with {type(other)}")

        # Bottom interacting with anything stays bottom; nothing to refine
        if self.is_bottom() or other.is_bottom():
            return self.bottom()

        n, m = len(self._elements), len(other._elements)
        threshold = 1000  # Minimum pairs to justify parallelism

        if max_workers is None or max_workers == 1 or n * m < threshold:
            # Sequential execution
            narrowed_elements: Set[T] = set()
            for elem1 in self._elements:
                for elem2 in other._elements:
                    narrowed_elem = elem1.meet(elem2)
                    if narrowed_elem is not None and not narrowed_elem.is_bottom():
                        narrowed_elements.add(narrowed_elem)
        else:
            # Parallel execution per elem1
            num_workers = min(max_workers, n)
            with Pool(processes=num_workers) as pool:
                results = pool.starmap(
                    _parallel_meet_with_elem1,
                    [(elem1, other._elements) for elem1 in self._elements],
                )
            narrowed_elements = set()
            for res_list in results:
                narrowed_elements.update(res_list)

        if not narrowed_elements:
            return self.bottom()

        reduced = frozenset(narrowed_elements)

        return PowerSetDomain(
            reduced,
            self.base_domain_class,
            self.max_disjuncts,
            apply_omega=self.apply_omega,
            **self.base_domain_kwargs,
        )

    def narrow(self, other: "PowerSetDomain[T]", max_workers: Optional[int] = None):
        """
        Optimized narrowing using meet(): O(1) parent access, stateless workers.

        Args:
            self: The previous PowerSetDomain (used only for type/config reference, not fallback).
            other: The candidate PowerSetDomain to narrow.
            max_workers: Optional int, max number of parallel workers.

        Returns:
            PowerSetDomain: The narrowed domain.
        """
        if not isinstance(other, type(self)):  # specific check for same class
            # Fallback if types don't match exactly, though usually strict type checking is preferred
            if not hasattr(other, "elements"):
                raise TypeError(
                    f"narrow() requires PowerSetDomain-like object, got {type(other)}"
                )

        if self.is_bottom() or other.is_bottom():
            return self.__class__(
                None,
                base_domain_class=self.base_domain_class,
                max_disjuncts=self.max_disjuncts,
                apply_omega=self.apply_omega,
                **self.base_domain_kwargs,
            )

        cand_boxes = list(other.elements)
        if not cand_boxes:
            return other

        all_narrowed = []

        # Determine worker count
        if max_workers is None:
            # Cap at 32 to prevent resource exhaustion on massive machines
            workers = min(cpu_count(), len(cand_boxes), 32)
        else:
            workers = min(max_workers, len(cand_boxes))

        # Always try parallel execution
        try:
            # Calculate optimal chunksize
            chunk_size = max(1, len(cand_boxes) // (workers * 4))

            with Pool(processes=workers) as pool:
                results_list = pool.map(
                    _meet_box_task, cand_boxes, chunksize=chunk_size
                )

                for res in results_list:
                    all_narrowed.extend(res)

        except Exception as e:
            logging.warning(
                f"Parallel narrowing failed: {e}. Falling back to sequential."
            )
            # Fallback to sequential
            for box in cand_boxes:
                all_narrowed.extend(_meet_box_task(box))

        # Re-construct PowerSetDomain
        return self.__class__(
            frozenset(all_narrowed),
            base_domain_class=self.base_domain_class,
            max_disjuncts=self.max_disjuncts,
            apply_omega=self.apply_omega,
            **self.base_domain_kwargs,
        )

    # def find_minimum_expansion_ratio_covering_fixed_point(
    #     self,
    #     assertion: "PowerSetDomain[T]",
    #     fixed_point: "PowerSetDomain[T]",
    #     initial_r: float = 0.0,
    #     step_size: float = 0.1,
    #     max_iterations: int = 10000,
    # ) -> float:
    #     """
    #     Find the smallest ratio r such that if all boxes in 'assertion' are
    #     expanded by r, then 'fixed_point' is inside the expanded 'assertion'.

    #     That is, every box in fixed_point is inside the union of the expanded
    #     assertion boxes.
    #     """
    #     if not isinstance(assertion, PowerSetDomain):
    #         raise TypeError(f"assertion must be PowerSetDomain, got {type(assertion)}")
    #     if not isinstance(fixed_point, PowerSetDomain):
    #         raise TypeError(
    #             f"fixed_point must be PowerSetDomain, got {type(fixed_point)}"
    #         )

    #     # Sanity: all elements should be boxes
    #     for elem in assertion._elements:
    #         if not isinstance(elem, BoundedBoxDomain):
    #             raise ValueError(
    #                 f"All assertion elements must be BoundedBoxDomain, got {type(elem)}"
    #             )
    #     for elem in fixed_point._elements:
    #         if not isinstance(elem, BoundedBoxDomain):
    #             raise ValueError(
    #                 f"All fixed_point elements must be BoundedBoxDomain, got {type(elem)}"
    #             )

    #     # If fixed_point is already inside assertion, r = initial_r is enough.
    #     if fixed_point.is_inside(assertion):
    #         return initial_r

    #     r = initial_r

    #     for _ in range(max_iterations):
    #         # Expand all assertion boxes by current r
    #         expanded_boxes: Set[T] = set()
    #         all_top = True

    #         for box in assertion._elements:
    #             expanded_box = box.expand_by_ratio(r)  # type: ignore[attr-defined]
    #             expanded_boxes.add(expanded_box)  # type: ignore[arg-type]

    #             if not expanded_box.is_top():
    #                 all_top = False

    #         # Build powerset of expanded assertion.
    #         # IMPORTANT: use frozenset + base_domain_class, not list input.
    #         expanded_assertion = PowerSetDomain(
    #             frozenset(expanded_boxes),
    #             base_domain_class=self.base_domain_class,
    #             max_disjuncts=self.max_disjuncts,
    #             apply_omega=self.apply_omega,
    #             **self.base_domain_kwargs,
    #         )

    #         # Check: every fixed_point box is inside expanded_assertion
    #         inside_list, outside_list, unknown_list = (
    #             self.classify_elements_against_powerset(
    #                 list(fixed_point._elements),  # elements_boxes
    #                 expanded_assertion,  # condition_powerset
    #             )
    #         )

    #         if (
    #             len(inside_list) == len(fixed_point._elements)
    #             and len(outside_list) == 0
    #             and len(unknown_list) == 0
    #         ):
    #             return r

    #         if all_top:
    #             return r

    #         r += step_size

    #     return float("inf")

    def find_minimum_expansion_ratio_covering_fixed_point(
        self,
        assertion: "PowerSetDomain[T]",
        fixed_point: "PowerSetDomain[T]",
        initial_r: float = 0.0,
        step_size: float = 0.05,
        max_iterations: int = 10000,
    ) -> float:
        """
        Find the smallest ratio r such that if all boxes in 'assertion' are
        expanded by r, then 'fixed_point' is inside the expanded 'assertion'.
        """
        if not isinstance(assertion, PowerSetDomain):
            raise TypeError(f"assertion must be PowerSetDomain, got {type(assertion)}")
        if not isinstance(fixed_point, PowerSetDomain):
            raise TypeError(
                f"fixed_point must be PowerSetDomain, got {type(fixed_point)}"
            )

        for elem in assertion._elements:
            if not isinstance(elem, BoundedBoxDomain):
                raise ValueError(f"All assertion elements must be BoundedBoxDomain")
        for elem in fixed_point._elements:
            if not isinstance(elem, BoundedBoxDomain):
                raise ValueError(f"All fixed_point elements must be BoundedBoxDomain")

        if fixed_point.is_inside(assertion):
            return initial_r

        r = initial_r
        for _ in range(max_iterations):
            expanded_boxes = set()

            for box in assertion._elements:
                expanded_box = box.expand_by_ratio(r)
                # If any expanded box becomes top (reaches global bounds),
                # we consider the expansion unbounded and return -1.
                if expanded_box.is_top():
                    return -1
                expanded_boxes.add(expanded_box)

            expanded_assertion = PowerSetDomain(
                frozenset(expanded_boxes),
                base_domain_class=self.base_domain_class,
                max_disjuncts=self.max_disjuncts,
                apply_omega=self.apply_omega,
                **self.base_domain_kwargs,
            )

            inside_list, outside_list, unknown_list = (
                self.classify_elements_against_powerset(
                    list(fixed_point._elements), expanded_assertion
                )
            )

            if (
                len(inside_list) == len(fixed_point._elements)
                and len(outside_list) == 0
                and len(unknown_list) == 0
            ):
                return r

            r += step_size

        return -1

    def is_bottom(self) -> bool:
        """
        Check if this represents the empty set (⊥).

        The bottom element is the empty set of disjuncts.

        Returns:
            True if this is bottom (empty set)
        """
        return len(self._elements) == 0

    def is_top(self) -> bool:
        """
        Check if this represents the universal set (⊤).

        Top is represented as a singleton set containing the top element of the base domain.

        Returns:
            True if this is top (universal set)
        """
        return len(self._elements) == 1 and next(iter(self._elements)).is_top()

    def subseteq(self, other: "PowerSetDomain[T]") -> bool:
        """
        Check if this is a subset of other (⊆).

        S₁ ⊆ S₂ iff for all d₁ ∈ S₁, there exists d₂ ∈ S₂ such that d₁ ⊆ d₂

        Args:
            other: Another powerset domain element

        Returns:
            True if this is a subset of other
        """
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot compare PowerSetDomain with {type(other)}")

        # Bottom is subset of everything
        if self.is_bottom():
            return True

        # Nothing (except bottom) is subset of bottom
        if other.is_bottom():
            return False

        # Check if each element in self is subsumed by some element in other
        for self_elem in self._elements:
            found = False
            for other_elem in other._elements:
                if self_elem.subseteq(other_elem):
                    found = True
                    break
            if not found:
                return False

        return True

    def is_inside(self, other: "PowerSetDomain[T]") -> bool:
        """
        Check if this powerset is inside the other powerset.
        Meaning: every element in self is inside some element in other.
        """
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot compare PowerSetDomain with {type(other)}")
        if self.is_bottom():
            return True
        if other.is_bottom():
            return False
        for self_elem in self._elements:
            found = False
            for other_elem in other._elements:
                if self_elem.is_inside(other_elem):
                    found = True
                    break
            if not found:
                return False
        return True

    def is_outside(self, other: "PowerSetDomain[T]") -> bool:
        """
        Check if this powerset is outside the other powerset.
        Meaning: every element in self is outside all elements in other.
        """
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot compare PowerSetDomain with {type(other)}")
        if self.is_bottom() or other.is_bottom():
            return False
        for self_elem in self._elements:
            for other_elem in other._elements:
                if not self_elem.is_outside(other_elem):
                    return False
        return True

    def get_complement(self, box: T) -> "PowerSetDomain[T]":
        """
        Compute the complement of a box with respect to the global bounds.
        Returns a PowerSetDomain of boxes that cover the complement.
        For dimension i, we generate two boxes:
           [global_min, box.lower] and [box.upper, global_max]
        keeping other dimensions at global bounds.
        """
        if not isinstance(box, BoundedBoxDomain):
            return PowerSetDomain(
                None,
                base_domain_class=self.base_domain_class,
                var_names=getattr(box, "var_names", None),
                globals_by_var=getattr(box, "globals_by_var", None),
            )

        complement_boxes = []
        var_names = box.var_names
        globals_by_var = box.globals_by_var

        # Helper to create a tuple of global intervals
        def create_global_intervals():
            intervals = []
            for name in var_names:
                g_min, g_max = globals_by_var[name]
                intervals.append(BoundedIntervalDomain(g_min, g_max, g_min, g_max))
            return intervals

        for i, name in enumerate(var_names):
            g_min, g_max = globals_by_var[name]
            iv = box.intervals[i]

            # 1. Lower part: [g_min, iv.lower]
            if g_min < iv.lower:
                new_intervals = create_global_intervals()
                new_intervals[i] = BoundedIntervalDomain(g_min, iv.lower, g_min, g_max)
                complement_boxes.append(
                    BoundedBoxDomain(
                        tuple(new_intervals),
                        var_names=var_names,
                        globals_by_var=globals_by_var,
                    )
                )

            # 2. Upper part: [iv.upper, g_max]
            if iv.upper < g_max:
                new_intervals = create_global_intervals()
                new_intervals[i] = BoundedIntervalDomain(iv.upper, g_max, g_min, g_max)
                complement_boxes.append(
                    BoundedBoxDomain(
                        tuple(new_intervals),
                        var_names=var_names,
                        globals_by_var=globals_by_var,
                    )
                )

        if not complement_boxes:
            # Box covers the entire global space; complement is empty (Bottom)
            return PowerSetDomain(
                None,
                base_domain_class=self.base_domain_class,
                var_names=var_names,
                globals_by_var=globals_by_var,
            )

        return PowerSetDomain(
            complement_boxes,
            base_domain_class=BoundedBoxDomain,
            var_names=var_names,
            globals_by_var=globals_by_var,
        )

    # def is_box_inside(self, box_r: T) -> bool:
    #     """
    #     Check if box R is inside the union of boxes in this powerset.
    #     Logic: R is inside Union(P) iff (R \ Union(P)) is Empty.
    #     Algorithm:
    #        Remaining = {R}
    #        For each box B in P:
    #            Remaining = Remaining \ B
    #                      = Remaining INTERSECT Complement(B)

    #     Since we use closed intervals, Complement(B) touches B at the boundaries.
    #     We perform a 'strict meet' to discard intersections that are merely
    #     boundary touches (zero-width slices aligning with the cut).
    #     """
    #     if self.is_bottom():
    #         return False
    #     if self.is_top():
    #         return True

    #     # Initialize Remaining with R (wrapped in PowerSet)
    #     remaining = PowerSetDomain(
    #         [box_r],
    #         base_domain_class=self.base_domain_class,
    #         var_names=getattr(box_r, "var_names", None),
    #         globals_by_var=getattr(box_r, "globals_by_var", None),
    #     )

    #     for b_elem in self.elements:
    #         if remaining.is_bottom():
    #             return True

    #         # Optimization: If R is contained in any single box, we are done.
    #         if box_r.is_inside(b_elem):
    #             return True

    #         b_complement = self.get_complement(b_elem)

    #         # Perform subtraction: Remaining = Remaining INTERSECT b_complement
    #         new_remaining_boxes = []

    #         for r_box in remaining.elements:
    #             for c_box in b_complement.elements:
    #                 intersection = r_box.meet(c_box)

    #                 if intersection.is_bottom():
    #                     continue

    #                 # --- Boundary Artifact Detection ---
    #                 # Heuristic: If the intersection is flat (width 0) in dimension 'd',
    #                 # and that flatness occurs exactly at the boundary of 'b_elem' in dimension 'd',
    #                 # then it is likely an artifact of the closed-interval complement.

    #                 is_artifact = False
    #                 for idx, inter_iv in enumerate(intersection.intervals):
    #                     width = inter_iv.upper - inter_iv.lower
    #                     if width == 0.0:
    #                         # Check if this flat slice coincides with the cut boundary
    #                         b_iv = b_elem.intervals[idx]
    #                         if (
    #                             inter_iv.lower == b_iv.lower
    #                             or inter_iv.lower == b_iv.upper
    #                         ):
    #                             is_artifact = True
    #                             break

    #                 if not is_artifact:
    #                     new_remaining_boxes.append(intersection)

    #         # Update Remaining
    #         if not new_remaining_boxes:
    #             remaining = PowerSetDomain(
    #                 None,
    #                 base_domain_class=self.base_domain_class,
    #                 var_names=box_r.var_names,
    #                 globals_by_var=box_r.globals_by_var,
    #             )
    #         else:
    #             remaining = PowerSetDomain(
    #                 new_remaining_boxes,
    #                 base_domain_class=self.base_domain_class,
    #                 var_names=box_r.var_names,
    #                 globals_by_var=box_r.globals_by_var,
    #             )

    #     return remaining.is_bottom()

    def is_box_inside(self, box: T) -> bool:
        """
        Check if box R is inside the union of boxes in this powerset.
        """
        if self.is_bottom():
            return False
        if self.is_top():
            return True

        if not isinstance(box, BoundedBoxDomain):
            return False

        # Quick check: if box is contained in any single element, we are done.
        for belem in self._elements:
            if box.subseteq(belem):
                return True

        # Otherwise, use complement-based logic.
        remaining = PowerSetDomain(
            frozenset([box]),
            base_domain_class=self.base_domain_class,
            max_disjuncts=self.max_disjuncts,
            apply_omega=self.apply_omega,
            **self.base_domain_kwargs,
        )

        for belem in self._elements:
            complement = self.get_complement(belem)
            if complement.is_bottom():
                continue

            new_remaining_boxes = []
            for rbox in remaining._elements:
                for cbox in complement._elements:
                    intersection = rbox.meet(cbox)
                    if intersection.is_bottom():
                        continue

                    # Filter artifacts (zero-width slices)
                    is_artifact = False
                    for idx, inter_iv in enumerate(intersection.intervals):
                        width = inter_iv.upper - inter_iv.lower
                        if width == 0.0:
                            biv = belem.intervals[idx]
                            if (
                                inter_iv.lower == biv.lower
                                or inter_iv.lower == biv.upper
                            ):
                                is_artifact = True
                                break
                    if not is_artifact:
                        new_remaining_boxes.append(intersection)

            if not new_remaining_boxes:
                return True

            remaining = PowerSetDomain(
                frozenset(new_remaining_boxes),
                base_domain_class=self.base_domain_class,
                max_disjuncts=self.max_disjuncts,
                apply_omega=self.apply_omega,
                **self.base_domain_kwargs,
            )

        return False

    @classmethod
    def classify_elements_against_powerset(
        cls,
        elements_boxes: List[T],
        condition_powerset: "PowerSetDomain[T]",
    ) -> Tuple[List[T], List[T], List[T]]:
        """
        Classify elements of the first list of boxes against the second powerset.
        Returns: (inside_elements, outside_elements, unknown_elements)
        """
        inside_elements = []
        outside_elements = []
        unknown_elements = []

        for elem in elements_boxes:
            # 1. Check Inside (using new strict logic)
            if condition_powerset.is_box_inside(elem):
                inside_elements.append(elem)
                continue

            # 2. Check Outside (Intersection with Union(P) is empty)
            # This is true if Intersection with EVERY box in P is empty.
            is_outside = all(
                elem.is_outside(cond_elem) for cond_elem in condition_powerset.elements
            )

            if is_outside:
                outside_elements.append(elem)
            else:
                unknown_elements.append(elem)

        return inside_elements, outside_elements, unknown_elements

    def add(self, other: "PowerSetDomain[T]") -> "PowerSetDomain[T]":
        """
        Abstract addition operation.

        S₁ +♯ S₂ = ρ({d₁ + d₂ | d₁ ∈ S₁, d₂ ∈ S₂})

        Args:
            other: Another powerset domain element

        Returns:
            Result of abstract addition
        """
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot add PowerSetDomain with {type(other)}")

        # Compute pairwise additions
        result_elements: Set[T] = set()
        for elem1 in self._elements:
            for elem2 in other._elements:
                result_elements.add(elem1.add(elem2))

        if self.apply_omega:
            reduced = self._omega(result_elements)
        else:
            reduced = frozenset(result_elements)

        return PowerSetDomain(
            reduced,
            self.base_domain_class,
            self.max_disjuncts,
            apply_omega=self.apply_omega,
            **self.base_domain_kwargs,
        )

    def sub(self, other: "PowerSetDomain[T]") -> "PowerSetDomain[T]":
        """
        Abstract subtraction operation.

        S₁ -♯ S₂ = ρ({d₁ - d₂ | d₁ ∈ S₁, d₂ ∈ S₂})

        Args:
            other: Another powerset domain element

        Returns:
            Result of abstract subtraction
        """
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot subtract PowerSetDomain with {type(other)}")

        # Compute pairwise subtractions
        result_elements: Set[T] = set()
        for elem1 in self._elements:
            for elem2 in other._elements:
                result_elements.add(elem1.sub(elem2))

        # Ω to remove subsumed boxes
        reduced = self._omega(result_elements)
        return PowerSetDomain(
            reduced,
            self.base_domain_class,
            self.max_disjuncts,
            **self.base_domain_kwargs,
        )

    def mul(self, other: "PowerSetDomain[T]") -> "PowerSetDomain[T]":
        """
        Abstract multiplication operation.

        S₁ ×♯ S₂ = ρ({d₁ × d₂ | d₁ ∈ S₁, d₂ ∈ S₂})

        Args:
            other: Another powerset domain element

        Returns:
            Result of abstract multiplication
        """
        if not isinstance(other, PowerSetDomain):
            raise TypeError(f"Cannot multiply PowerSetDomain with {type(other)}")

        # Compute pairwise multiplications
        result_elements: Set[T] = set()
        for elem1 in self._elements:
            for elem2 in other._elements:
                result_elements.add(elem1.mul(elem2))

        # Ω to remove subsumed boxes
        reduced = self._omega(result_elements)
        return PowerSetDomain(
            reduced,
            self.base_domain_class,
            self.max_disjuncts,
            **self.base_domain_kwargs,
        )

    def contains(self, value: Union[int, float]) -> bool:
        """
        Check if a concrete value is contained in this abstract element.

        A value is contained if it's contained in at least one disjunct.

        Args:
            value: Concrete value to check

        Returns:
            True if value is contained in any disjunct
        """
        if self.is_bottom():
            return False

        for elem in self._elements:
            if elem.contains(value):
                return True

        return False

    def to_string(self) -> str:
        """
        String representation of the abstract element in set notation.

        Returns:
            String representation showing all disjuncts in {[a,b], [c,d]} style
        """
        if self.is_bottom():
            return "{}"

        if self.is_top():
            return "⊤"

        # Show as set of elements
        elem_strings = [
            elem.to_string()
            for elem in sorted(self._elements, key=lambda e: e.to_string())
        ]

        return "{" + ", ".join(elem_strings) + "}"

    def __str__(self) -> str:
        """String representation"""
        return self.to_string()

    def __repr__(self) -> str:
        """Developer-friendly representation"""
        return f"PowerSetDomain({self.to_string()}, max_disjuncts={self.max_disjuncts})"

    def __hash__(self) -> int:
        """Hash for use in sets and dicts"""
        return hash(self._elements)

    def __eq__(self, other) -> bool:
        """Equality comparison"""
        if not isinstance(other, PowerSetDomain):
            return False
        return self._elements == other._elements

    def size(self) -> int:
        """
        Get the number of disjuncts in this powerset element.

        Returns:
            Number of disjuncts
        """
        return len(self._elements)

    @classmethod
    def create_top(
        cls,
        base_domain_class: type,
        max_disjuncts: Optional[int] = None,
        **base_domain_kwargs,
    ) -> "PowerSetDomain":
        """
        Create a top element for this powerset domain.

        Args:
            base_domain_class: The class of the base domain
            max_disjuncts: Maximum number of disjuncts, None for infinite
            **base_domain_kwargs: Additional keyword arguments to pass to the base domain

        Returns:
            Top element (singleton set with top of base domain)
        """
        # Create top element of base domain
        if hasattr(base_domain_class, "top"):
            top_elem = base_domain_class.top(**base_domain_kwargs)
        else:
            raise NotImplementedError(
                f"Base domain {base_domain_class} must implement top()"
            )

        return cls(top_elem, base_domain_class, max_disjuncts, **base_domain_kwargs)

    @classmethod
    def create_bottom(
        cls,
        base_domain_class: type,
        max_disjuncts: Optional[int] = None,
        **base_domain_kwargs,
    ) -> "PowerSetDomain":
        """
        Create a bottom element for this powerset domain.

        Args:
            base_domain_class: The class of the base domain
            max_disjuncts: Maximum number of disjuncts, None for infinite
            **base_domain_kwargs: Additional keyword arguments to pass to the base domain

        Returns:
            Bottom element (empty set)
        """
        return cls(None, base_domain_class, max_disjuncts, **base_domain_kwargs)

    def bottom(self) -> "PowerSetDomain":
        """
        Create a bottom element of the same type as this instance.

        Returns:
            Bottom element (empty set)
        """
        # Use the class-level factory to build a bottom element preserving
        # the instance's base-domain configuration (var names, globals, etc.).
        return self.__class__.create_bottom(
            self.base_domain_class, self.max_disjuncts, **self.base_domain_kwargs
        )

    def round_to_decimals(self, digits: int) -> "PowerSetDomain[T]":
        """Round all elements to the specified number of decimal digits and apply omega reduction."""
        rounded_elements = frozenset(
            elem.round_to_decimals(digits) for elem in self.elements
        )
        new_domain = PowerSetDomain(
            rounded_elements,
            self.base_domain_class,
            self.max_disjuncts,
            apply_omega=self.apply_omega,
            **self.base_domain_kwargs,
        )
        return new_domain.omega_reduce()


# Domain-style adapter to use PowerSetDomain over BoundedBoxDomain
class PowerSetBoundedBoxDomain:
    """Adapter providing a domain-like API for PowerSetDomain over BoundedBoxDomain.

    Supports AST nodes from parser (BoxNode, PowersetNode) and numeric pairs.
    """

    def __new__(
        cls,
        value=None,
        *,
        var_names: Optional[Sequence[str]] = None,
        globals_by_var: Optional[BoxBoundsType] = None,
        vars_decl: Optional[object] = None,
        var_decls: Optional[Sequence[object]] = None,
        max_disjuncts: int = None,
        apply_omega: bool = True,
        **_kwargs,
    ):
        # If context provided via AST declarations, derive var_names/globals
        if (var_names is None or globals_by_var is None) and (
            vars_decl is not None and var_decls is not None
        ):
            var_names, globals_by_var = BoundedBoxDomain._derive_bounds_from_decls(
                vars_decl=vars_decl, var_decls=var_decls
            )
        if var_names is None or globals_by_var is None:
            raise ValueError(
                "PowerSetBoundedBoxDomain requires variable context via (var_names, globals_by_var) "
                "or (vars_decl, var_decls)"
            )

        # Normalize value into elements suitable for PowerSetDomain
        if value is None:
            elements = None
        elif isinstance(value, BoundedBoxDomain):
            elements = value
        elif BoxNode is not None and isinstance(value, BoxNode):
            elements = BoundedBoxDomain.constant(
                value, var_names=var_names, globals_by_var=globals_by_var
            )
        elif PowersetNode is not None and isinstance(value, PowersetNode):
            base_elems = {
                BoundedBoxDomain.constant(
                    b, var_names=var_names, globals_by_var=globals_by_var
                )
                for b in value.boxes
            }
            elements = base_elems
        elif isinstance(value, (list, tuple)):
            # sequence of pairs -> single box, sequence of boxes -> set
            if value and all(
                isinstance(x, (list, tuple))
                and len(x) == 2
                and not isinstance(x[0], (list, tuple))
                for x in value
            ):
                elements = BoundedBoxDomain.constant(
                    value, var_names=var_names, globals_by_var=globals_by_var
                )
            else:
                # assume list of boxes, each as sequence of pairs
                base_elems = {
                    BoundedBoxDomain.constant(
                        box_pairs, var_names=var_names, globals_by_var=globals_by_var
                    )
                    for box_pairs in value
                }
                elements = base_elems
        else:
            raise TypeError(
                f"Unsupported value for PowerSetBoundedBoxDomain: {type(value)}"
            )

        return PowerSetDomain(
            elements,
            base_domain_class=BoundedBoxDomain,
            max_disjuncts=max_disjuncts,
            apply_omega=apply_omega,
            var_names=var_names,
            globals_by_var=globals_by_var,
        )

    @classmethod
    def top(
        cls,
        *,
        var_names: Optional[Sequence[str]] = None,
        globals_by_var: Optional[BoxBoundsType] = None,
        vars_decl: Optional[object] = None,
        var_decls: Optional[Sequence[object]] = None,
        max_disjuncts: int = None,
        apply_omega: bool = True,
        **_kwargs,
    ):
        if (var_names is None or globals_by_var is None) and (
            vars_decl is not None and var_decls is not None
        ):
            var_names, globals_by_var = BoundedBoxDomain._derive_bounds_from_decls(
                vars_decl=vars_decl, var_decls=var_decls
            )
        if var_names is None or globals_by_var is None:
            raise ValueError(
                "PowerSetBoundedBoxDomain.top requires variable context via (var_names, globals_by_var) "
                "or (vars_decl, var_decls)"
            )
        top_box = BoundedBoxDomain.top(
            var_names=var_names, globals_by_var=globals_by_var
        )
        return PowerSetDomain(
            top_box,
            base_domain_class=BoundedBoxDomain,
            max_disjuncts=max_disjuncts,
            apply_omega=apply_omega,
            var_names=var_names,
            globals_by_var=globals_by_var,
        )

    @classmethod
    def bottom(
        cls,
        *,
        var_names: Optional[Sequence[str]] = None,
        globals_by_var: Optional[BoxBoundsType] = None,
        vars_decl: Optional[object] = None,
        var_decls: Optional[Sequence[object]] = None,
        max_disjuncts: int = None,
        apply_omega: bool = True,
        **_kwargs,
    ):
        if (var_names is None or globals_by_var is None) and (
            vars_decl is not None and var_decls is not None
        ):
            var_names, globals_by_var = BoundedBoxDomain._derive_bounds_from_decls(
                vars_decl=vars_decl, var_decls=var_decls
            )
        if var_names is None or globals_by_var is None:
            raise ValueError(
                "PowerSetBoundedBoxDomain.bottom requires variable context via (var_names, globals_by_var) "
                "or (vars_decl, var_decls)"
            )
        return PowerSetDomain(
            None,
            base_domain_class=BoundedBoxDomain,
            max_disjuncts=max_disjuncts,
            apply_omega=apply_omega,
            var_names=var_names,
            globals_by_var=globals_by_var,
        )

    @classmethod
    def constant(
        cls,
        value,
        *,
        var_names: Optional[Sequence[str]] = None,
        globals_by_var: Optional[BoxBoundsType] = None,
        vars_decl: Optional[object] = None,
        var_decls: Optional[Sequence[object]] = None,
        max_disjuncts: int = None,
        apply_omega: bool = True,
        **_kwargs,
    ):
        return cls(
            value,
            var_names=var_names,
            globals_by_var=globals_by_var,
            vars_decl=vars_decl,
            var_decls=var_decls,
            max_disjuncts=max_disjuncts,
            apply_omega=apply_omega,
        )
