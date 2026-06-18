#!/usr/bin/env python3
"""
Bounded Box Domain

This module implements the single bounded box (hypercube) domain described in
docs/box_domain.tex Section 3. An abstract element is one n-dimensional box
whose coordinates are bounded intervals respecting fixed global bounds per
variable. Disjunctive (powerset) completion is handled elsewhere.

Key points:
- Each coordinate is a BoundedIntervalDomain; all operators delegate to the
    underlying interval operators pointwise.
- Global bounds are fixed per variable name and enforced at construction.

Representation:
- var_names: ordered tuple of variable names defining the axes of the box
- globals_by_var: dict name -> (bmin, bmax)
- intervals: tuple of BoundedIntervalDomain, aligned with var_names
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .abstract_domain import AbstractDomain
from .bounded_interval_domain import BoundedIntervalDomain

# Optional AST types (parser may not always be present during import-time)
try:  # pragma: no cover
    from ..parser import BoxNode, IntervalNode, NumNode, VarDeclStmt, VarsDeclStmt
except Exception:  # pragma: no cover
    BoxNode = None  # type: ignore
    IntervalNode = None  # type: ignore
    NumNode = None  # type: ignore
    VarDeclStmt = None  # type: ignore
    VarsDeclStmt = None  # type: ignore

BoxInterval = BoundedIntervalDomain
BoundsType = Dict[str, Tuple[float, float]]
BoxType = Tuple[BoxInterval, ...]
BoxSpec = Sequence[Tuple[float, float]]


def _clamp_pair(lo: float, up: float, bmin: float, bmax: float) -> Tuple[float, float]:
    return (
        max(min(float(lo), bmax), bmin),
        max(min(float(up), bmax), bmin),
    )


class BoundedBoxDomain(AbstractDomain):
    """Bounded box (single hyper-rectangle) domain."""

    def __init__(
        self,
        intervals: Optional[Union[BoxType, Sequence[Tuple[float, float]]]] = None,
        *,
        var_names: Sequence[str],
        globals_by_var: BoundsType,
        parents: Optional[Tuple["BoundedBoxDomain", ...]] = None,
    ) -> None:
        """
        Initialize a single bounded box domain element.

        Args:
            intervals: Either
                - a tuple of BoundedIntervalDomain (aligned with var_names), or
                - a sequence of (lower, upper) numeric pairs per variable
            var_names: Ordered names of the variables (axes)
            globals_by_var: Mapping var -> (global_lower, global_upper)
            parents: Optional tuple of parent boxes that led to this box's creation
        """
        if not var_names:
            raise ValueError("var_names must be a non-empty sequence")
        if set(var_names) != set(globals_by_var.keys()):
            raise ValueError("globals_by_var must provide bounds for all var_names")
        # Stable order
        self.var_names: Tuple[str, ...] = tuple(var_names)
        self.globals_by_var: BoundsType = {
            name: tuple(globals_by_var[name]) for name in self.var_names
        }  # type: ignore
        # Store parents as shallow clones with their own parents cleared to avoid
        # retaining deep recursive parent graphs. Do NOT mutate the original
        # parent objects (they may be shared elsewhere in the analysis).
        if parents:
            safe_parents: List[BoundedBoxDomain] = []
            for _p in parents:
                try:
                    # Create a shallow clone of the parent with parents=None
                    clone = self.__class__(
                        tuple(_p.intervals),
                        var_names=_p.var_names,
                        globals_by_var=_p.globals_by_var,
                        parents=None,
                    )
                    safe_parents.append(clone)
                except Exception:
                    # Fall back to storing the original parent if clone fails
                    safe_parents.append(_p)
            self.parents = tuple(safe_parents)
        else:
            self.parents = ()
        # Normalize input into one BoxType
        if intervals is None:
            # Default to bottom box (all dims bottom)
            self.intervals: BoxType = self._bottom_box()
        else:
            if (
                isinstance(intervals, tuple)
                and intervals
                and isinstance(intervals[0], BoxInterval)
            ):
                self.intervals = self._validate_box(intervals)  # type: ignore
            else:
                self.intervals = self._box_from_numeric_pairs(intervals)  # type: ignore

    # ---------- Constructors ----------
    @classmethod
    def bottom(
        cls,
        *,
        var_names: Sequence[str],
        globals_by_var: BoundsType,
        parents: Optional[Tuple["BoundedBoxDomain", ...]] = None,
    ) -> "BoundedBoxDomain":
        """Create bottom element (empty box: at least one dimension is bottom; we choose all)."""
        return cls(
            None, var_names=var_names, globals_by_var=globals_by_var, parents=parents
        )

    @classmethod
    def top(
        cls,
        *,
        var_names: Sequence[str],
        globals_by_var: BoundsType,
        parents: Optional[Tuple["BoundedBoxDomain", ...]] = None,
    ) -> "BoundedBoxDomain":
        """Create top element: the global bounds box."""
        box = []
        for name in var_names:
            bmin, bmax = globals_by_var[name]
            box.append(
                BoundedIntervalDomain(
                    bmin, bmax, global_lower_bound=bmin, global_upper_bound=bmax
                )
            )
        return cls(
            tuple(box),
            var_names=var_names,
            globals_by_var=globals_by_var,
            parents=parents,
        )

    @classmethod
    def top_from_decls(
        cls,
        *,
        vars_decl: Optional[object],
        var_decls: Optional[Sequence[object]],
        parents: Optional[Tuple["BoundedBoxDomain", ...]] = None,
    ) -> "BoundedBoxDomain":
        """Create top element using parser AST declarations (VarsDeclStmt + VarDeclStmt list)."""
        var_names, globals_by_var = cls._derive_bounds_from_decls(
            vars_decl=vars_decl, var_decls=var_decls
        )
        return cls.top(
            var_names=var_names, globals_by_var=globals_by_var, parents=parents
        )

    # --- AST-friendly generators ---
    @staticmethod
    def _derive_bounds_from_decls(
        *,
        vars_decl: Optional[object],
        var_decls: Optional[Sequence[object]],
    ) -> Tuple[Tuple[str, ...], BoundsType]:
        """
        Derive (var_names, globals_by_var) from parser AST declarations.

        Args:
            vars_decl: VarsDeclStmt providing the variable order
            var_decls: Sequence of VarDeclStmt providing bounds per variable

        Returns:
            (var_names, globals_by_var)
        """
        if vars_decl is None or var_decls is None:
            raise ValueError(
                "Both vars_decl and var_decls are required to derive bounds"
            )

        order = list(vars_decl.variables)
        bounds_map: BoundsType = {}
        for d in var_decls:
            bounds_map[d.variable] = (float(d.lower), float(d.upper))
        # Validate all provided
        missing = [v for v in order if v not in bounds_map]
        if missing:
            raise ValueError(f"Missing bounds for variables: {', '.join(missing)}")
        return tuple(order), bounds_map

    @classmethod
    def constant(
        cls,
        value,
        *,
        var_names: Optional[Sequence[str]] = None,
        globals_by_var: Optional[BoundsType] = None,
        vars_decl: Optional[object] = None,
        var_decls: Optional[Sequence[object]] = None,
        parents: Optional[Tuple["BoundedBoxDomain", ...]] = None,
    ) -> "BoundedBoxDomain":
        """
        Create a box element from a variety of inputs, including parser AST nodes.

        Supported inputs for `value`:
        - Sequence of (lower, upper) numeric pairs: [[l1,u1], [l2,u2], ...]
        - BoxNode (parser AST): [[l1,u1], [l2,u2], ...]
        - NumNode wrapping a BoxNode (for symmetry): NumNode(BoxNode)

        Provide variable context via either:
        - var_names + globals_by_var, or
        - vars_decl + var_decls (AST headers providing order and bounds)
        """
        # Determine variable context
        if (var_names is None or globals_by_var is None) and (
            vars_decl is not None and var_decls is not None
        ):
            var_names, globals_by_var = cls._derive_bounds_from_decls(
                vars_decl=vars_decl, var_decls=var_decls
            )

        if var_names is None or globals_by_var is None:
            raise ValueError(
                "BoundedBoxDomain.constant requires either (var_names, globals_by_var) "
                "or (vars_decl, var_decls) to provide variable context"
            )

        # Unwrap NumNode(BoxNode) if seen
        if NumNode is not None and isinstance(value, NumNode):
            inner = value.value
            value = inner

        # Convert BoxNode -> numeric pairs
        if BoxNode is not None and isinstance(value, BoxNode):
            pairs: List[Tuple[float, float]] = []
            for iv in value.intervals:
                if IntervalNode is None or not isinstance(iv, IntervalNode):
                    raise TypeError("BoxNode intervals must be IntervalNode")
                lo = float(iv.lower.value)
                up = float(iv.upper.value)
                pairs.append((lo, up))
            return cls.from_box(
                pairs,
                var_names=var_names,
                globals_by_var=globals_by_var,
                parents=parents,
            )

        # Sequence of pairs -> use existing numeric constructor
        if isinstance(value, (list, tuple)):
            # Validate as sequence of length-n pairs
            pairs: List[Tuple[float, float]] = []
            for item in value:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise TypeError(
                        "constant(list/tuple) expects sequence of (lower, upper) pairs"
                    )
                lo, up = float(item[0]), float(item[1])
                pairs.append((lo, up))
            return cls.from_box(
                pairs,
                var_names=var_names,
                globals_by_var=globals_by_var,
                parents=parents,
            )

        # Already a BoundedBoxDomain
        if isinstance(value, BoundedBoxDomain):
            # Re-normalize to target var context if necessary
            return cls(
                value.intervals,
                var_names=var_names,
                globals_by_var=globals_by_var,
                parents=parents,
            )

        raise TypeError(
            f"Unsupported value type for BoundedBoxDomain.constant: {type(value)}"
        )

    @classmethod
    def from_box(
        cls,
        box: Sequence[Tuple[float, float]],
        *,
        var_names: Sequence[str],
        globals_by_var: BoundsType,
        parents: Optional[Tuple["BoundedBoxDomain", ...]] = None,
    ) -> "BoundedBoxDomain":
        """Create a domain element from a single numeric box [[l1,u1],...]."""
        return cls(
            box, var_names=var_names, globals_by_var=globals_by_var, parents=parents
        )

    # ---------- Internal normalization helpers ----------
    def _validate_box(self, box: Sequence[BoxInterval]) -> BoxType:
        if len(box) != len(self.var_names):
            raise ValueError("Box arity must match number of variables")
        # Check globals match and clamp if needed (construct copy with same globals)
        norm: List[BoxInterval] = []
        for name, interval in zip(self.var_names, box):
            bmin, bmax = self.globals_by_var[name]
            if not isinstance(interval, BoundedIntervalDomain):
                raise TypeError("Box entries must be BoundedIntervalDomain")
            if (
                interval.global_lower_bound != bmin
                or interval.global_upper_bound != bmax
            ):
                # Recreate interval clamped to desired globals
                lo, up = _clamp_pair(interval.lower, interval.upper, bmin, bmax)
                interval = BoundedIntervalDomain(lo, up, bmin, bmax)
            norm.append(interval)
        return tuple(norm)

    def _box_from_numeric_pairs(self, pairs: Sequence[Tuple[float, float]]) -> BoxType:
        if len(pairs) != len(self.var_names):
            raise ValueError("Box arity must match number of variables")
        ivs: List[BoxInterval] = []
        for name, (lo, up) in zip(self.var_names, pairs):
            bmin, bmax = self.globals_by_var[name]
            clo, cup = _clamp_pair(float(lo), float(up), bmin, bmax)
            ivs.append(BoundedIntervalDomain(clo, cup, bmin, bmax))
        return tuple(ivs)

    def _bottom_box(self) -> BoxType:
        ivs: List[BoxInterval] = []
        for name in self.var_names:
            bmin, bmax = self.globals_by_var[name]
            ivs.append(BoundedIntervalDomain.bottom(bmin, bmax))
        return tuple(ivs)

    # ---------- Lattice predicates ----------
    def is_bottom(self) -> bool:
        # A box is bottom if any coordinate interval is bottom
        return any(iv.is_bottom() for iv in self.intervals)

    def is_top(self) -> bool:
        # Top if every coordinate interval equals its global bounds
        for name, inter in zip(self.var_names, self.intervals):
            bmin, bmax = self.globals_by_var[name]
            if not (inter.lower == bmin and inter.upper == bmax):
                return False
        return True

    def is_point(self) -> bool:
        """Check if the box represents a single point (all intervals have zero width and not bottom)."""
        return (
            all(interval.lower == interval.upper for interval in self.intervals)
            and not self.is_bottom()
        )

    # ---------- Ordering ----------
    def subseteq(self, other: "BoundedBoxDomain") -> bool:
        self._assert_compatible(other)
        if self.is_bottom():
            return True
        if other.is_bottom():
            return False
        return all(iv.subseteq(jv) for iv, jv in zip(self.intervals, other.intervals))

    def is_inside(self, other: "BoundedBoxDomain") -> bool:
        """Check if this box is inside the other box (subset)."""
        return self.subseteq(other)

    def is_outside(self, other: "BoundedBoxDomain") -> bool:
        """Check if this box does not intersect the other box."""
        self._assert_compatible(other)
        if self.is_bottom() or other.is_bottom():
            return False  # bottom doesn't intersect anything meaningfully
        for iv, jv in zip(self.intervals, other.intervals):
            if iv.upper <= jv.lower or iv.lower >= jv.upper:
                return True  # disjoint in this dimension, boxes are outside
        return False  # all dimensions intersect, boxes overlap

    # ---------- Lattice ops ----------
    def join(self, other: "BoundedBoxDomain") -> "BoundedBoxDomain":
        self._assert_compatible(other)
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        joined = tuple(iv.join(jv) for iv, jv in zip(self.intervals, other.intervals))
        return BoundedBoxDomain(
            joined,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self, other),
        )

    def meet(self, other: "BoundedBoxDomain") -> "BoundedBoxDomain":
        self._assert_compatible(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                var_names=self.var_names,
                globals_by_var=self.globals_by_var,
                parents=(self, other),
            )
        met = tuple(iv.meet(jv) for iv, jv in zip(self.intervals, other.intervals))
        # If any dimension is bottom, the whole box is bottom
        if any(x.is_bottom() for x in met):
            return self.__class__.bottom(
                var_names=self.var_names,
                globals_by_var=self.globals_by_var,
                parents=(self, other),
            )
        return BoundedBoxDomain(
            met,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self, other),
        )

    def widen(self, other: "BoundedBoxDomain") -> "BoundedBoxDomain":
        self._assert_compatible(other)
        if self.is_bottom():
            return other
        if other.is_bottom():
            return self
        widened = tuple(iv.widen(jv) for iv, jv in zip(self.intervals, other.intervals))
        return BoundedBoxDomain(
            widened,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self, other),
        )

    def narrow(self, other: "BoundedBoxDomain") -> "BoundedBoxDomain":
        self._assert_compatible(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                var_names=self.var_names,
                globals_by_var=self.globals_by_var,
                parents=(self, other),
            )
        narrowed = tuple(
            iv.narrow(jv) for iv, jv in zip(self.intervals, other.intervals)
        )
        # If any dimension is bottom, overall bottom
        if any(x.is_bottom() for x in narrowed):
            return self.__class__.bottom(
                var_names=self.var_names,
                globals_by_var=self.globals_by_var,
                parents=(self, other),
            )
        return BoundedBoxDomain(
            narrowed,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self, other),
        )

    # ---------- Arithmetic (Minkowski-style) ----------
    def add(self, other: "BoundedBoxDomain") -> "BoundedBoxDomain":
        self._assert_compatible(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                var_names=self.var_names,
                globals_by_var=self.globals_by_var,
                parents=(self, other),
            )
        res = tuple(iv.add(jv) for iv, jv in zip(self.intervals, other.intervals))
        return BoundedBoxDomain(
            res,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self, other),
        )

    def sub(self, other: "BoundedBoxDomain") -> "BoundedBoxDomain":
        self._assert_compatible(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                var_names=self.var_names,
                globals_by_var=self.globals_by_var,
                parents=(self, other),
            )
        res = tuple(iv.sub(jv) for iv, jv in zip(self.intervals, other.intervals))
        return BoundedBoxDomain(
            res,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self, other),
        )

    def mul(self, other: "BoundedBoxDomain") -> "BoundedBoxDomain":
        self._assert_compatible(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                var_names=self.var_names,
                globals_by_var=self.globals_by_var,
                parents=(self, other),
            )
        res = tuple(iv.mul(jv) for iv, jv in zip(self.intervals, other.intervals))
        return BoundedBoxDomain(
            res,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self, other),
        )

    # Optional division, not part of AbstractDomain but provided for parity
    def div(self, other: "BoundedBoxDomain") -> "BoundedBoxDomain":  # pragma: no cover
        self._assert_compatible(other)
        if self.is_bottom() or other.is_bottom():
            return self.__class__.bottom(
                var_names=self.var_names,
                globals_by_var=self.globals_by_var,
                parents=(self, other),
            )
        res: List[BoxInterval] = []
        for iv, jv in zip(self.intervals, other.intervals):
            if hasattr(iv, "div"):
                res.append(iv.div(jv))  # type: ignore
            else:
                res.append(
                    BoundedIntervalDomain(
                        iv.global_lower_bound,
                        iv.global_upper_bound,
                        iv.global_lower_bound,
                        iv.global_upper_bound,
                    )
                )
        return BoundedBoxDomain(
            tuple(res),
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self, other),
        )

    def expand_by_ratio(self, r: float) -> "BoundedBoxDomain":
        """
        Expand this box by ratio r.

        For each interval [l, u], compute alpha = r * (u - l), then expand to:
        - u' = u + (alpha / 2)
        - l' = l - (alpha / 2)

        The expanded box is clamped to global bounds and has this box set as parent.
        """
        if r < 0:
            raise ValueError(f"Expansion ratio must be non-negative, got {r}")

        if self.is_bottom():
            return self

        new_intervals: List[BoxInterval] = []

        for name, interval in zip(self.var_names, self.intervals):
            b_min, b_max = self.globals_by_var[name]

            if interval.is_bottom():
                new_intervals.append(interval)
                continue

            # Compute alpha for this interval
            lower = float(interval.lower)
            upper = float(interval.upper)
            width = upper - lower
            alpha = r * width

            # Expand the interval
            new_lower = lower - (alpha / 2.0)
            new_upper = upper + (alpha / 2.0)

            # Clamp to global bounds
            clamped_lower = max(min(new_lower, b_max), b_min)
            clamped_upper = max(min(new_upper, b_max), b_min)

            # Create new interval
            new_interval = BoundedIntervalDomain(
                clamped_lower,
                clamped_upper,
                global_lower_bound=b_min,
                global_upper_bound=b_max,
            )
            new_intervals.append(new_interval)

        # Return new box with this box as parent
        return BoundedBoxDomain(
            tuple(new_intervals),
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self,),
        )

    # ---------- Membership and formatting ----------
    def contains(self, value: Union[int, float, Sequence[Union[int, float]]]) -> bool:
        """
        Check if a concrete point is contained in this abstract element.
        Accepts a scalar for 1-D domains, or a sequence of length n for n-D domains.
        """
        if self.is_bottom():
            return False
        if isinstance(value, (int, float)):
            # 1-D convenience: check the first dimension only
            if len(self.var_names) != 1:
                return False
            return self.intervals[0].contains(float(value))
        # Vector membership
        if not isinstance(value, (list, tuple)) or len(value) != len(self.var_names):
            return False
        for inter, v in zip(self.intervals, value):
            if not inter.contains(float(v)):
                return False
        return True

    def to_string(self) -> str:
        if self.is_bottom():
            return "⊥"
        if self.is_top():
            return "⊤"
        # Render the single box as {x:[a,b], y:[c,d], ...}
        coords = []
        for name, inter in zip(self.var_names, self.intervals):
            coords.append(f"{name}:[{inter.lower}, {inter.upper}]")
        return "{" + ", ".join(coords) + "}"

    def __str__(self) -> str:  # pragma: no cover
        return self.to_string()

    # ---------- Equality/Hash ----------
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BoundedBoxDomain):
            return False
        return (
            self.var_names == other.var_names
            and self.globals_by_var == other.globals_by_var
            and all(a == b for a, b in zip(self.intervals, other.intervals))
        )

    def __hash__(self) -> int:  # pragma: no cover
        return hash(
            (self.var_names, tuple(self.globals_by_var.items()), self.intervals)
        )

    def to_hash(self) -> str:
        """Generate a deterministic hash string for this box based on its bounds.

        Returns:
            str: A hex string hash that uniquely identifies this box configuration
        """
        import hashlib

        # Build a string representation from var_names and interval bounds
        var_str = ",".join(sorted(self.var_names))

        # Extract bounds for each variable in order
        bounds_parts = []
        for name in self.var_names:
            idx = self.var_names.index(name)
            interval = self.intervals[idx]
            if interval.is_bottom():
                bounds_parts.append(f"{name}:bottom")
            else:
                bounds_parts.append(f"{name}:[{interval.lower},{interval.upper}]")

        bounds_str = "|".join(bounds_parts)
        hash_input = f"vars:{var_str}|bounds:{bounds_str}"

        # Generate SHA256 hash and return hex digest (first 16 chars for brevity)
        return hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:16]

    # ---------- Box-level operations (helpers) ----------
    def _boxes_join(self, h: BoxType, k: BoxType) -> BoxType:
        return tuple(iv.join(jv) for iv, jv in zip(h, k))  # type: ignore

    def diameter(self) -> float:
        """Return the box diameter as max side length across dimensions."""
        if self.is_bottom():
            return 0.0
        try:
            return max(float(iv.upper) - float(iv.lower) for iv in self.intervals)
        except Exception:
            return float("inf")

    def volume(self) -> float:
        """Return the n-D volume (Lebesgue measure) of the box."""
        if self.is_bottom():
            return 0.0
        vol = 1.0
        try:
            for iv in self.intervals:
                vol *= max(0.0, float(iv.upper) - float(iv.lower))
            return float(vol)
        except Exception:
            return float("inf")

    def split(self) -> Tuple["BoundedBoxDomain", "BoundedBoxDomain"]:
        """
        Split this box into two boxes along the axis with the longest length.

        The split is performed at the midpoint of the longest interval.
        If the box is bottom or has no valid axis to split, returns (self, self).

        Returns:
            A tuple of two BoundedBoxDomain instances.
        """
        if self.is_bottom():
            return (self, self)

        # Find axis with longest length
        max_len = -1.0
        max_idx = -1
        for i, interval in enumerate(self.intervals):
            length = float(interval.upper) - float(interval.lower)
            if length > max_len:
                max_len = length
                max_idx = i

        if max_idx == -1 or max_len <= 0:
            # Cannot split further
            return (self, self)

        # Split at midpoint
        mid = (
            float(self.intervals[max_idx].lower) + float(self.intervals[max_idx].upper)
        ) / 2.0

        # Create two new boxes
        box1_intervals = list(self.intervals)
        box2_intervals = list(self.intervals)
        box1_intervals[max_idx] = BoundedIntervalDomain(
            self.intervals[max_idx].lower,
            mid,
            self.intervals[max_idx].global_lower_bound,
            self.intervals[max_idx].global_upper_bound,
        )
        box2_intervals[max_idx] = BoundedIntervalDomain(
            mid,
            self.intervals[max_idx].upper,
            self.intervals[max_idx].global_lower_bound,
            self.intervals[max_idx].global_upper_bound,
        )
        box1 = BoundedBoxDomain(
            tuple(box1_intervals),
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self,),
        )
        box2 = BoundedBoxDomain(
            tuple(box2_intervals),
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self,),
        )

        return (box1, box2)

    def _assert_compatible(self, other: "BoundedBoxDomain") -> None:
        if not isinstance(other, BoundedBoxDomain):
            raise TypeError(f"Operation requires BoundedBoxDomain, got {type(other)}")
        if self.var_names != other.var_names:
            raise ValueError("Variable ordering/names must match for operations")
        if self.globals_by_var != other.globals_by_var:
            raise ValueError("Global bounds must match for operations")

    def round_to_decimals(self, digits: int) -> "BoundedBoxDomain":
        """Round all intervals in the box to the specified number of decimal digits."""
        new_intervals = tuple(iv.round_to_decimals(digits) for iv in self.intervals)
        return BoundedBoxDomain(
            new_intervals,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var,
            parents=(self,),
        )
