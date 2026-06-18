#!/usr/bin/env python3
"""
Canonicalization Module

This module implements a canonicalization class that remembers refinements
of abstract objects. It maintains a mapping from abstract objects to their
refined powersets, allowing for transitive replacement during analysis.
"""

import logging
from multiprocessing import Pool
from typing import Dict, Optional, Set

from .domains import AbstractDomain, PowerSetDomain


def _parallel_resolve_object(canonicalization, elem, transitive):
    """Helper function for parallel resolve_powerset."""
    return canonicalization.resolve_object(elem, transitive)


class Canonicalization:
    """
    Canonicalization class for remembering abstract object refinements.

    Responsibilities:
    - Record mappings: single abstract object -> PowerSetDomain of refinements
    - Provide lookup for a single object (non-transitive)
    - Provide powerset replacement which optionally computes the transitive closure

    Important: Only `get_powerset` performs transitive replacement and it uses
    `get_abstract_obj` to obtain the immediate replacement for each object.
    This avoids mutual recursion between object->set and set->set operations.
    """

    def __init__(self) -> None:
        self._mapping: Dict[AbstractDomain, PowerSetDomain] = {}
        try:
            logging.debug("[Canonicalization] initialized")
        except Exception:
            pass

    def add_mapping(
        self, abstract_obj: AbstractDomain, powerset: PowerSetDomain
    ) -> None:
        """Record a mapping from an abstract object to its refined powerset.

        The mapping is stored verbatim. No transitive work is done here.
        """
        # Do not overwrite an existing mapping
        if abstract_obj in self._mapping:
            try:
                ao = (
                    abstract_obj.to_string()
                    if hasattr(abstract_obj, "to_string")
                    else str(abstract_obj)
                )
                logging.debug(
                    f"[Canonicalization] add_mapping skipped: mapping already exists for {ao}"
                )
            except Exception:
                pass
            return

        # Prevent self-mapping: remove the abstract_obj from the target powerset
        try:
            elements_without_self = {e for e in powerset.elements if e != abstract_obj}
        except Exception:
            # If anything goes wrong comparing elements, fall back to original powerset
            elements_without_self = set(powerset.elements)

        if not elements_without_self:
            # Mapping would map the object to itself (or to empty); skip
            try:
                ao = (
                    abstract_obj.to_string()
                    if hasattr(abstract_obj, "to_string")
                    else str(abstract_obj)
                )
                logging.debug(
                    f"[Canonicalization] add_mapping skipped: would map {ao} to itself or empty set"
                )
            except Exception:
                pass
            return

        # Construct a new powerset without the object itself, preserving config
        try:
            new_ps = PowerSetDomain(
                elements_without_self,
                base_domain_class=powerset.base_domain_class,
                max_disjuncts=powerset.max_disjuncts,
                apply_omega=powerset.apply_omega,
                **powerset.base_domain_kwargs,
            )
        except Exception:
            # If construction fails, fall back to the provided powerset
            new_ps = powerset

        self._mapping[abstract_obj] = new_ps
        try:
            ao = (
                abstract_obj.to_string()
                if hasattr(abstract_obj, "to_string")
                else str(abstract_obj)
            )
            ps_elems = ", ".join(
                e.to_string() if hasattr(e, "to_string") else str(e)
                for e in powerset.elements
            )
            logging.debug(f"[Canonicalization] add_mapping: {ao} -> {{{ps_elems}}}")
        except Exception:
            pass

    def resolve_object(
        self, abstract_obj: AbstractDomain, transitive: bool = False
    ) -> PowerSetDomain:
        """Return the mapped powerset for `abstract_obj`.

        Args:
            abstract_obj: object to resolve
            transitive: if True, repeatedly expand mapped elements found inside
                the resulting powerset by consulting the internal mapping
                until a fixpoint is reached. This expansion is implemented
                locally and does NOT call `resolve_powerset`, avoiding mutual
                recursion.

        Returns:
            PowerSetDomain representing the resolved set of abstract objects.
        """
        # Immediate mapping or singleton
        if abstract_obj in self._mapping:
            base_ps = self._mapping[abstract_obj]
        else:
            base_ps = PowerSetDomain({abstract_obj})

        if not transitive:
            try:
                ao = (
                    abstract_obj.to_string()
                    if hasattr(abstract_obj, "to_string")
                    else str(abstract_obj)
                )
                bs = ", ".join(
                    e.to_string() if hasattr(e, "to_string") else str(e)
                    for e in base_ps.elements
                )
                # print(
                #     f"[Canonicalization] resolve_object (non-transitive): {ao} -> {{{bs}}}"
                # )
            except Exception:
                pass
            return base_ps

        # Perform a local transitive expansion over the mapping graph starting
        # from elements in base_ps. This uses only the internal mapping dict
        # and does not call resolve_powerset to avoid potential recursion.
        current: Set[AbstractDomain] = set(base_ps.elements)
        processed: Set[AbstractDomain] = set()
        queue: Set[AbstractDomain] = {e for e in current if e in self._mapping}

        while queue:
            elem = queue.pop()
            if elem in processed:
                continue
            processed.add(elem)
            # Expand elem by its immediate mapping
            mapped = self._mapping.get(elem)
            if mapped is None:
                continue
            # remove the original element and add its mapped elements
            if elem in current:
                current.discard(elem)
            for m in mapped.elements:
                if m not in current:
                    current.add(m)
                    if m in self._mapping and m not in processed:
                        queue.add(m)

        try:
            ao = (
                abstract_obj.to_string()
                if hasattr(abstract_obj, "to_string")
                else str(abstract_obj)
            )
            cs = ", ".join(
                e.to_string() if hasattr(e, "to_string") else str(e) for e in current
            )
            # print(f"[Canonicalization] resolve_object (transitive): {ao} -> {{{cs}}}")
        except Exception:
            pass

        return PowerSetDomain(
            current,
            base_domain_class=base_ps.base_domain_class,
            max_disjuncts=base_ps.max_disjuncts,
            apply_omega=base_ps.apply_omega,
            **base_ps.base_domain_kwargs,
        )

    def resolve_powerset(
        self,
        powerset: PowerSetDomain,
        transitive: bool = False,
        max_workers: Optional[int] = None,
    ) -> PowerSetDomain:
        """Replace objects in `powerset` with their mapped powersets.

        For each element `o` in `powerset`, call `resolve_object(o, transitive=transitive)`
        and union the resulting elements. This centralizes object->set logic in
        `resolve_object` and ensures any requested transitive behavior is
        consistently applied.
        """
        if max_workers is None or max_workers == 1:
            combined: Set[AbstractDomain] = set()
            for o in powerset.elements:
                repl = _parallel_resolve_object(self, o, transitive)
                combined.update(repl.elements)
        else:
            with Pool(processes=max_workers) as pool:
                resolved = pool.starmap(
                    _parallel_resolve_object,
                    [(self, o, transitive) for o in powerset.elements],
                )
            combined = set()
            for repl in resolved:
                combined.update(repl.elements)

        out = PowerSetDomain(
            combined,
            base_domain_class=powerset.base_domain_class,
            max_disjuncts=powerset.max_disjuncts,
            apply_omega=powerset.apply_omega,
            **powerset.base_domain_kwargs,
        )
        return out
