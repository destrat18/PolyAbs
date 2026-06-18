#!/usr/bin/env python3
"""
Abstract Semantic Framework

This module defines the abstract semantic interface that operates over
abstract domains using the AST produced by `parser.py`.

New edge-aware API:
- evaluate_command: dispatches based on node type and returns a Dict mapping
  successor node IDs to their corresponding abstract states.
- evaluate_guard: refines the abstract domain and broadcasts to all successors
  (branch-insensitive for now; branch-sensitive routing will be added later).
- evaluate_assignment: applies assignment and broadcasts to all successors.
- check_assertion: checks that an assertion condition holds for the domain.

Concrete semantics should subclass AbstractSemantic and implement the abstract
methods with the new edge-aware signatures.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Sequence

from ..canonicalization import Canonicalization
from ..domains import AbstractDomain
from ..parser import AssignStmt, ConditionNode

# Optional: concrete guard node types (subclasses of ConditionNode)
try:  # pragma: no cover
    from ..parser import ComparisonNode, LogicalOpNode
except Exception:  # pragma: no cover
    ComparisonNode = None  # type: ignore
    LogicalOpNode = None  # type: ignore


class AbstractSemantic(ABC):
    """
    Abstract semantic over an abstract domain with edge-aware API.

    Subclasses implement domain-specific transfer functions for guards and
    assignments. Each method returns a dictionary mapping successor node IDs
    to their corresponding abstract states.

    Note: For now, evaluate_guard refines to a single domain and broadcasts
    it to all successors (branch-insensitive). Branch-sensitive routing
    (different states per branch) will be added later.
    """

    def __init__(self, canonicalization: Optional[Canonicalization] = None):
        """
        Initialize the abstract semantic.

        Args:
            canonicalization: Optional canonicalization instance for refinement tracking
        """
        self.canonicalization = canonicalization

    @abstractmethod
    def evaluate_guard(
        self,
        domain: AbstractDomain,
        guard: ConditionNode,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, AbstractDomain]:
        """
        Refine the abstract domain by intersecting it with the states
        satisfying the guard, then broadcast to all successors.

        Args:
            domain: Current abstract domain element (state)
            guard: Boolean condition AST (ComparisonNode / LogicalOpNode)
            node: CFG node dict containing the guard
            succ_edges: List of outgoing edge dicts from this node

        Returns:
            Dict mapping successor node IDs to refined abstract states
            (currently broadcasts the same refined state to all successors)
        """
        raise NotImplementedError

    @abstractmethod
    def evaluate_assignment(
        self,
        domain: AbstractDomain,
        stmt: AssignStmt,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, AbstractDomain]:
        """
        Apply an assignment transfer function on the abstract domain,
        then broadcast to all successors.

        Args:
            domain: Current abstract domain element (state)
            stmt: Assignment AST node (AssignStmt)
            node: CFG node dict containing the assignment
            succ_edges: List of outgoing edge dicts from this node

        Returns:
            Dict mapping successor node IDs to updated abstract states
        """
        raise NotImplementedError

    @abstractmethod
    def check_assertion(
        self,
        domain: AbstractDomain,
        condition: ConditionNode,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, AbstractDomain]:
        """
        Check that the assertion condition holds for all states in the given domain.

        Contract:
        - If the assertion may be violated (i.e., there exists a state in
            'domain' that does NOT satisfy 'condition' under the abstract
            semantics), this method MUST raise AssertionError with a helpful
            message. The message SHOULD include a (possibly abstract) witness of
            violation when available.
        - Otherwise, it should return None (no exception).

                Typical default strategy for abstract domains:
                - Optionally refine/inspect the input `domain` to determine whether the
                    assertion may be violated. Implementations may raise AssertionError
                    when a definite violation is discovered.
                - The method must return a mapping from successor IDs to abstract
                    states; typically this is the same `domain` broadcast to all
                    successors (assertions do not split control flow), but concrete
                    semantics may choose to refine the domain before returning it.
        """
        raise NotImplementedError

    def evaluate_command(
        self,
        domain: AbstractDomain,
        node: dict,
        succ_edges: Sequence[dict],
    ) -> Dict[int, AbstractDomain]:
        """
        Evaluate a single CFG node on the abstract domain and return
        a mapping from successor IDs to their corresponding states.

        Dispatch rules (based on node dict structure):
        - If node["type"] == "assign" or node.get("assign"): call evaluate_assignment
        - If node["type"] in {"guard","if","while"} or node.get("guard"): call evaluate_guard
        - Else: broadcast identity to all successors (skip/nop)

        Args:
            domain: Current abstract domain element (state)
            node: CFG node dict
            succ_edges: List of outgoing edge dicts from this node

        Returns:
            Dict mapping successor node IDs to abstract states
        """
        # Assignment node
        if node.get("type") == "assign" or node.get("assign") is not None:
            stmt = node.get("assign")
            if stmt is None:
                # Malformed node; broadcast identity
                return {edge["to"]: domain for edge in succ_edges}
            return self.evaluate_assignment(domain, stmt, node, succ_edges)

        # Guard node (if/while)
        if (
            node.get("type") in {"guard", "if", "while"}
            or node.get("guard") is not None
        ):
            guard = node.get("guard")
            if guard is None:
                # Malformed node; broadcast identity
                return {edge["to"]: domain for edge in succ_edges}
            return self.evaluate_guard(domain, guard, node, succ_edges)

        # Assertion node: run assertion check then broadcast identity
        if node.get("type") == "assert" or node.get("assert") is not None:
            stmt = node.get("assert")
            if stmt is not None:
                try:
                    # Let the concrete semantic decide how to check assertions
                    result_map = self.check_assertion(domain, stmt, node, succ_edges)
                    if isinstance(result_map, dict):
                        return result_map
                except Exception as e:
                    raise e
            # Default: broadcast identity to successors
            return {edge["to"]: domain for edge in succ_edges}

        # Skip/nop or other node types: broadcast identity to all successors
        return {edge["to"]: domain for edge in succ_edges}
