#!/usr/bin/env python3
"""
Control Flow Graph (CFG) Builder and Main NRA Interface

This module provides functionality to build Control Flow Graphs from AST nodes
and serves as the main interface combining parser and CFG functionality.
The CFG represents the possible execution paths through a program and is used
as input for abstract interpretation.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

from .parser import (
    AssertStmt,
    AssignStmt,
    ASTNode,
    BoundsStmt,
    BoxNode,
    ConditionNode,
    IfStmt,
    InitStmt,
    IntervalNode,
)
from .parser import NRAParser as BaseNRAParser
from .parser import PowersetNode, VarsDeclStmt, WhileStmt


class CFGNode:
    """Represents a node in the Control Flow Graph"""

    def __init__(
        self,
        node_id: int,
        node_type: str = "basic",
        label: str = "",
        assign: AssignStmt = None,
        guard: ConditionNode = None,
        assert_cond: Optional[Union[ConditionNode, PowersetNode]] = None,
    ):
        self.id = node_id
        self.type = node_type
        self.label = label
        self.assign = assign  # For assignment nodes
        self.guard = guard  # For if/while condition nodes
        self.assert_cond = assert_cond  # For assert nodes

    def to_dict(self):
        result = {"id": self.id, "type": self.type}
        if self.label:
            result["label"] = self.label
        if self.assign is not None:
            result["assign"] = self.assign
        if self.guard is not None:
            result["guard"] = self.guard
        if self.assert_cond is not None:
            result["assert"] = self.assert_cond
        return result


class CFGEdge:
    """Represents an edge in the Control Flow Graph"""

    def __init__(
        self,
        from_node: int,
        to_node: int,
        guard=None,  # Can be ConditionNode or None (for "true")
        action=None,  # Can be AssignStmt or None
        branch=None,  # Optional: "then", "else", "loop", "exit"
    ):
        self.from_node = from_node
        self.to_node = to_node
        self.guard = guard  # Store AST node directly
        self.action = action  # Store AST node directly
        self.branch = branch  # Branch label

    def to_dict(self):
        result = {
            "from": self.from_node,
            "to": self.to_node,
        }
        if self.guard is not None:
            result["guard"] = self.guard  # AST object
        if self.action is not None:
            result["action"] = self.action  # AST object
        if self.branch is not None:
            result["branch"] = self.branch
        return result


class CFGBuilder:
    """Builds a Control Flow Graph from an AST"""

    def __init__(self):
        self.nodes: List[CFGNode] = []
        self.edges: List[CFGEdge] = []
        self.node_counter = 0
        self.guard_negated_edge_mapping = {}

    def _new_node_id(self) -> int:
        """Generate a unique node ID"""
        node_id = self.node_counter
        self.node_counter += 1
        return node_id

    def _add_node(
        self,
        node_type: str = "basic",
        label: str = "",
        assign: AssignStmt = None,
        guard: ConditionNode = None,
        assert_cond: ConditionNode = None,
    ) -> CFGNode:
        """Add a node to the CFG"""
        node_id = self._new_node_id()
        node = CFGNode(node_id, node_type, label, assign, guard, assert_cond)
        self.nodes.append(node)
        return node

    def _add_edge(
        self,
        from_node: int,
        to_node: int,
        guard=None,  # ConditionNode or None for "true"
        action=None,  # AssignStmt or None
        branch=None,  # Optional: "then", "else", "loop", "exit"
    ):
        """Add an edge to the CFG"""
        edge = CFGEdge(from_node, to_node, guard, action, branch)
        self.edges.append(edge)

    def build(self, ast: List[ASTNode]) -> Dict:
        """Build CFG from AST and return as dictionary"""
        # Extract header info: variables, global bounds, and precondition powerset
        variables: List[str] = []
        globals_by_var: Dict[str, tuple] = {}
        initial_powerset: Optional[PowersetNode] = None
        for stmt in ast:
            if isinstance(stmt, VarsDeclStmt):
                variables = stmt.variables
            elif isinstance(stmt, BoundsStmt):
                if not variables:
                    raise ValueError("'bounds' requires a preceding 'vars' declaration")
                if len(stmt.box.intervals) != len(variables):
                    raise ValueError(
                        f"bounds arity mismatch: got {len(stmt.box.intervals)} intervals for {len(variables)} vars"
                    )
                globals_by_var = {
                    variables[i]: (
                        float(stmt.box.intervals[i].lower.value),
                        float(stmt.box.intervals[i].upper.value),
                    )
                    for i in range(len(variables))
                }
            elif isinstance(stmt, InitStmt):
                initial_powerset = stmt.value

        # Add entry node
        entry_node = self._add_node("entry", "Entry")
        current_node = entry_node.id

        # Process each statement
        for stmt in ast:
            current_node = self._process_statement(stmt, current_node)

        # Add exit node
        exit_node = self._add_node("exit", "Exit")
        self._add_edge(current_node, exit_node.id)

        return {
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "guard_negated_edge_mapping": self.guard_negated_edge_mapping,
            "globals_by_var": globals_by_var,
            "variables": variables,
            "initial_powerset": initial_powerset,
        }

    def _process_statement(self, stmt: ASTNode, current_node: int) -> int:
        """Process a single statement and return the next node ID"""
        if isinstance(stmt, AssignStmt):
            return self._process_assignment(stmt, current_node)
        elif isinstance(stmt, WhileStmt):
            return self._process_while(stmt, current_node)
        elif isinstance(stmt, IfStmt):
            return self._process_if(stmt, current_node)
        elif isinstance(stmt, (VarsDeclStmt, InitStmt, BoundsStmt)):
            # Header statements do not affect control flow
            return current_node
        elif isinstance(stmt, AssertStmt):
            return self._process_assert(stmt, current_node)
        else:
            raise ValueError(f"Unknown statement type: {type(stmt)}")

    def _process_assignment(self, stmt: AssignStmt, current_node: int) -> int:
        """Process an assignment statement"""
        label = f"assign_{stmt.variable}"
        assign_node = self._add_node(
            node_type="assign", label=label, assign=stmt
        )  # Attach AST to node
        self._add_edge(current_node, assign_node.id)  # Plain edge, no action
        return assign_node.id

    def _process_while(self, stmt: WhileStmt, current_node: int) -> int:
        """Process a while loop"""

        # Create loop head node with guard
        loop_head = self._add_node(
            node_type="guard", label="Loop_Head", guard=stmt.condition
        )
        self._add_edge(current_node, loop_head.id)

        # Create loop body entry
        body_entry = self._add_node("basic", "Loop_Body_Entry")
        # Edge from loop head to body (guard is in the node, not the edge)
        self._add_edge(loop_head.id, body_entry.id, branch="loop")
        main_edge_index = len(self.edges) - 1

        # Process body statements
        current_body_node = body_entry.id
        for body_stmt in stmt.body:
            current_body_node = self._process_statement(body_stmt, current_body_node)

        # Back edge to loop head
        self._add_edge(current_body_node, loop_head.id)

        # Exit condition - use negated guard (edge to exit)
        loop_exit = self._add_node("basic", "Loop_Exit")
        self._add_edge(loop_head.id, loop_exit.id, branch="exit")
        negated_edge_index = len(self.edges) - 1

        self.guard_negated_edge_mapping[main_edge_index] = negated_edge_index

        return loop_exit.id

    def _process_assert(self, stmt: AssertStmt, current_node: int) -> int:
        """Process an assert statement by creating an assert node.

        We model `assert(c)` as a program point that must satisfy condition `c`.
        This creates a node labeled 'Assert' with the condition stored in the node.
        The failing branch is not modeled explicitly; violations are reflected
        by abstract states becoming bottom when the condition is unsatisfied.
        """
        assert_node = self._add_node(
            node_type="assert", label="Assert", assert_cond=stmt.condition
        )
        self._add_edge(current_node, assert_node.id)
        return assert_node.id

    def _process_if(self, stmt: IfStmt, current_node: int) -> int:
        """Process an if-else statement."""
        # Create if head node with guard
        if_head = self._add_node(
            node_type="guard", label="If_Head", guard=stmt.condition
        )
        self._add_edge(current_node, if_head.id)

        # Then branch entry
        then_entry = self._add_node("basic", "If_Then_Entry")
        # Edge from if_head to then branch (guard is in the node, not the edge)
        self._add_edge(if_head.id, then_entry.id, branch="then")
        main_edge_index = len(self.edges) - 1

        # Else branch entry (negated guard)
        else_entry = self._add_node("basic", "If_Else_Entry")
        # Edge from if_head to else branch (negated guard implied by branch="else")
        self._add_edge(if_head.id, else_entry.id, branch="else")
        negated_edge_index = len(self.edges) - 1
        self.guard_negated_edge_mapping[main_edge_index] = negated_edge_index

        # Process then body
        current_then_node = then_entry.id
        for s in stmt.then_body:
            current_then_node = self._process_statement(s, current_then_node)

        # Process else body
        current_else_node = else_entry.id
        for s in stmt.else_body:
            current_else_node = self._process_statement(s, current_else_node)

        # Merge node
        if_exit = self._add_node("basic", "If_Exit")
        self._add_edge(current_then_node, if_exit.id)
        self._add_edge(current_else_node, if_exit.id)

        return if_exit.id


class NRAParser:
    """Main NRA parser class with CFG building capabilities"""

    def __init__(self, grammar_file: str = "grammar.lark"):
        self.parser = BaseNRAParser(grammar_file)
        self.cfg_builder = CFGBuilder()

    def parse_file(self, filename: str) -> List[ASTNode]:
        """Parse an NRA program from a file"""
        return self.parser.parse_file(filename)

    def parse_text(self, text: str) -> List[ASTNode]:
        """Parse an NRA program from text"""
        return self.parser.parse_text(text)

    def build_cfg(self, ast: List[ASTNode]) -> Dict:
        """Build Control Flow Graph from AST"""
        return self.cfg_builder.build(ast)

    def parse_and_build_cfg(self, filename: str) -> Dict:
        """Parse file and build CFG in one step"""
        ast = self.parse_file(filename)
        return self.build_cfg(ast)


def print_cfg(cfg: Dict) -> None:
    """
    Print Control Flow Graph in a readable format

    Args:
        cfg: CFG dictionary with nodes, edges, and metadata
    """
    logging.info("\n" + "=" * 70)
    logging.info("CONTROL FLOW GRAPH")
    logging.info("=" * 70)

    # Print variables (if any)
    if cfg.get("variables"):
        logging.info("\nVariables:")
        logging.info("  " + ", ".join(cfg["variables"]))

    # Print global bounds
    if cfg.get("globals_by_var"):
        logging.info("\nGlobal Bounds:")
        for var in cfg["variables"]:
            lo, up = cfg["globals_by_var"].get(var, (None, None))
            logging.info(f"  {var}: [{lo}, {up}]")

    # Print initial powerset (if any)
    if cfg.get("initial_powerset") is not None:
        logging.info("\nInitial Powerset:")
        logging.info(f"  {cfg['initial_powerset']}")

    # Print nodes
    logging.info(f"\nNodes ({len(cfg['nodes'])}):")
    for node in cfg["nodes"]:
        node_type = node.get("type", "basic")
        label = node.get("label", "")
        node_str = f"  Node {node['id']}: {node_type}"
        if label:
            node_str += f" - {label}"
        if "assert" in node:
            node_str += f" Assert: {node['assert'].to_str()}"
        logging.info(node_str)

    # Print edges
    logging.info(f"\nEdges ({len(cfg['edges'])}):")
    for i, edge in enumerate(cfg["edges"]):
        from_node = edge["from"]
        to_node = edge["to"]
        guard = edge.get("guard")
        action = edge.get("action")

        edge_str = f"  Edge {i}: {from_node} -> {to_node}"
        if guard:
            edge_str += f" [guard: {guard}]"
        if action:
            edge_str += f" [action: {action}]"
        logging.info(edge_str)

    logging.info("=" * 70 + "\n")


def _cfg_to_json_serializable(cfg_dict: Dict) -> Dict:
    """Convert CFG dict containing AST nodes to JSON-serializable structure."""

    def edge_type(e: Dict) -> str:
        if e.get("action") is not None:
            return "assignment"
        if e.get("guard") is not None:
            return "guard"
        return "plain"

    nodes = []
    for n in cfg_dict.get("nodes", []):
        node_obj = {"id": n.get("id"), "type": n.get("type")}
        if "label" in n:
            node_obj["label"] = n["label"]
        if "assert" in n:
            if isinstance(n["assert"], PowersetNode):
                node_obj["assert_cond"] = serialize_powerset(n["assert"])
            else:
                node_obj["assert_cond"] = n["assert"].to_str()
        nodes.append(node_obj)

    edges = []
    for e in cfg_dict.get("edges", []):
        edges.append(
            {
                "from": e.get("from"),
                "to": e.get("to"),
                "type": edge_type(e),
                "guard": None if e.get("guard") is None else str(e.get("guard")),
                "action": None if e.get("action") is None else str(e.get("action")),
            }
        )

    # Serialize precondition powerset into a JSON-friendly dict structure
    def serialize_interval(interval: IntervalNode):
        def val_to_num(n):
            v = n.value if hasattr(n, "value") else n
            return v

        return [val_to_num(interval.lower), val_to_num(interval.upper)]

    def serialize_box(box: BoxNode, vars_order: List[str]):
        # If variable order matches number of intervals, map to dict; else return list
        if isinstance(vars_order, list) and len(vars_order) == len(box.intervals):
            return {
                vars_order[i]: serialize_interval(interval)
                for i, interval in enumerate(box.intervals)
            }
        else:
            return [serialize_interval(interval) for interval in box.intervals]

    def serialize_powerset(ps):
        if ps is None:
            return None
        try:
            vars_order = cfg_dict.get("variables", [])
            return [serialize_box(b, vars_order) for b in ps.boxes]
        except Exception:
            return str(ps)

    return {
        "nodes": nodes,
        "edges": edges,
        "globals_by_var": cfg_dict.get("globals_by_var", {}),
        "guard_negated_edge_mapping": cfg_dict.get("guard_negated_edge_mapping", {}),
        "variables": cfg_dict.get("variables", []),
        "initial_powerset": serialize_powerset(cfg_dict.get("initial_powerset")),
    }


def _write_cfg_dot(cfg_dict: Dict, out_base_path: str) -> str:
    """Write CFG to a DOT file and return the .dot path."""
    lines: List[str] = ["digraph CFG {", "  rankdir=LR;"]
    for n in cfg_dict.get("nodes", []):
        node_id = str(n.get("id"))
        base_label = n.get("label") or n.get("type", "node")
        # Show node id explicitly in the label for easier debugging/reading
        label = f"[{node_id}] {base_label}"
        # Shapes are hints only for DOT consumers
        ntype = n.get("type", "basic")
        if ntype in ("loop_head",):
            shape = "diamond"
        elif ntype in ("entry", "exit"):
            shape = "oval"
        else:
            shape = "ellipse"
        lines.append(f'  {node_id} [label="{label}" shape={shape}]')
    for e in cfg_dict.get("edges", []):
        src = str(e.get("from"))
        dst = str(e.get("to"))
        if e.get("action") is not None:
            color = "#1b9e77"
            label = str(e.get("action"))
        elif e.get("guard") is not None:
            color = "#d95f02"
            label = str(e.get("guard"))
        else:
            color = "#555555"
            label = ""
        attr = f' [color="{color}" fontcolor="{color}" label="{label}"]'
        lines.append(f"  {src} -> {dst}{attr}")
    lines.append("}")
    dot_path = out_base_path + ".dot"
    with open(dot_path, "w") as f:
        f.write("\n".join(lines))
    return dot_path


def _render_cfg_image(cfg_dict: Dict, out_base_path: str) -> Tuple[bool, str]:
    """
    Render CFG as an image using Graphviz.

    Returns (success, path). On failure, writes a .dot file and returns its path.
    """
    try:
        from graphviz import Digraph

        dot = Digraph("CFG", format="png")
        dot.attr(rankdir="LR")

        # Add nodes
        for n in cfg_dict.get("nodes", []):
            node_id = str(n.get("id"))
            base_label = n.get("label") or n.get("type", "node")
            # Show node id explicitly in the label for easier debugging/reading
            label = f"[{node_id}] {base_label}"
            shape = "ellipse"
            ntype = n.get("type", "basic")
            if ntype in ("loop_head",):
                shape = "diamond"
            elif ntype in ("entry", "exit"):
                shape = "oval"
            dot.node(node_id, label=label, shape=shape)

        # Add edges with colors
        for e in cfg_dict.get("edges", []):
            src = str(e.get("from"))
            dst = str(e.get("to"))
            guard_obj = e.get("guard")
            action_obj = e.get("action")

            if action_obj is not None:
                color = "#1b9e77"  # green
                label = str(action_obj)
            elif guard_obj is not None:
                color = "#d95f02"  # orange/red
                label = str(guard_obj)
            else:
                color = "#555555"
                label = ""

            dot.edge(src, dst, label=label, color=color, fontcolor=color)

        out_path = dot.render(out_base_path, cleanup=True)
        return True, out_path
    except Exception:
        # Fallback: write DOT file manually
        try:
            dot_path = _write_cfg_dot(cfg_dict, out_base_path)
            return False, dot_path
        except Exception:
            return False, out_base_path + ".dot"


def export_cfg_to_dot(cfg_dict: Dict, out_base_path: str) -> str:
    """
    Write CFG as a DOT file unconditionally.

    Args:
        cfg_dict: CFG structure returned by CFGBuilder.build
        out_base_path: Output base path without extension

    Returns:
        The path to the written .dot file
    """
    return _write_cfg_dot(cfg_dict, out_base_path)


def export_cfg_for_input(input_path: str, grammar_file: str = "grammar.lark") -> Dict:
    """
    Parse the given input program, build its CFG, and export JSON and image.

    Returns a dict with keys: json_path, image_path, image_success.
    """
    import json
    import os

    parser = NRAParser(grammar_file)
    ast = parser.parse_file(input_path)
    cfg_dict = parser.build_cfg(ast)

    base = os.path.splitext(input_path)[0]
    out_base = base + "_cfg"

    # JSON export
    json_path = out_base + ".json"
    serializable = _cfg_to_json_serializable(cfg_dict)
    with open(json_path, "w") as jf:
        json.dump(serializable, jf, indent=2)

    # Image export (PNG via graphviz, fallback to DOT)
    success, path = _render_cfg_image(cfg_dict, out_base)

    return {"json_path": json_path, "image_path": path, "image_success": success}
