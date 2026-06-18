#!/usr/bin/env python3
"""
Abstract Interpreter with Synchronous Forward Pass

This module provides an abstract interpreter that:
- Takes a CFG (as produced by src/cfg.py),
- A semantic instance implementing AbstractSemantic (new edge-aware API),
- And an initial abstract state (AbstractDomain),
and computes a forward fixed point using a synchronous forward pass approach.

Key features:
- All control points are updated simultaneously each iteration
- Per-successor transfer using semantic.evaluate_command(domain, node, succ_edges)
- After all nodes processed: Join → Ω → Widen pipeline
- Prints only changed nodes per iteration
"""

from __future__ import annotations

import csv
import datetime
import logging
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .canonicalization import Canonicalization
from .domains import (
    AbstractDomain,
    BoundedBoxDomain,
    PowerSetBoundedBoxDomain,
    PowerSetDomain,
)
from .parser import AssertStmt, ConditionNode, PowersetNode
from .semantics import AbstractSemantic


class AbstractInterpreter:
    """
    Abstract interpreter with synchronous forward pass.
    """

    def __init__(
        self,
        *,
        cfg: Dict,
        semantic: AbstractSemantic,
        init: AbstractDomain,
        var_names: Optional[Sequence[str]] = None,
        globals_by_var: Optional[Dict[str, Tuple[float, float]]] = None,
        epsilon: float = 0.0,
        max_guard_box_refinement_count_per_iteration: int = 0,
        max_assertion_refinement_count_per_iteration: int = 0,
        apply_widening: bool = True,
        apply_narrowing: bool = True,
        max_phase1_iteration: int = 100,
        max_phase2_iteration: int = 100,
        max_post_phase_iteration: int = 0,
        canonicalization: Optional[Canonicalization] = None,
        box_checker=None,
        output_dir: Optional[str] = None,
        max_workers: Optional[int] = None,
        rounding_digits: Optional[int] = None,
        k_collapsor: Optional[int] = None,
    ):
        """
        Initialize the abstract interpreter.

        Args:
            max_guard_box_refinement_count_per_iteration: refinement budget for guards in phase 2
            max_assertion_refinement_count_per_iteration: refinement budget for assertions in phase 2
            apply_widening: whether phase 1 should widen at loop heads
            apply_narrowing: whether phase 2 should apply narrowing after joins
            max_phase1_iteration: iteration budget for phase 1
            max_phase2_iteration: iteration budget for phase 2
            max_post_phase_iteration: iteration budget for post phase (0 to disable)
            canonicalization: Optional canonicalization instance for refinement tracking
            box_checker: BoxChecker instance for checking assertions
            max_workers: Maximum number of worker processes for parallel narrowing. If None, uses sequential execution.
            rounding_digits: Number of decimal digits to round bounds to after canonicalization in phase 2. If None, no rounding.
            k_collapsor: Maximum number of disjuncts allowed before applying k-collapsor in widening. If None, no collapsing is applied.
        """
        self.cfg = cfg
        self.semantic = semantic
        self.init = init
        self.var_names = list(var_names) if var_names is not None else None
        self.globals_by_var = globals_by_var
        self.epsilon = float(epsilon)
        self.max_guard_box_refinement_count_per_iteration = (
            max_guard_box_refinement_count_per_iteration
        )
        self.max_assertion_refinement_count_per_iteration = (
            max_assertion_refinement_count_per_iteration
        )
        self.apply_widening = apply_widening
        self.apply_narrowing = apply_narrowing
        self.max_phase1_iteration = max_phase1_iteration
        self.max_phase2_iteration = max_phase2_iteration
        self.max_post_phase_iteration = max_post_phase_iteration
        self.canonicalization = canonicalization
        self.box_checker = box_checker
        self.output_dir = output_dir
        self.max_workers = max_workers
        self.rounding_digits = rounding_digits
        self.k_collapsor = k_collapsor

        # Timing data structure: phase -> list of per-iteration timing dicts
        # Each dict contains: iteration, pre, step, narrow_or_widen, post, start_iso, end_hhmmss
        from collections import defaultdict

        self.timing_data = defaultdict(list)

        self.nodes_by_id: Dict[int, dict] = {}
        self.out_edges_by_id: Dict[int, List[dict]] = defaultdict(list)
        self.in_edges_by_id: Dict[int, List[dict]] = defaultdict(list)
        self.all_node_ids: List[int] = []
        self.entry_id: Optional[int] = None
        self.loop_head_ids = set()
        self.assert_node_ids: List[int] = []
        self.states: Dict[int, AbstractDomain] = {}
        self.phase1_states: Optional[Dict[int, AbstractDomain]] = None
        self.phase2_states: Optional[Dict[int, AbstractDomain]] = None
        self.post_phase_states: Optional[Dict[int, AbstractDomain]] = None
        self.init_is_states = False

    def _count_boxes_in_state(self, st) -> int:
        """Return number of boxes represented by an abstract state."""
        try:
            # PowerSetDomain with .elements
            if isinstance(st, PowerSetDomain) and hasattr(st, "elements"):
                return len(list(st.elements))
            # BoundedBoxDomain-like single box
            if hasattr(st, "intervals"):
                return 1
        except Exception:
            pass
        return 0

    def _save_states_to_csv(self, states: Dict[int, AbstractDomain], filename: str):
        """Save the given states to a CSV file."""
        if self.output_dir is None or not self.var_names:
            return
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            # Header
            header = ["node_id"]
            for var in self.var_names:
                header.extend([f"{var}_lower", f"{var}_upper"])
            writer.writerow(header)
            # Rows
            for nid in sorted(states.keys()):
                st = states[nid]
                if (
                    isinstance(st, PowerSetDomain)
                    and getattr(st, "base_domain_class", None) is BoundedBoxDomain
                ):
                    for box in st.elements:
                        row = [nid]
                        for iv in box.intervals:
                            row.extend([iv.lower, iv.upper])
                        writer.writerow(row)

    @staticmethod
    def _states_equal(a: AbstractDomain, b: AbstractDomain) -> bool:
        """Domain-agnostic equality via __eq__."""
        return a == b

    @staticmethod
    def _entry_node_id(cfg: Dict) -> int:
        """Find the entry node id; fallback to the smallest id if not labeled."""
        nodes = cfg.get("nodes", [])
        for n in nodes:
            if n.get("type") == "entry":
                return int(n["id"])
        # Fallback: min id
        return min(int(n["id"]) for n in nodes)

    def initialize_graph_and_states(self):
        """
        Build graph helper structures and initialize `states` mapping.

        Stores the helper structures on the interpreter instance and
        prints the initial abstract states.
        """
        if self.cfg is None or self.init is None:
            raise ValueError(
                "CFG and initial state must be provided before initialization"
            )

        cfg = self.cfg
        init = self.init
        init_is_states = self.init_is_states

        nodes_by_id: Dict[int, dict] = {}
        out_edges_by_id: Dict[int, List[dict]] = defaultdict(list)
        in_edges_by_id: Dict[int, List[dict]] = defaultdict(list)

        for n in cfg.get("nodes", []):
            node_id = int(n["id"])
            nodes_by_id[node_id] = n

        for e in cfg.get("edges", []):
            from_id = int(e["from"])
            to_id = int(e["to"])
            out_edges_by_id[from_id].append(e)
            in_edges_by_id[to_id].append(e)

        all_node_ids = sorted(nodes_by_id.keys())
        entry_id = self._entry_node_id(cfg)

        # Cache assertion nodes once for later stats/termination checks
        self.assert_node_ids = sorted(
            nid for nid, n in nodes_by_id.items() if n.get("type") == "assert"
        )

        # Initialize states: entry gets init (or passed map), others get bottom
        states: Dict[int, AbstractDomain] = {}
        if init_is_states:
            provided: Dict[int, AbstractDomain] = init  # type: ignore
            for node_id in all_node_ids:
                if node_id in provided:
                    states[node_id] = provided[node_id]
                else:
                    sample = next(iter(provided.values()))
                    states[node_id] = sample.bottom()
        else:
            for node_id in all_node_ids:
                if node_id == entry_id:
                    states[node_id] = init  # type: ignore
                else:
                    states[node_id] = init.bottom()  # type: ignore

        # CFGBuilder currently marks loop heads as type "guard" with label
        # "Loop_Head". Accept either explicit "loop_head" type or the
        # conventional label to be robust to both styles.
        loop_head_ids = set()
        for n in cfg.get("nodes", []):
            nid = int(n["id"])
            ntype = n.get("type")
            label = n.get("label")
            if ntype == "loop_head" or (
                isinstance(label, str) and label == "Loop_Head"
            ):
                loop_head_ids.add(nid)

        self.nodes_by_id = nodes_by_id
        self.out_edges_by_id = out_edges_by_id
        self.in_edges_by_id = in_edges_by_id
        self.all_node_ids = all_node_ids
        self.entry_id = entry_id
        self.states = states
        self.loop_head_ids = loop_head_ids

        logging.debug("[INIT] Initial abstract states at all control points:")
        for node_id in sorted(self.states.keys()):
            logging.debug(
                f"  Node {node_id}: {self.format_state(self.states[node_id])}"
            )

        self.phase1_states = None
        self.phase2_states = None

        return self.states

    def format_state(self, st: AbstractDomain) -> str:
        """Format a single abstract state for printing."""
        try:
            if hasattr(st, "to_string_with_ids"):
                return st.to_string_with_ids()
            if hasattr(st, "to_string"):
                return st.to_string()
        except Exception:
            pass
        return str(st)

    def print_states(
        self,
        states: Dict[int, AbstractDomain],
        node_transfers: Dict[int, Tuple[AbstractDomain, Dict[int, AbstractDomain]]],
        log_level: int = logging.DEBUG,
    ):
        """Print the states and transfer info similarly to the previous implementation."""
        logging.log(log_level, "\nCurrent control points:")
        for node_id in sorted(states.keys()):
            state_str = self.format_state(states[node_id])
            changed_marker = ""

            if node_id in node_transfers:
                in_state, succ_map = node_transfers[node_id]
                in_state_str = self.format_state(in_state)
                if succ_map:
                    succ_parts = []
                    for succ_id in sorted(succ_map.keys()):
                        out_state_str = self.format_state(succ_map[succ_id])
                        succ_parts.append(f"node {succ_id}: {out_state_str}")
                    output_str = ", ".join(succ_parts)
                    logging.log(
                        log_level,
                        f"  Node {node_id}: input: {in_state_str} → output: {output_str}{changed_marker}",
                    )
                else:
                    logging.log(
                        log_level,
                        f"  Node {node_id}: input: {in_state_str} → no successors{changed_marker}",
                    )
            else:
                logging.log(log_level, f"  Node {node_id}: {state_str}{changed_marker}")

    def fixedpoint_step(
        self,
        nodes_by_id: Dict[int, dict],
        out_edges_by_id: Dict[int, List[dict]],
        all_node_ids: List[int],
        semantic: AbstractSemantic,
        prev_states: Dict[int, AbstractDomain],
        join_with_previous_state: bool = False,
        skip_loop_else_branches: bool = False,
    ):
        """
        Perform one synchronous forward pass step.

        If join_with_previous_state is True, uses inflationary update: candidate[n] = prev[n] ⊔ (⊔ incoming[n])
        to ensure prev[n] ⊑ candidate[n], which helps with widening convergence.

        If False, uses non-inflationary update: candidate[n] = ⊔ incoming[n]
        allowing narrowing to refine/reduce the state.

        If skip_loop_else_branches is True, skips else-branch contributions for loop-head (while) nodes.

        Returns (candidate_states, node_transfers, changed_nodes).
        """
        incoming: Dict[int, List[AbstractDomain]] = {nid: [] for nid in all_node_ids}
        node_transfers: Dict[int, Tuple[AbstractDomain, Dict[int, AbstractDomain]]] = {}
        to_bottom: Set[int] = set()

        # Step 1: Compute successor maps and collect incoming states
        for node_id in all_node_ids:
            in_state = prev_states[node_id]
            if in_state is None or in_state.is_bottom():
                continue

            node = nodes_by_id[node_id]
            succ_edges = out_edges_by_id.get(node_id, [])
            succ_map = semantic.evaluate_command(in_state, node, succ_edges)

            node_transfers[node_id] = (in_state, dict(succ_map))

            # Map successor 'to' -> index so we can detect true/else ordering
            succ_index_by_to = {int(e.get("to")): i for i, e in enumerate(succ_edges)}

            for succ_id, out_state in succ_map.items():
                if out_state.is_bottom():
                    continue

                # Determine succ index; default to 0 (true branch) if unknown
                try:
                    sid = int(succ_id)
                except Exception as e:
                    logging.exception(e)
                    sid = succ_id
                idx = succ_index_by_to.get(sid, 0)

                # Debug print
                # print(
                #     f"Debug: node_id={node_id}, succ_id={succ_id}, idx={idx}, skip={skip_loop_else_branches}, in_loop={node_id in self.loop_head_ids}"
                # )

                # Skip else-branch contributions if skipping and for loop-head nodes
                if (
                    skip_loop_else_branches
                    and idx > 0
                    and node_id in self.loop_head_ids
                ):
                    # print(skip_loop_else_branches, idx, node_id)
                    logging.info(
                        f"Skipping else-branch contribution from loop-head node {node_id} to successor {succ_id}"
                    )
                    to_bottom.add(succ_id)
                    continue

                incoming[succ_id].append(out_state)

        # Step 2: Compute candidate states
        candidate_states: Dict[int, AbstractDomain] = {}
        for nid in all_node_ids:
            prev = prev_states[nid]
            incoming_states = incoming[nid]

            if incoming_states:
                # Join all incoming states
                joined = incoming_states[0]
                for st in incoming_states[1:]:
                    joined = joined.join(st)

                if (
                    join_with_previous_state
                    and prev is not None
                    and not prev.is_bottom()
                ):
                    candidate_states[nid] = prev.join(joined)
                else:
                    candidate_states[nid] = joined
            else:
                # No incoming -- preserve previous state
                candidate_states[nid] = prev

        # Set skipped successors to bottom
        for nid in to_bottom:
            candidate_states[nid] = candidate_states[nid].bottom()

        # Step 3: Identify changed nodes
        changed_nodes = set()
        for nid in all_node_ids:
            if not self._states_equal(candidate_states[nid], prev_states[nid]):
                changed_nodes.add(nid)

        return candidate_states, node_transfers, changed_nodes

    @staticmethod
    def _box_diameter(box) -> float:
        """Conservative diameter: max side length across dimensions."""
        try:
            if hasattr(box, "diameter"):
                return float(box.diameter())
        except Exception:
            pass
        try:
            return max(float(iv.upper) - float(iv.lower) for iv in box.intervals)
        except Exception:
            return float("inf")

    @staticmethod
    def _box_volume(box) -> float:
        """Volume: product of side lengths across dimensions."""
        try:
            return box.volume()
        except Exception:
            return 0.0

    def _handle_condition_assertion(
        self, boxes, condition
    ) -> Tuple[int, int, int, float, float, List[str]]:
        inside = 0
        outside = 0
        unknown = 0
        max_unknown_diam = 0.0
        max_outside_diam = 0.0
        degree = getattr(self.semantic, "degree", None)
        results = self.box_checker.check_boxes(
            boxes=boxes,
            condition=condition,
            handelman_degree=degree,
        )
        classifications = [result for result, _ in results]
        for i, res in enumerate(classifications):
            box = boxes[i]
            logging.debug(f"[PHASE2][Assertion] Box {box}: result={res}")
            if res == "inside":
                inside += 1
            elif res == "outside":
                outside += 1
                diam = self._box_diameter(box)
                if diam > max_outside_diam:
                    max_outside_diam = diam
            else:
                unknown += 1
                diam = self._box_diameter(box)
                if diam > max_unknown_diam:
                    max_unknown_diam = diam

        return (
            inside,
            outside,
            unknown,
            max_unknown_diam,
            max_outside_diam,
            classifications,
        )

    def _handle_powerset_assertion(
        self, boxes, condition
    ) -> Tuple[int, int, int, float, float, List[str]]:
        inside = 0
        outside = 0
        unknown = 0
        max_unknown_diam = 0.0
        max_outside_diam = 0.0
        cond_powerset = PowerSetBoundedBoxDomain(
            value=condition.boxes,
            var_names=self.var_names,
            globals_by_var=self.globals_by_var or {},
        )
        # Classify elements
        inside_elements, outside_elements, unknown_elements = (
            PowerSetDomain.classify_elements_against_powerset(boxes, cond_powerset)
        )
        logging.debug("Classification results for assertion powerset:")
        for elem in inside_elements:
            logging.debug(f"[PHASE2][Assertion] Inside: {str(elem)}")
        for elem in outside_elements:
            logging.debug(f"[PHASE2][Assertion] Outside: {str(elem)}")
        for elem in unknown_elements:
            logging.debug(f"[PHASE2][Assertion] Unknown: {str(elem)}")
        inside = len(inside_elements)
        outside = len(outside_elements)
        unknown = len(unknown_elements)
        box_to_class = {}
        for box in inside_elements:
            box_to_class[box] = "inside"
        for box in outside_elements:
            box_to_class[box] = "outside"
        for box in unknown_elements:
            box_to_class[box] = "unknown"
        classifications = [box_to_class[box] for box in boxes]
        if unknown_elements:
            max_unknown_diam = max(self._box_diameter(box) for box in unknown_elements)
        if outside_elements:
            max_outside_diam = max(self._box_diameter(box) for box in outside_elements)
        return (
            inside,
            outside,
            unknown,
            max_unknown_diam,
            max_outside_diam,
            classifications,
        )

    def _assertion_box_stats(self, states: Dict[int, AbstractDomain]) -> Tuple[
        int,
        int,
        int,
        float,
        float,
        float,
        float,
        Dict[int, List[Tuple[BoundedBoxDomain, str]]],
    ]:
        """Return (inside, outside, unknown, max_unknown_diameter, max_outside_diameter, total_volume, safe_volume) across all assert nodes."""
        # Only meaningful for PowerSet[BoundedBoxDomain] + semantics that can classify.
        if not self.assert_node_ids:
            return (0, 0, 0, 0.0, 0.0, 0.0, 0.0, {})

        total_inside = 0
        total_outside = 0
        total_unknown = 0
        total_max_unknown_diam = 0.0
        total_max_outside_diam = 0.0
        total_volume = 0.0
        safe_volume = 0.0
        assertion_details: Dict[int, List[Tuple[BoundedBoxDomain, str]]] = {}

        for nid in self.assert_node_ids:
            node = self.nodes_by_id.get(nid, {})
            cond = node.get("assert")
            st = states.get(nid)
            if (
                cond is None
                or st is None
                or not isinstance(st, PowerSetDomain)
                or getattr(st, "base_domain_class", None) is not BoundedBoxDomain
            ):
                continue

            boxes = list(st.elements)
            if isinstance(cond, ConditionNode):
                (
                    inside,
                    outside,
                    unknown,
                    max_unknown_diam,
                    max_outside_diam,
                    classifications,
                ) = self._handle_condition_assertion(boxes, cond)
            elif isinstance(cond, PowersetNode):
                (
                    inside,
                    outside,
                    unknown,
                    max_unknown_diam,
                    max_outside_diam,
                    classifications,
                ) = self._handle_powerset_assertion(boxes, cond)
            else:
                continue

            assertion_details[nid] = list(zip(boxes, classifications))

            for box, classification in zip(boxes, classifications):
                vol = self._box_volume(box)
                total_volume += vol
                if classification == "inside":
                    safe_volume += vol

            total_inside += inside
            total_outside += outside
            total_unknown += unknown
            if max_unknown_diam > total_max_unknown_diam:
                total_max_unknown_diam = max_unknown_diam
            if max_outside_diam > total_max_outside_diam:
                total_max_outside_diam = max_outside_diam

        return (
            total_inside,
            total_outside,
            total_unknown,
            total_max_unknown_diam,
            total_max_outside_diam,
            total_volume,
            safe_volume,
            assertion_details,
        )

    def _write_assertion_csvs(
        self, assertion_details: Dict[int, List[Tuple[BoundedBoxDomain, str]]]
    ):
        """Write CSV files for assertions."""
        if self.output_dir is not None:
            for nid, box_results in assertion_details.items():
                cond = self.nodes_by_id[nid].get("assert")
                cond_str = str(cond) if cond is not None else ""
                filename = os.path.join(self.output_dir, f"assertion_{nid}.csv")
                with open(filename, "w", newline="") as csvfile:
                    writer = csv.writer(csvfile)
                    # Header
                    header = ["assertion_node_id", "assertion_condition", "result"]
                    for var in self.var_names:
                        header.extend([f"{var}_lower", f"{var}_upper"])
                    writer.writerow(header)
                    # Rows
                    for box, result in box_results:
                        row = [nid, cond_str, result]
                        for iv in box.intervals:
                            row.extend([iv.lower, iv.upper])
                        writer.writerow(row)

    def _write_timing_csv(self):
        """Write timing CSV with all collected iteration timings for each phase."""
        if not self.output_dir:
            return

        base = os.path.basename(self.output_dir)
        # base may be expr_<program>_<timestamp> or log_<program>_<timestamp>
        if base.startswith("expr_"):
            suffix = base[len("expr_") :]
        elif base.startswith("log_"):
            suffix = base[len("log_") :]
        else:
            suffix = base

        filename = os.path.join(self.output_dir, f"stats_{suffix}.csv")

        with open(filename, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            # Header
            writer.writerow(
                [
                    "phase",
                    "iteration",
                    "pre_s",
                    "step_s",
                    "narrow_or_widen_s",
                    "post_s",
                    "total_s",
                    "min_boxes",
                    "max_boxes",
                    "avg_boxes",
                ]
            )
            for phase, entries in sorted(self.timing_data.items()):
                for e in entries:
                    writer.writerow(
                        [
                            phase,
                            e.get("iteration"),
                            f"{e.get('pre'):.6f}",
                            f"{e.get('step'):.6f}",
                            f"{e.get('narrow_or_widen'):.6f}",
                            f"{e.get('post'):.6f}",
                            f"{e.get('total'):.6f}",
                            e.get("min_boxes"),
                            e.get("max_boxes"),
                            f"{e.get('avg_boxes'):.6f}",
                        ]
                    )

    def interpret(self):
        logging.info("[INTERPRET] Starting interpretation")
        self.initialize_graph_and_states()
        self.interpret_phase1()
        self._save_states_to_csv(self.phase1_states, "phase1_states.csv")
        (
            inside_cnt,
            outside_cnt,
            unknown_cnt,
            max_unknown_diam,
            max_outside_diam,
            total_volume,
            safe_volume,
            assertion_details,
        ) = self._assertion_box_stats(self.phase1_states)
        logging.info(
            "[INTERPRET] Phase 1 completed. Assertion stats: "
            f"inside={inside_cnt}, outside={outside_cnt}, "
            f"unknown={unknown_cnt}, max_unknown_diameter={max_unknown_diam:.6g}, max_outside_diameter={max_outside_diam:.6g}"
        )
        if unknown_cnt == 0 and outside_cnt == 0:
            logging.info(
                "[INTERPRET] All boxes inside after phase 1, skipping phase 2 and post phase"
            )
            result = self.phase1_states
        else:
            result = self.interpret_phase2(
                skip_loop_else_branches=True,
                max_iteration_count=self.max_phase2_iteration,
                initial_states=self.phase1_states,
            )
            self._save_states_to_csv(result, "phase2_states.csv")
            logging.info("[INTERPRET] Phase 2 completed")
            if self.max_post_phase_iteration > 0:
                (
                    inside_cnt,
                    outside_cnt,
                    unknown_cnt,
                    max_unknown_diam,
                    max_outside_diam,
                    total_volume,
                    safe_volume,
                    assertion_details,
                ) = self._assertion_box_stats(result)
                if unknown_cnt == 0 and outside_cnt == 0:
                    logging.info(
                        "[INTERPRET] All boxes inside after phase 2, skipping post phase"
                    )
                else:
                    result = self.interpret_phase2(
                        skip_loop_else_branches=False,
                        max_iteration_count=self.max_post_phase_iteration,
                        initial_states=self.phase2_states,
                    )
                    self._save_states_to_csv(result, "post_phase_states.csv")
                    logging.info("[INTERPRET] Post phase completed")
        (
            inside_cnt,
            outside_cnt,
            unknown_cnt,
            max_unknown_diam,
            max_outside_diam,
            total_volume,
            safe_volume,
            assertion_details,
        ) = self._assertion_box_stats(result)
        logging.info(
            "[INTERPRET] Final assertion stats: "
            f"inside={inside_cnt}, outside={outside_cnt}, "
            f"unknown={unknown_cnt}, max_unknown_diameter={max_unknown_diam:.6g}, max_outside_diameter={max_outside_diam:.6g}, "
            f"total_volume={total_volume:.6g}, safe_volume={safe_volume:.6g}"
        )
        self._write_assertion_csvs(assertion_details)
        # Write timing CSV for all phases
        try:
            self._write_timing_csv()
        except Exception:
            logging.exception("Failed to write timing CSV")

        logging.info("[INTERPRET] Interpretation completed")
        return result

    def interpret_phase1(self) -> Dict[int, AbstractDomain]:
        """
        Phase 1 interpretation with widening applied at every control point.
        Enables omega reductions and disables refinements.
        """

        states = dict(self.states)
        semantic = self.semantic
        if semantic is None:
            raise ValueError("Semantic instance must be provided")

        max_iteration_count = self.max_phase1_iteration
        apply_widening = self.apply_widening

        # Enable omega reductions on domains
        for state in states.values():
            if hasattr(state, "apply_omega"):
                state.apply_omega = True

        # Disable semantic refinements
        semantic.max_guard_box_refinement_count_per_iteration = 0
        semantic.max_assertion_refinement_count_per_iteration = 0

        iteration = 0
        while iteration < max_iteration_count:
            iteration += 1
            logging.debug(f"[PHASE1] Starting iteration {iteration}")

            iter_start = time.time()
            # PRE: work up to fixedpoint_step
            pre_start = iter_start
            prev_states = dict(states)
            pre_end = time.time()
            pre_time = pre_end - pre_start
            logging.debug(f"[PHASE1][Iter {iteration}] pre={pre_time:.6f}s")

            # STEP: fixedpoint step
            step_start = time.time()
            candidate_states, node_transfers, changed_nodes = self.fixedpoint_step(
                self.nodes_by_id,
                self.out_edges_by_id,
                self.all_node_ids,
                semantic,
                prev_states,
                join_with_previous_state=True,
                skip_loop_else_branches=False,
            )
            step_end = time.time()
            step_time = step_end - step_start
            logging.debug(f"[PHASE1][Iter {iteration}] step={step_time:.6f}s")

            # NARROW/WIDEN: apply widening in phase1
            widen_start = time.time()
            for nid in self.all_node_ids:
                prev = prev_states[nid]
                cand = candidate_states[nid]
                if (
                    apply_widening
                    and prev
                    and not prev.is_bottom()
                    and cand
                    and not cand.is_bottom()
                    and nid != self.entry_id
                ):
                    try:
                        widened = prev.widen(cand, self.k_collapsor)
                        if not self._states_equal(widened, cand):
                            logging.debug(
                                f"[PHASE1][Iter {iteration}] Widening at node {nid}: {self.format_state(prev)} ▽ {self.format_state(cand)} = {self.format_state(widened)}"
                            )
                        cand = widened
                    except Exception:
                        pass
                states[nid] = cand
            widen_end = time.time()
            widen_time = widen_end - widen_start
            logging.debug(f"[PHASE1][Iter {iteration}] widen={widen_time:.6f}s")

            # POST: remaining work (printing, convergence checks)
            post_start = time.time()
            logging.debug(f"[PHASE1] Iteration {iteration} — All control points:")
            self.print_states(states, node_transfers, log_level=logging.INFO)

            # Check convergence
            if all(
                self._states_equal(states[nid], prev_states[nid])
                for nid in self.all_node_ids
            ):
                logging.info(
                    f"[PHASE1] Phase1 fixed point reached after {iteration} iterations."
                )
                post_end = time.time()
                post_time = post_end - post_start
                logging.debug(f"[PHASE1][Iter {iteration}] post={post_time:.6f}s")
                # record iteration timings and box stats
                total_time = pre_time + step_time + widen_time + post_time
                counts = [
                    self._count_boxes_in_state(states[nid]) for nid in self.all_node_ids
                ]
                min_boxes = min(counts) if counts else 0
                max_boxes = max(counts) if counts else 0
                avg_boxes = sum(counts) / len(counts) if counts else 0.0
                self.timing_data["phase1"].append(
                    {
                        "iteration": iteration,
                        "pre": pre_time,
                        "step": step_time,
                        "narrow_or_widen": widen_time,
                        "post": post_time,
                        "total": total_time,
                        "min_boxes": min_boxes,
                        "max_boxes": max_boxes,
                        "avg_boxes": avg_boxes,
                    }
                )
                break

            post_end = time.time()
            post_time = post_end - post_start
            logging.debug(f"[PHASE1][Iter {iteration}] post={post_time:.6f}s")

            # record iteration timings
            total_time = pre_time + step_time + widen_time + post_time
            counts = [
                self._count_boxes_in_state(states[nid]) for nid in self.all_node_ids
            ]
            min_boxes = min(counts) if counts else 0
            max_boxes = max(counts) if counts else 0
            avg_boxes = sum(counts) / len(counts) if counts else 0.0
            self.timing_data["phase1"].append(
                {
                    "iteration": iteration,
                    "pre": pre_time,
                    "step": step_time,
                    "narrow_or_widen": widen_time,
                    "post": post_time,
                    "total": total_time,
                    "min_boxes": min_boxes,
                    "max_boxes": max_boxes,
                    "avg_boxes": avg_boxes,
                }
            )

        # Check if fixed point was not reached
        if iteration >= max_iteration_count:
            raise ValueError(
                f"Phase 1 did not reach a fixed point after {max_iteration_count} iterations."
            )

        self.phase1_states = states
        self.states = states
        return states

    def interpret_phase2(
        self,
        skip_loop_else_branches: bool,
        max_iteration_count: int,
        initial_states: Dict[int, AbstractDomain],
    ) -> Dict[int, AbstractDomain]:
        """
        Phase interpretation (narrowing phase):
        - Do NOT use widening
        - Turn OFF omega in semantics
        - Turn ON refinements by setting refinement count to refinement_count
        Starts from initial_states.
        Returns the mapping node_id -> abstract state after the phase.
        """
        phase = (
            "narrowing_skip_else"
            if skip_loop_else_branches
            else "narrowing_include_else"
        )
        start_time = time.time()
        semantic = self.semantic
        if semantic is None:
            raise ValueError("Semantic instance must be provided")

        states = dict(initial_states)
        apply_narrowing = self.apply_narrowing

        # Turn off omega on all state templates
        for nid in states:
            try:
                setattr(states[nid], "apply_omega", False)
            except Exception:
                pass

        # Set refinement counts on semantic using the values provided to the interpreter
        # Disable semantic refinements
        semantic.max_guard_box_refinement_count_per_iteration = (
            self.max_guard_box_refinement_count_per_iteration
        )
        semantic.max_assertion_refinement_count_per_iteration = (
            self.max_assertion_refinement_count_per_iteration
        )

        narrowing_iteration_limit = max(0, max_iteration_count)

        # Do not emit other timing logs; iterations will log pre/step/narrow/post

        iteration = 0
        while iteration < narrowing_iteration_limit:
            iteration += 1
            logging.debug(f"[{phase.upper()}] Starting iteration {iteration}")

            iter_start = time.time()
            # PRE: work up to fixedpoint_step
            pre_start = iter_start
            prev_states = dict(states)
            pre_end = time.time()
            pre_time = pre_end - pre_start
            logging.debug(f"[{phase.upper()}][Iter {iteration}] pre={pre_time:.6f}s")

            # STEP: fixedpoint step
            step_start = time.time()
            candidate_states, node_transfers, changed_nodes = self.fixedpoint_step(
                self.nodes_by_id,
                self.out_edges_by_id,
                self.all_node_ids,
                semantic,
                prev_states,
                join_with_previous_state=False,
                skip_loop_else_branches=skip_loop_else_branches,
            )
            step_end = time.time()
            step_time = step_end - step_start
            logging.debug(
                f"[{phase.upper()}][Iter {iteration}] step={step_time:.6f}s, changed={len(changed_nodes)}"
            )

            # NARROW: apply narrowing (if applicable)
            narrow_start = time.time()
            for nid in self.all_node_ids:
                cand = candidate_states[nid]
                prev = prev_states[nid]
                narrowed_state = cand

                should_try_narrow = (
                    nid in changed_nodes
                    and apply_narrowing
                    and isinstance(prev, PowerSetDomain)
                    and isinstance(cand, PowerSetDomain)
                    and prev is not None
                    and cand is not None
                    and not prev.is_bottom()
                    and not cand.is_bottom()
                )

                if should_try_narrow:
                    try:
                        narrowed_candidate = prev.narrow(
                            cand, max_workers=self.max_workers
                        )
                    except Exception as e:
                        logging.exception(e)

                    if narrowed_candidate is not None:
                        narrowed_state = narrowed_candidate

                # Apply canonicalization after narrowing
                if self.canonicalization is not None:
                    try:
                        resolved = self.canonicalization.resolve_powerset(
                            narrowed_state, max_workers=self.max_workers
                        )
                        narrowed_state = resolved
                    except Exception as e:
                        logging.exception(e)

                states[nid] = narrowed_state

            narrow_end = time.time()
            narrow_time = narrow_end - narrow_start
            logging.debug(
                f"[{phase.upper()}][Iter {iteration}] narrow={narrow_time:.6f}s"
            )

            # POST: stats and termination checks
            post_start = time.time()
            (
                inside_cnt,
                outside_cnt,
                unknown_cnt,
                max_unknown_diam,
                max_outside_diam,
                total_volume,
                safe_volume,
                assertion_details,
            ) = self._assertion_box_stats(states)

            logging.debug(
                f"[{phase.upper()}][Iter {iteration}] Assertion stats: inside={inside_cnt}, outside={outside_cnt}, unknown={unknown_cnt}"
            )

            if self._should_terminate_phase(
                iteration,
                narrowing_iteration_limit,
                inside_cnt,
                outside_cnt,
                unknown_cnt,
                max_unknown_diam,
                max_outside_diam,
            ):
                post_end = time.time()
                post_time = post_end - post_start
                logging.debug(
                    f"[{phase.upper()}][Iter {iteration}] post={post_time:.6f}s"
                )
                total_time = pre_time + step_time + narrow_time + post_time
                counts = [
                    self._count_boxes_in_state(states[nid]) for nid in self.all_node_ids
                ]
                min_boxes = min(counts) if counts else 0
                max_boxes = max(counts) if counts else 0
                avg_boxes = sum(counts) / len(counts) if counts else 0.0
                self.timing_data[phase].append(
                    {
                        "iteration": iteration,
                        "pre": pre_time,
                        "step": step_time,
                        "narrow_or_widen": narrow_time,
                        "post": post_time,
                        "total": total_time,
                        "min_boxes": min_boxes,
                        "max_boxes": max_boxes,
                        "avg_boxes": avg_boxes,
                    }
                )
                break

            if all(
                self._states_equal(states[nid], prev_states[nid])
                for nid in self.all_node_ids
            ):
                logging.info(
                    f"[{phase.upper()}] {phase} fixed point reached after {iteration} iterations."
                )
                post_end = time.time()
                post_time = post_end - post_start
                logging.debug(
                    f"[{phase.upper()}][Iter {iteration}] post={post_time:.6f}s"
                )
                total_time = pre_time + step_time + narrow_time + post_time
                counts = [
                    self._count_boxes_in_state(states[nid]) for nid in self.all_node_ids
                ]
                min_boxes = min(counts) if counts else 0
                max_boxes = max(counts) if counts else 0
                avg_boxes = sum(counts) / len(counts) if counts else 0.0
                self.timing_data[phase].append(
                    {
                        "iteration": iteration,
                        "pre": pre_time,
                        "step": step_time,
                        "narrow_or_widen": narrow_time,
                        "post": post_time,
                        "total": total_time,
                        "min_boxes": min_boxes,
                        "max_boxes": max_boxes,
                        "avg_boxes": avg_boxes,
                    }
                )
                break

            post_end = time.time()
            post_time = post_end - post_start
            logging.debug(f"[{phase.upper()}][Iter {iteration}] post={post_time:.6f}s")
            total_time = pre_time + step_time + narrow_time + post_time
            counts = [
                self._count_boxes_in_state(states[nid]) for nid in self.all_node_ids
            ]
            min_boxes = min(counts) if counts else 0
            max_boxes = max(counts) if counts else 0
            avg_boxes = sum(counts) / len(counts) if counts else 0.0
            self.timing_data[phase].append(
                {
                    "iteration": iteration,
                    "pre": pre_time,
                    "step": step_time,
                    "narrow_or_widen": narrow_time,
                    "post": post_time,
                    "total": total_time,
                    "min_boxes": min_boxes,
                    "max_boxes": max_boxes,
                    "avg_boxes": avg_boxes,
                }
            )

        if skip_loop_else_branches:
            self.phase2_states = states
        else:
            self.post_phase_states = states
        return states

    def _should_terminate_phase(
        self,
        iteration,
        narrowing_iteration_limit,
        inside_cnt,
        outside_cnt,
        unknown_cnt,
        max_unknown_diam,
        max_outside_diam,
    ):
        """
        Check termination conditions for a phase.
        Returns True if should terminate.
        """
        # 1) All boxes are classified (safe or suspect)
        if unknown_cnt == 0 and outside_cnt == 0:
            logging.info(
                f"\n[TERMINATION] All boxes are inside. "
                f"safe(inside)={inside_cnt}, suspect(outside+unknown)={outside_cnt+unknown_cnt}."
            )
            return True

        # 2) Prescribed granularity ε is reached
        if (
            self.epsilon > 0.0
            and max_unknown_diam <= self.epsilon
            and max_outside_diam <= self.epsilon
        ):
            logging.info(
                f"\n[TERMINATION] Prescribed granularity reached: "
                f"max_unknown_diameter={max_unknown_diam:.6g}, max_outside_diameter={max_outside_diam:.6g} <= ε={self.epsilon:.6g}."
            )
            return True

        # 3) Maximum number of narrowing iterations N_max is reached
        if iteration >= narrowing_iteration_limit:
            logging.info(
                f"\n[TERMINATION] Reached maximum narrowing iterations N_max={narrowing_iteration_limit}."
            )
            return True

        return False
