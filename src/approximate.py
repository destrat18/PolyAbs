#!/usr/bin/env python3
"""
Assertion Approximation Module.

This module iterates over all assertions in an NRA program. For each assertion:
1. It starts with the global bounding box.
2. Uses BoxChecker to classify boxes as INSIDE, OUTSIDE, or UNKNOWN.
3. Splits UNKNOWN boxes recursively until a refinement limit is reached.
4. Saves the resulting set of boxes to a CSV file.
"""
from __future__ import annotations

import csv
import logging
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

from src import cfg
from src.domains.bounded_box_domain import BoundedBoxDomain
from src.nra.BoxChecker import BoxChecker
from src.parser import BoundsStmt, VarsDeclStmt


def _get_program_info(ast) -> Tuple[List[str], Dict[str, Tuple[float, float]]]:
    """Extracts variable names and global bounds from the AST."""
    vars_decl = next((s for s in ast if isinstance(s, VarsDeclStmt)), None)
    bounds_stmt = next((s for s in ast if isinstance(s, BoundsStmt)), None)

    if not vars_decl or not bounds_stmt:
        raise ValueError("Program missing 'vars' or 'bounds' declaration.")

    varlist = list(vars_decl.variables)
    intervals = bounds_stmt.box.intervals

    if len(intervals) != len(varlist):
        raise ValueError("Variables and bounds count mismatch.")

    globals_by_var = {
        var: (float(iv.lower.value), float(iv.upper.value))
        for var, iv in zip(varlist, intervals)
    }
    return varlist, globals_by_var


def _find_assertions(program_cfg: dict) -> List[Tuple[int, object]]:
    """Returns a list of (node_id, condition) for all assertions in the CFG."""
    assertions = []
    for node in program_cfg.get("nodes", []):
        if node.get("type") == "assert" or "assert" in node:
            # The CFG builder stores the condition in the 'assert' key
            assertions.append((int(node["id"]), node["assert"]))
    return assertions


def _save_csv(
    path: str, varnames: Sequence[str], results: Dict[str, List[BoundedBoxDomain]]
):
    """Writes classified boxes to a CSV file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = ["status"]
    for v in varnames:
        header.extend([f"{v}_lower", f"{v}_upper"])

    rows = []
    for status, boxes in results.items():
        for box in boxes:
            row = [status]
            for iv in box.intervals:
                row.extend([float(iv.lower), float(iv.upper)])
            rows.append(row)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    logging.info(f"Saved {len(rows)} boxes to {os.path.basename(path)}")


def _refine_boxes(
    initial_box: BoundedBoxDomain,
    condition: object,
    checker: BoxChecker,
    degree: int,
    limit: int,
) -> Tuple[List[BoundedBoxDomain], List[BoundedBoxDomain], List[BoundedBoxDomain], int]:
    """
    Iteratively splits unknown boxes to approximate the assertion region.
    Returns: (inside, outside, unknown, total_refinements)
    """
    inside, outside, unknown = [], [], []
    work_queue = [initial_box]
    refinements = 0
    outside_found = False

    logging.info(f"    Refining... (Limit: {limit})")

    while work_queue:
        # Batch check current queue
        results = checker.check_boxes(work_queue, condition, handelman_degree=degree)

        next_queue = []
        for box, (status, _) in zip(work_queue, results):
            if status == "inside":
                inside.append(box)
            elif status == "outside":
                outside.append(box)
                if limit == -1:
                    outside_found = True
            else:
                # UNKNOWN
                if not outside_found and (limit == -1 or refinements < limit):
                    # Split box
                    b1, b2 = box.split()
                    if b1 is box:
                        # Cannot split further (e.g. point or degenerate)
                        unknown.append(box)
                    else:
                        next_queue.extend([b1, b2])
                        refinements += 1
                else:
                    # Limit reached or outside found
                    unknown.append(box)

        work_queue = next_queue

    return inside, outside, unknown, refinements


def _can_merge(box1: BoundedBoxDomain, box2: BoundedBoxDomain) -> bool:
    """Check if two boxes can be merged: differ in exactly one dimension and are adjacent in that dimension."""
    diff_dims = 0
    adjacent_dim = -1
    for i, (iv1, iv2) in enumerate(zip(box1.intervals, box2.intervals)):
        if iv1 != iv2:
            diff_dims += 1
            adjacent_dim = i
            # Check if adjacent in this dimension
            if not (iv1.upper == iv2.lower or iv1.lower == iv2.upper):
                return False
    return diff_dims == 1


def _merge_boxes(boxes: List[BoundedBoxDomain]) -> List[BoundedBoxDomain]:
    """Merge boxes that can be merged until no more merges are possible."""
    merged = boxes[:]
    merged.sort(key=lambda b: tuple((iv.lower, iv.upper) for iv in b.intervals))
    while True:
        merged_this_round = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            merged_flag = False
            for j in range(i + 1, len(merged)):
                if not used[j] and _can_merge(merged[i], merged[j]):
                    new_box = merged[i].join(merged[j])
                    merged_this_round.append(new_box)
                    used[i] = True
                    used[j] = True
                    merged_flag = True
                    break
            if not merged_flag:
                merged_this_round.append(merged[i])
        if len(merged_this_round) == len(merged):
            # No merges happened
            break
        merged = merged_this_round
    return merged


def approximate_all_assertions(
    *,
    input_path: str,
    refine_limit: int,
    handelman_degree: int,
    solver,
    max_workers: Optional[int],
    cache_dir: Optional[str],
    output_dir: str,
):
    """
    Main driver: Parses program, finds all assertions, and approximates them one by one.
    """
    logging.info("=" * 60)
    logging.info("ASSERTION APPROXIMATION")
    logging.info(f"Input: {input_path}")
    logging.info(f"Output: {output_dir}")
    logging.info(f"Limit: {refine_limit} splits per assertion")
    logging.info("=" * 60)

    # 1. Parse
    parser = cfg.NRAParser("grammar.lark")
    ast = parser.parse_file(input_path)
    program_cfg = parser.build_cfg(ast)
    varlist, globals_by_var = _get_program_info(ast)

    # 2. Identify Assertions
    assertions = _find_assertions(program_cfg)
    if not assertions:
        logging.warning("No assertions found in the program.")
        return

    logging.info(f"Found {len(assertions)} assertions to approximate.")
    logging.info(f"Variables: {', '.join(varlist)}")

    # 3. Setup Checker
    checker = BoxChecker(max_workers=max_workers, solver=solver, cache_dir=cache_dir)

    try:
        # 4. Process Loop
        top_box = BoundedBoxDomain.top(var_names=varlist, globals_by_var=globals_by_var)

        for i, (node_id, condition) in enumerate(assertions, 1):
            logging.info(
                f"[{i}/{len(assertions)}] Approximating Assertion @ Node {node_id}"
            )
            logging.debug(f"Condition: {condition}")

            start_time = time.time()
            inside, outside, unknown, splits = _refine_boxes(
                top_box, condition, checker, handelman_degree, refine_limit
            )
            duration = time.time() - start_time

            # Stats
            logging.info(f"    Done in {duration:.2f}s | {splits} splits")
            logging.info(
                f"    Inside: {len(inside)} | Outside: {len(outside)} | Unknown: {len(unknown)}"
            )

            # Throw out outside boxes, merge inside with unknown
            merged_inside_unknown = _merge_boxes(inside + unknown)
            logging.info(
                f"    After merging: Inside+Unknown: {len(merged_inside_unknown)} | Outside: 0 (discarded)"
            )

            # Save original
            csv_path = os.path.join(output_dir, f"approx_assertion_{node_id}.csv")
            _save_csv(
                csv_path,
                varlist,
                {"inside": inside, "outside": outside, "unknown": unknown},
            )

            # Save merged
            csv_path_merged = os.path.join(
                output_dir, f"approx_assertion_{node_id}_merged.csv"
            )
            _save_csv(
                csv_path_merged,
                varlist,
                {
                    "inside_unknown": merged_inside_unknown,
                    "outside": [],
                },
            )

    finally:
        checker.shutdown()
        logging.info("=" * 60)
        logging.info("Approximation finished.")
