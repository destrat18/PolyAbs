#!/usr/bin/env python3
"""
Gridding Assertion Strategy

This assertion strategy uses Handelman's Theorem to check whether boxes in a powerset
satisfy, violate, or are unknown with respect to an assertion condition. It checks each
box individually using the check_box_assertion function from the gridding module.

The strategy categorizes each box as:
- inside: The box satisfies the assertion everywhere
- outside: The box violates the assertion everywhere
- unknown: Cannot be proven either way

For now, the strategy always passes (returns True) and just prints the results.
In future iterations, boxes can be subdivided to reduce the unknown regions.
"""

import logging
from typing import Any

from ..abstract_domain import AbstractDomain
from ..powerset_domain import PowerSetBoundedBoxDomain
from ..strategy import AssertionStrategy


class GriddingAssertionStrategy(AssertionStrategy):
    """Gridding assertion strategy using Handelman's Theorem."""

    def __init__(self, handelman_degree: int = 2):
        """
        Initialize the gridding assertion strategy.

        Args:
            handelman_degree: Degree for Handelman equations (default: 2)
        """
        self.handelman_degree = handelman_degree

    def applies_to(self, assertion_condition: Any, node: Any) -> bool:
        """Apply to all assertions."""
        return True

    def validate_assertion(
        self,
        assertion_condition: Any,
        current_state: AbstractDomain,
        cfg: dict,
        node: Any,
    ) -> None:
        """
        Validate the assertion using gridding with Handelman's Theorem.

        This method checks each box in the powerset domain to determine if it's
        inside, outside, or unknown with respect to the assertion condition.

        Args:
            assertion_condition: The assertion condition to validate (ConditionNode from AST)
            current_state: Current abstract domain state (expected to be PowerSetBoundedBoxDomain)
            cfg: Control Flow Graph of the program
            node: CFG node containing the assertion (dict with id, type, label)

        Raises:
            AssertionValidationError: Currently never raised (always passes)
        """
        from ..nra.grid import check_box_assertion
        from ..parser import AssertStmt
        from ..powerset_domain import PowerSetDomain

        # Check if current_state is a PowerSetDomain (or PowerSetBoundedBoxDomain)
        if not isinstance(current_state, (PowerSetDomain, PowerSetBoundedBoxDomain)):
            logging.info(
                f"Warning: GriddingAssertionStrategy expected PowerSetDomain, got {type(current_state).__name__}"
            )
            return

        # If the state is bottom, nothing to check
        if current_state.is_bottom():
            logging.info("State is bottom, no boxes to check")
            return

        # Get all boxes from the powerset
        boxes = list(current_state.elements)

        logging.info(
            f"\n==== Gridding Assertion Check (Handelman degree={self.handelman_degree}) ===="
        )
        logging.info(f"Checking assertion: {assertion_condition.to_str()}")
        logging.info(f"Number of boxes to check: {len(boxes)}")

        # Create a temporary AssertStmt for check_box_assertion
        # The condition is already a ConditionNode from the AST
        temp_assert_stmt = AssertStmt(assertion_condition)

        # Track results
        inside_count = 0
        outside_count = 0
        unknown_count = 0

        # Check each box individually
        for idx, box in enumerate(boxes):
            try:
                # Use check_box_assertion from grid.py
                result = check_box_assertion(
                    box=box,
                    assert_stmt=temp_assert_stmt,
                    handelman_degree=self.handelman_degree,
                )

                # Track results
                if result == "inside":
                    inside_count += 1
                elif result == "outside":
                    outside_count += 1
                else:  # "unknown"
                    unknown_count += 1

                logging.debug(f"  Box {idx + 1}/{len(boxes)}: {result}")
                if hasattr(box, "to_string"):
                    logging.debug(f"    {box.to_string()}")

            except Exception as e:
                logging.debug(f"  Box {idx + 1}/{len(boxes)}: error - {e}")
                unknown_count += 1

        # Print summary
        logging.info(f"\n==== Summary ====")
        logging.info(f"Inside: {inside_count} boxes")
        logging.info(f"Outside: {outside_count} boxes")
        logging.info(f"Unknown: {unknown_count} boxes")
        logging.info(f"Total: {len(boxes)} boxes")
        logging.info("")

        # For now, always pass (return without raising exception)
        # In the future, we can decide to:
        # - Raise error if any box is outside
        # - Subdivide unknown boxes
        # - etc.
        pass
