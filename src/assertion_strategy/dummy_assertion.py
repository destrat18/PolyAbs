#!/usr/bin/env python3
"""
Dummy Assertion Strategy

This is a dummy assertion strategy that always returns true (passes all assertions).
Useful for testing and scenarios where you want to disable assertion checking.
"""

from typing import Any

from ..abstract_domain import AbstractDomain
from ..strategy import AssertionStrategy


class DummyAssertionStrategy(AssertionStrategy):
    """Dummy assertion strategy that always passes (returns true)."""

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
        Always pass the assertion validation.

        This dummy strategy never raises AssertionValidationError,
        effectively making all assertions pass.
        """
        # Always pass - do nothing
        pass
