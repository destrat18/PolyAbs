#!/usr/bin/env python3
"""
Strategy Framework

This module provides a complete framework for implementing and loading
refinement and assertion strategies in abstract interpretation.

It includes:
- Base classes for refinement and assertion strategies
- Processors for managing multiple strategies
- Dynamic strategy loader for loading strategies from directories
- Exception classes for assertion validation
"""

import importlib
import inspect
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from .domains import AbstractDomain

# =============================================================================
# Assertion Strategy Framework
# =============================================================================


class AssertionValidationError(Exception):
    """Exception raised when an assertion validation fails."""

    def __init__(self, message: str, assertion_condition: Any = None, node: Any = None):
        """
        Initialize assertion validation error.

        Args:
            message: Error message describing the assertion failure
            assertion_condition: The assertion condition that failed
            node: CFG node where the assertion failed
        """
        super().__init__(message)
        self.assertion_condition = assertion_condition
        self.node = node


class AssertionStrategy(ABC):
    """Base class for assertion checking strategies."""

    @abstractmethod
    def applies_to(self, assertion_condition: Any, node: Any) -> bool:
        """
        Check if this strategy applies to the given assertion condition and node.

        Args:
            assertion_condition: The assertion condition to check
            node: CFG node containing the assertion

        Returns:
            True if this strategy should handle this assertion
        """
        pass

    @abstractmethod
    def validate_assertion(
        self,
        assertion_condition: Any,
        current_state: AbstractDomain,
        cfg: dict,
        node: Any,
    ) -> None:
        """
        Validate the assertion condition against the current state.

        Args:
            assertion_condition: The assertion condition to validate
            current_state: Current abstract domain state
            cfg: Control Flow Graph of the program
            node: CFG node containing the assertion

        Raises:
            AssertionValidationError: If the assertion validation fails
        """
        pass


class AssertionProcessor:
    """Processes assertion validation using multiple strategies."""

    def __init__(self, strategies: List[AssertionStrategy]):
        """
        Initialize the assertion processor.

        Args:
            strategies: List of assertion strategies to use
        """
        self.strategies = strategies

    def check_assertion(
        self,
        assertion_condition: Any,
        current_state: AbstractDomain,
        cfg: dict,
        node: Any,
    ) -> None:
        """
        Check assertion using all applicable strategies.

        Args:
            assertion_condition: The assertion condition to validate
            current_state: Current abstract domain state
            cfg: Control Flow Graph of the program
            node: CFG node containing the assertion

        Raises:
            AssertionValidationError: If any strategy validation fails
        """
        for strategy in self.strategies:
            if strategy.applies_to(assertion_condition, node):
                strategy.validate_assertion(
                    assertion_condition, current_state, cfg, node
                )


# =============================================================================
# Refinement Strategy Framework
# =============================================================================


class RefinementStrategy(ABC):
    """Base class for refinement strategies."""

    @abstractmethod
    def applies_to(self, node: Any) -> bool:
        """
        Check if this strategy applies to the given node.

        Args:
            node: CFG node to check

        Returns:
            True if this strategy should be applied to the node
        """
        pass

    @abstractmethod
    def refine(self, domain: AbstractDomain, cfg: dict, node: Any) -> AbstractDomain:
        """
        Apply refinement to the domain.

        Args:
            domain: Current abstract domain
            cfg: Control Flow Graph of the program
            node: Current CFG node being analyzed

        Returns:
            Refined abstract domain
        """
        pass


class RefinementProcessor:
    """Processes a list of refinement strategies."""

    def __init__(self, strategies: List[RefinementStrategy]):
        """
        Initialize the refinement processor.

        Args:
            strategies: List of refinement strategies to apply
        """
        self.strategies = strategies

    def apply_refinements(
        self, domain: AbstractDomain, cfg: dict, node: Any
    ) -> AbstractDomain:
        """
        Apply all applicable refinement strategies.

        Args:
            domain: Current abstract domain
            cfg: Control Flow Graph of the program
            node: Current CFG node being analyzed

        Returns:
            Domain after applying all applicable refinements
        """
        current_domain = domain

        for strategy in self.strategies:
            if strategy.applies_to(node):
                current_domain = strategy.refine(current_domain, cfg, node)

        return current_domain


# =============================================================================
# Dynamic Strategy Loader
# =============================================================================


class StrategyLoader:
    """Dynamic strategy loader for refinement and assertion strategies."""

    def __init__(self):
        """Initialize the strategy loader."""
        self._refinement_strategies: Dict[str, Type[RefinementStrategy]] = {}
        self._assertion_strategies: Dict[str, Type[AssertionStrategy]] = {}
        self._loaded = False

    def load_strategies(self) -> None:
        """Load all available strategies from their directories."""
        if self._loaded:
            return

        self._load_refinement_strategies()
        self._load_assertion_strategies()
        self._loaded = True

    def _load_refinement_strategies(self) -> None:
        """Load refinement strategies from src/refinement_strategy/"""
        strategies_dir = Path(__file__).parent / "refinement_strategy"
        self._refinement_strategies = self._load_strategies_from_dir(
            strategies_dir, RefinementStrategy, "refinement_strategy"
        )

    def _load_assertion_strategies(self) -> None:
        """Load assertion strategies from src/assertion_strategy/"""
        strategies_dir = Path(__file__).parent / "assertion_strategy"
        self._assertion_strategies = self._load_strategies_from_dir(
            strategies_dir, AssertionStrategy, "assertion_strategy"
        )

    def _load_strategies_from_dir(
        self, directory: Path, base_class: Type, package_name: str
    ) -> Dict[str, Type]:
        """
        Load strategies from a specific directory.

        Args:
            directory: Directory to scan for strategy files
            base_class: Base class that strategies should inherit from
            package_name: Package name for imports

        Returns:
            Dictionary mapping strategy class names to strategy classes
        """
        strategies = {}

        if not directory.exists():
            return strategies

        # Scan all Python files in the directory
        for file_path in directory.glob("*.py"):
            if file_path.name.startswith("__"):
                continue  # Skip __init__.py and similar files

            module_name = file_path.stem
            try:
                # Import the module
                full_module_name = f"src.{package_name}.{module_name}"
                module = importlib.import_module(full_module_name)

                # Find all classes that inherit from the base class
                for name, obj in inspect.getmembers(module, inspect.isclass):
                    if (
                        obj != base_class
                        and issubclass(obj, base_class)
                        and obj.__module__ == full_module_name
                    ):
                        strategies[name] = obj

            except Exception as e:
                logging.info(f"Warning: Failed to load strategy from {file_path}: {e}")

        return strategies

    def get_refinement_strategy(self, name: str) -> Type[RefinementStrategy]:
        """
        Get a refinement strategy class by name.

        Args:
            name: Name of the strategy class

        Returns:
            Strategy class

        Raises:
            ValueError: If strategy not found
        """
        self.load_strategies()

        if name not in self._refinement_strategies:
            available = list(self._refinement_strategies.keys())
            raise ValueError(
                f"Refinement strategy '{name}' not found. Available: {available}"
            )

        return self._refinement_strategies[name]

    def get_assertion_strategy(self, name: str) -> Type[AssertionStrategy]:
        """
        Get an assertion strategy class by name.

        Args:
            name: Name of the strategy class

        Returns:
            Strategy class

        Raises:
            ValueError: If strategy not found
        """
        self.load_strategies()

        if name not in self._assertion_strategies:
            available = list(self._assertion_strategies.keys())
            raise ValueError(
                f"Assertion strategy '{name}' not found. Available: {available}"
            )

        return self._assertion_strategies[name]

    def list_refinement_strategies(self) -> List[str]:
        """
        Get list of available refinement strategy names.

        Returns:
            List of strategy class names
        """
        self.load_strategies()
        return list(self._refinement_strategies.keys())

    def list_assertion_strategies(self) -> List[str]:
        """
        Get list of available assertion strategy names.

        Returns:
            List of strategy class names
        """
        self.load_strategies()
        return list(self._assertion_strategies.keys())

    def create_refinement_strategy(self, name: str) -> RefinementStrategy:
        """
        Create an instance of a refinement strategy.

        Args:
            name: Name of the strategy class

        Returns:
            Strategy instance
        """
        strategy_class = self.get_refinement_strategy(name)
        return strategy_class()

    def create_assertion_strategy(self, name: str) -> AssertionStrategy:
        """
        Create an instance of an assertion strategy.

        Args:
            name: Name of the strategy class

        Returns:
            Strategy instance
        """
        strategy_class = self.get_assertion_strategy(name)
        return strategy_class()


# Global strategy loader instance
strategy_loader = StrategyLoader()
