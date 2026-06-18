#!/usr/bin/env python3

"""

NRA Parser Module

This module provides parsing functionality for NRA (Nonlinear Real Arithmetic)

programs using the Lark parser generator. It transforms the parse tree into

an Abstract Syntax Tree (AST) representation.

"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union

import sympy as sym
from lark import Lark, Transformer

# AST Node Definitions


class ASTNode(ABC):
    """Base class for AST nodes"""

    @abstractmethod
    def to_sympy(self):
        """Convert this AST node to a SymPy expression"""

        pass

    @abstractmethod
    def to_str(self) -> str:
        """Convert this AST node to a string representation"""

        pass

    def __str__(self) -> str:
        """Use to_str() for string representation"""

        return self.to_str()


class AssignStmt(ASTNode):
    """Assignment statement: variable = expression"""

    def __init__(self, variable: str, expr: "ExprNode"):

        self.variable = variable

        self.expr = expr

    def to_sympy(self):
        """Return a tuple (variable_symbol, expression) for assignment"""

        return (sym.Symbol(self.variable), self.expr.to_sympy())

    def to_str(self) -> str:

        return f"{self.variable} = {self.expr.to_str()}"


class VarDeclStmt(ASTNode):
    """Variable declaration with bounds: var x in [lower, upper]"""

    def __init__(self, variable: str, lower: float, upper: float):

        self.variable = variable

        self.lower = lower

        self.upper = upper

    def to_sympy(self):
        """Return a tuple (variable_symbol, lower_bound, upper_bound)"""

        return (
            sym.Symbol(self.variable),
            sym.sympify(self.lower),
            sym.sympify(self.upper),
        )

    def to_str(self) -> str:

        return f"var {self.variable} in [{self.lower}, {self.upper}]"


class VarsDeclStmt(ASTNode):
    """Variables list declaration: vars x, y, z;"""

    def __init__(self, variables: List[str]):

        self.variables = variables

    def to_sympy(self):
        """Return a list of SymPy symbols for the variables"""

        return [sym.Symbol(v) for v in self.variables]

    def to_str(self) -> str:

        return "vars " + ", ".join(self.variables)


class BoundsStmt(ASTNode):
    """Global bounds statement: bounds [[l1,u1], [l2,u2], ...] aligned to var order"""

    def __init__(self, box: "BoxNode"):

        self.box = box

    def to_sympy(self):
        """Return the box as a list of (lower, upper) tuples"""

        return self.box.to_sympy()

    def to_str(self) -> str:

        return f"bounds {self.box.to_str()}"


class InitStmt(ASTNode):
    """Initial-state statement: init { [x:[..],...], [...] }"""

    def __init__(self, value: "PowersetNode"):

        self.value = value

    def to_sympy(self):
        """Return the powerset as a list of boxes"""

        return self.value.to_sympy()

    def to_str(self) -> str:

        return f"init {self.value.to_str()}"


class WhileStmt(ASTNode):
    """While loop statement: while (condition) { body }"""

    def __init__(self, condition: "ConditionNode", body: List[ASTNode]):

        self.condition = condition

        self.body = body

    def to_sympy(self):
        """Return a tuple (condition_expr, body_stmts)"""

        return (self.condition.to_sympy(), [stmt.to_sympy() for stmt in self.body])

    def to_str(self) -> str:

        body_str = "; ".join(stmt.to_str() for stmt in self.body)

        return f"while ({self.condition.to_str()}) {{ {body_str} }}"


class IfStmt(ASTNode):
    """If statement: if (condition) { then_body } [else { else_body }]"""

    def __init__(
        self,
        condition: "ConditionNode",
        then_body: List[ASTNode],
        else_body: Optional[List[ASTNode]] = None,
    ):

        self.condition = condition

        self.then_body = then_body

        self.else_body = else_body or []

    def to_sympy(self):
        """Return a tuple (condition_expr, then_stmts, else_stmts)"""

        return (
            self.condition.to_sympy(),
            [stmt.to_sympy() for stmt in self.then_body],
            [stmt.to_sympy() for stmt in self.else_body],
        )

    def to_str(self) -> str:

        then_str = "; ".join(stmt.to_str() for stmt in self.then_body)

        if self.else_body:

            else_str = "; ".join(stmt.to_str() for stmt in self.else_body)

            return (
                f"if ({self.condition.to_str()}) {{ {then_str} }} else {{ {else_str} }}"
            )

        else:

            return f"if ({self.condition.to_str()}) {{ {then_str} }}"


class AssertStmt(ASTNode):
    """Assert statement: assert(condition)

    This is treated like a guard at a program point. Semantics will refine

    the current abstract state by intersecting with the condition. If the

    condition cannot be satisfied for some disjunct, that disjunct is dropped.

    """

    def __init__(self, condition: Union["ConditionNode", "PowersetNode"]):

        self.condition = condition

    def to_sympy(self):
        """Return the condition as a SymPy expression"""

        return self.condition.to_sympy()

    def to_str(self) -> str:

        return f"assert({self.condition.to_str()})"

    def to_hash(self, var_names=None):
        """

        Generate a unique hash for this assertion.

        The hash is based on:

        1. The normalized string representation of the condition

        2. The variable names (if provided) to avoid collisions between

           structurally similar assertions on different variable sets

        Args:

            var_names: Optional list of variable names in order

        Returns:

            str: A hex string hash that uniquely identifies this assertion

        """

        import hashlib

        # Get normalized string representation of the condition

        condition_str = self.condition.to_str()

        # Include variable names if provided to avoid collisions

        if var_names:

            hash_input = f"{condition_str}|vars:{','.join(sorted(var_names))}"

        else:

            hash_input = condition_str

        # Generate SHA256 hash and return hex digest

        return hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:16]


class ExprNode(ASTNode):
    """Base class for expression nodes"""

    pass


class VarNode(ExprNode):
    """Variable reference"""

    def __init__(self, name: str):

        self.name = name

    def to_sympy(self):
        """Convert variable to SymPy symbol"""

        return sym.Symbol(self.name)

    def to_str(self) -> str:

        return self.name


class NumNode(ExprNode):
    """Numeric literal (integer or float) or wrapped AST literal (Interval/Set)"""

    def __init__(self, value: Union[int, float, object]):

        self.value = value

    def to_sympy(self):
        """Convert numeric value to SymPy expression"""

        # Handle wrapped AST nodes (IntervalNode, SetNode)

        if isinstance(self.value, (IntervalNode, SetNode, BoxNode, PowersetNode)):

            return self.value.to_sympy()

        # Handle regular numeric values

        return sym.sympify(self.value)

    def to_str(self) -> str:

        if isinstance(self.value, (IntervalNode, SetNode, BoxNode, PowersetNode)):

            return self.value.to_str()

        return str(self.value)


class IntervalNode(ExprNode):
    """Interval literal: [lower, upper] with NumNode bounds"""

    def __init__(self, lower: NumNode, upper: NumNode):

        self.lower = lower

        self.upper = upper

    def to_sympy(self):
        """Convert interval to tuple of (lower, upper) SymPy expressions"""

        return (self.lower.to_sympy(), self.upper.to_sympy())

    def to_str(self) -> str:

        return f"[{self.lower.to_str()}, {self.upper.to_str()}]"


class BoxNode(ExprNode):
    """Box literal: [[a,b], [c,d], ...] as an ordered list of IntervalNode"""

    def __init__(self, intervals: List[IntervalNode]):

        self.intervals: List[IntervalNode] = intervals

    def to_sympy(self):
        """Convert box to list of (lower, upper) tuples"""

        return [interval.to_sympy() for interval in self.intervals]

    def to_str(self) -> str:

        inner = ", ".join(interval.to_str() for interval in self.intervals)

        return f"[{inner}]"


class PowersetNode(ExprNode):
    """Powerset of boxes: { [..], [..], ... } as a list of BoxNode"""

    def __init__(self, boxes: List[BoxNode]):

        self.boxes: List[BoxNode] = boxes

    def to_sympy(self):
        """Convert powerset to list of boxes (each box is a list of (lower, upper) tuples)"""

        return [box.to_sympy() for box in self.boxes]

    def to_str(self) -> str:

        return "{" + ", ".join(box.to_str() for box in self.boxes) + "}"


class SetNode(ExprNode):
    """Set literal: {elements}, where elements are NumNode or IntervalNode"""

    def __init__(self, elements: List[Union[NumNode, IntervalNode]]):

        self.elements = elements

    def to_sympy(self):
        """Convert set to SymPy FiniteSet"""

        sympy_elements = []

        for elem in self.elements:

            if isinstance(elem, IntervalNode):

                # Convert interval to SymPy Interval

                lower, upper = elem.to_sympy()

                sympy_elements.append(sym.Interval(lower, upper))

            else:

                sympy_elements.append(elem.to_sympy())

        return sym.FiniteSet(*sympy_elements) if sympy_elements else sym.EmptySet

    def to_str(self) -> str:

        return "{" + ", ".join(elem.to_str() for elem in self.elements) + "}"


class BinOpNode(ExprNode):
    """Binary operation (e.g., +, -, *, /)"""

    def __init__(self, left: "ExprNode", op: str, right: "ExprNode"):

        self.left = left

        self.op = op

        self.right = right

    def to_sympy(self):
        """Convert binary operation to SymPy expression"""

        left_expr = self.left.to_sympy()

        right_expr = self.right.to_sympy()

        if self.op == "+":

            return left_expr + right_expr

        elif self.op == "-":

            return left_expr - right_expr

        elif self.op == "*":

            return left_expr * right_expr

        elif self.op == "/":

            return left_expr / right_expr

        elif self.op == "**":

            return left_expr**right_expr

        else:

            raise ValueError(f"Unsupported binary operator: {self.op}")

    def to_str(self) -> str:

        return f"({self.left.to_str()} {self.op} {self.right.to_str()})"


class ConditionNode(ASTNode):
    """Base class for condition/boolean expression nodes"""

    pass


class ComparisonNode(ConditionNode):
    """Comparison operation (e.g., <, <=, ==, !=, >=, >)"""

    def __init__(self, left: "ExprNode", op: str, right: "ExprNode"):

        self.left = left

        self.op = op

        self.right = right

    def to_sympy(self):
        """Convert comparison to SymPy relational expression"""

        left_expr = self.left.to_sympy()

        right_expr = self.right.to_sympy()

        if self.op == "<":

            return sym.Lt(left_expr, right_expr)

        elif self.op == "<=":

            return sym.Le(left_expr, right_expr)

        elif self.op == "==":

            return sym.Eq(left_expr, right_expr)

        elif self.op == "!=":

            return sym.Ne(left_expr, right_expr)

        elif self.op == ">=":

            return sym.Ge(left_expr, right_expr)

        elif self.op == ">":

            return sym.Gt(left_expr, right_expr)

        else:

            raise ValueError(f"Unsupported comparison operator: {self.op}")

    def to_str(self) -> str:

        return f"{self.left.to_str()} {self.op} {self.right.to_str()}"

    def is_complex_comparison(self) -> bool:
        """

        Check if this comparison is complex (not a simple variable op constant form).

        Simple forms are:

        - variable op constant (e.g., x < 5)

        - constant op variable (e.g., 5 > x)

        Complex forms include:

        - expression op constant (e.g., x*x < 16)

        - variable op expression (e.g., x < y + 1)

        - expression op expression (e.g., x*y < x + y)

        Returns:

            True if the comparison is complex, False if simple

        """

        # Treat intervals and sets as constants for simplicity here

        simple_constant_types = (NumNode, IntervalNode, SetNode)

        # Check if left is a simple variable and right is a constant

        if isinstance(self.left, VarNode) and isinstance(
            self.right, simple_constant_types
        ):

            return False

        # Check if left is a constant and right is a simple variable

        if isinstance(self.left, simple_constant_types) and isinstance(
            self.right, VarNode
        ):

            return False

        # All other cases are complex

        return True


class AndNode(ConditionNode):
    """Conjunction node representing AND operations"""

    def __init__(self, operands: List[ConditionNode]):

        self.operands = operands

    def to_sympy(self):
        """Convert AND operation to SymPy And expression"""

        return sym.And(*[op.to_sympy() for op in self.operands])

    def to_str(self) -> str:

        # Format with parentheses for each operand for clarity
        formatted_operands = []
        for op in self.operands:
            op_str = op.to_str()
            # Add parentheses if not already a comparison (for nested ANDs)
            if isinstance(op, AndNode):
                formatted_operands.append(f"({op_str})")
            else:
                formatted_operands.append(op_str)
        return " && ".join(formatted_operands)


class OrNode(ConditionNode):
    """Disjunction node representing OR operations"""

    def __init__(self, operands: List[ConditionNode]):

        self.operands = operands

    def to_sympy(self):
        """Convert OR operation to SymPy Or expression"""

        return sym.Or(*[op.to_sympy() for op in self.operands])

    def to_str(self) -> str:

        # Format with parentheses for each operand for clarity
        formatted_operands = []
        for op in self.operands:
            op_str = op.to_str()
            # Add parentheses if not already a disjunction (for nested ORs)
            if isinstance(op, OrNode):
                formatted_operands.append(f"({op_str})")
            else:
                formatted_operands.append(op_str)
        return " || ".join(formatted_operands)


# Lark Transformer


class NRATransformer(Transformer):
    """Transforms the parse tree into an AST"""

    def __init__(self):

        super().__init__()

        # Track current variable order for validating preconditions

        self._current_vars: List[str] = []

    def program(self, items):

        # Flatten and keep all top-level elements

        return [item for item in items if item is not None]

    # Header constructs

    def vars_decl(self, items):

        # items: [var_list]

        variables = items[0] if items else []

        self._current_vars = variables[:]  # keep for later validation

        return VarsDeclStmt(variables)

    def var_list(self, items):

        # Return list of variable names as strings

        return [str(v) for v in items]

    def bounds_stmt(self, items):

        # items: [box_literal]

        if not self._current_vars:

            raise ValueError(
                "'bounds' requires a preceding 'vars' declaration to determine variable order."
            )

        box: BoxNode = items[0]

        if len(box.intervals) != len(self._current_vars):

            raise ValueError(
                f"'bounds' box has {len(box.intervals)} intervals, but there are {len(self._current_vars)} variables"
            )

        return BoundsStmt(box)

    def init_stmt(self, items):

        # items: [powerset_literal]

        powerset: PowersetNode = items[0]

        # Validate box arity matches variable order length (if vars declared)

        if self._current_vars:

            var_count = len(self._current_vars)

            for idx, box in enumerate(powerset.boxes):

                if not isinstance(box, BoxNode):

                    continue

                if len(box.intervals) != var_count:

                    raise ValueError(
                        f"Init box {idx} has {len(box.intervals)} intervals, "
                        f"but there are {var_count} variables: {', '.join(self._current_vars)}"
                    )

        else:

            # If no vars declared, we can't validate alignment; require vars first

            raise ValueError(
                "'init' requires a preceding 'vars' declaration to determine variable order."
            )

        return InitStmt(powerset)

    # Powerset/Box literals

    def powerset_literal(self, items):

        # items: list of BoxNode

        boxes: List[BoxNode] = [it for it in items if isinstance(it, BoxNode)]

        return PowersetNode(boxes)

    def box_literal(self, items):

        # items: list of IntervalNode

        intervals: List[IntervalNode] = [
            it for it in items if isinstance(it, IntervalNode)
        ]

        return BoxNode(intervals)

    def assign_stmt(self, items):

        variable = str(items[0])

        expr = items[1]

        return AssignStmt(variable, expr)

    def var_decl_stmt(self, items):

        variable = str(items[0])

        lower_str = str(items[1])

        upper_str = str(items[2])

        # Handle infinity values

        if lower_str in ["+inf", "inf"]:

            lower = float("inf")

        elif lower_str == "-inf":

            lower = float("-inf")

        else:

            lower = float(lower_str)

        if upper_str in ["+inf", "inf"]:

            upper = float("inf")

        elif upper_str == "-inf":

            upper = float("-inf")

        else:

            upper = float(upper_str)

        return VarDeclStmt(variable, lower, upper)

    def while_stmt(self, items):

        condition = items[0]

        body = items[1] if isinstance(items[1], list) else [items[1]]

        return WhileStmt(condition, body)

    def if_stmt(self, items):

        condition = items[0]

        then_block = items[1] if isinstance(items[1], list) else [items[1]]

        if len(items) > 2 and items[2] is not None:

            else_block = items[2] if isinstance(items[2], list) else [items[2]]

        else:

            else_block = []

        return IfStmt(condition, then_block, else_block)

    def assert_stmt(self, items):

        condition = items[0]

        return AssertStmt(condition)

    def block(self, items):

        # Block now contains all statements within {}

        return items if items else []

    def condition(self, items):

        return items[0]

    def comparison(self, items):

        left, op, right = items

        op_str = str(op) if hasattr(op, "value") else str(op)

        return ComparisonNode(left, op_str, right)

    def paren_comparison(self, items):

        return items[0]

    def cond_atom(self, items):

        return items[0]

    def comp_op(self, items):

        return str(items[0])

    def and_op(self, items):

        # Filter out tokens, keep only condition nodes

        conditions = [item for item in items if not hasattr(item, "type")]

        return AndNode(conditions)

    def or_op(self, items):

        # Filter out tokens, keep only condition nodes

        conditions = [item for item in items if not hasattr(item, "type")]

        return OrNode(conditions)

    def add(self, items):

        return BinOpNode(items[0], "+", items[1])

    def sub(self, items):

        return BinOpNode(items[0], "-", items[1])

    def mul(self, items):

        return BinOpNode(items[0], "*", items[1])

    def var(self, items):

        return VarNode(str(items[0]))

    def num(self, items):

        value = str(items[0])

        if value in ["+inf", "inf"]:

            return NumNode(float("inf"))

        elif value == "-inf":

            return NumNode(float("-inf"))

        else:

            return NumNode(float(value) if "." in value else int(value))

    # Interval literal in guards (nra_expr) -> IntervalNode

    def interval(self, items):

        # items: [NUMBER, NUMBER]

        def to_num_node(tok) -> NumNode:

            s = str(tok)

            if s in ["+inf", "inf"]:

                return NumNode(float("inf"))

            if s == "-inf":

                return NumNode(float("-inf"))

            return NumNode(float(s) if "." in s else int(s))

        lower = to_num_node(items[0])

        upper = to_num_node(items[1])

        return IntervalNode(lower, upper)

    # Interval literal in expressions (assignments) -> NumNode wrapping IntervalNode

    def interval_const(self, items):

        # Reuse interval construction then wrap

        interval_node = self.interval(items)

        return NumNode(interval_node)

    # Set literal in guards -> SetNode

    def set_literal(self, items):

        # items are already transformed: NumNode or IntervalNode

        elements: List[Union[NumNode, IntervalNode]] = []

        for it in items:

            if isinstance(it, (NumNode, IntervalNode)):

                elements.append(it)

            else:

                # Fallback: raw token number

                s = str(it)

                if s in ["+inf", "inf"]:

                    elements.append(NumNode(float("inf")))

                elif s == "-inf":

                    elements.append(NumNode(float("-inf")))

                else:

                    elements.append(NumNode(float(s) if "." in s else int(s)))

        return SetNode(elements)

    # set_element wrapper from grammar: unwrap to the contained element

    def set_element(self, items):

        # items[0] is either a NumNode (via num) or IntervalNode (via interval)

        return items[0] if items else None

    # Set literal in expressions (assignments) -> NumNode wrapping SetNode

    def set_const(self, items):

        # When using aliasing (set_literal -> set_const), Lark will have already

        # transformed the inner set_literal first. So items[0] is typically a SetNode.

        if items and isinstance(items[0], SetNode):

            set_node = items[0]

        else:

            # Fallback: build from raw elements if not yet transformed

            set_node = self.set_literal(items)

        return NumNode(set_node)

    def LT(self, token):

        return "<"

    def LEQ(self, token):

        return "<="

    def EQ(self, token):

        return "=="

    def NEQ(self, token):

        return "!="

    def GEQ(self, token):

        return ">="

    def GT(self, token):

        return ">"


# Main Parser Class


class NRAParser:
    """Main NRA parser class"""

    def __init__(self, grammar_file: str = "grammar.lark"):

        # Load grammar

        with open(grammar_file, "r") as f:

            grammar = f.read()

        self.parser = Lark(grammar, parser="lalr")

        self.transformer = NRATransformer()

    def parse_file(self, filename: str) -> List[ASTNode]:
        """Parse an NRA program from a file"""

        with open(filename, "r") as f:

            program_text = f.read()

        return self.parse_text(program_text)

    def parse_text(self, text: str) -> List[ASTNode]:
        """Parse an NRA program from text"""

        tree = self.parser.parse(text)

        return self.transformer.transform(tree)
