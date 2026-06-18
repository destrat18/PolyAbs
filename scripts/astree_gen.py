#!/usr/bin/env python3
"""
NRA → Astrée C Generator

Converts *.txt benchmark files in the given directory to Astrée C format (*_astree.c).
Usage: python astree_gen.py -b <benchmark_directory> [-n <benchmark_name>] [-f]
"""
import argparse
import glob
import os
import sys
import traceback
from pathlib import Path

# Resolve project root relative to this script's location so the script works
# regardless of the current working directory.
_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT = _SCRIPT_DIR.parent  # scripts/ → project root
sys.path.insert(0, str(_ROOT / "src"))

from parser import (
    AndNode,
    AssertStmt,
    AssignStmt,
    ASTNode,
    BinOpNode,
    BoundsStmt,
    BoxNode,
    ComparisonNode,
    IfStmt,
    InitStmt,
    IntervalNode,
    NRAParser,
    NumNode,
    OrNode,
    PowersetNode,
    VarNode,
    VarsDeclStmt,
    WhileStmt,
)


class AstreeGenerator:
    """NRA AST → Astrée C"""

    def __init__(self, ast):
        self.ast = ast
        self.vars_decl = next((s for s in ast if isinstance(s, VarsDeclStmt)), None)
        self.bounds_stmt = next((s for s in ast if isinstance(s, BoundsStmt)), None)
        self.init_stmt = next((s for s in ast if isinstance(s, InitStmt)), None)
        self.varlist = self.vars_decl.variables if self.vars_decl else []

    def generate(self, output_path: Path, force: bool = False):
        """Write Astrée C file"""
        if output_path.exists() and not force:
            print(f"File exists, skipping: {output_path}")
            return
        code = self.header()
        code += self.main()
        with open(output_path, "w") as f:
            f.write(code)
        print(f"Generated: {output_path}")

    def header(self) -> str:
        """File header (no global asserts here)."""
        # Global asserts are emitted inside main() after variable declarations.
        return ""

    def global_asserts(self) -> str:
        """Emit global asserts after variable declarations inside main()."""
        if not self.bounds_stmt:
            return ""
        lines = ["    /* GLOBAL ASSERTS */"]
        for v, iv in zip(self.varlist, self.bounds_stmt.box.intervals):
            low = float(iv.lower.value)
            high = float(iv.upper.value)
            lines.append(f"    __ASTREE_global_assert(({v};[{low},{high}]));")
        return "\n".join(lines) + "\n"

    def main(self) -> str:
        """main() function"""
        lines = [
            "void main(void)",
            "{",
            self.decls(),
            self.global_asserts(),
            self.init(),
        ]
        for stmt in self.ast:
            if isinstance(stmt, (AssignStmt, WhileStmt, IfStmt)):
                lines.append(f"    {self.stmt(stmt)}")
        lines.append(f"    __ASTREE_log_vars(({', '.join(self.varlist)}));")
        # Last assert
        last_assert = next(
            (s for s in reversed(self.ast) if isinstance(s, AssertStmt)), None
        )
        if last_assert:
            lines.append(f"    {self.assert_stmt(last_assert)}")
        lines += ["}"]
        return "\n".join(lines) + "\n"

    def decls(self) -> str:
        """float var1, var2;"""
        return "\n".join(f"    float {v};" for v in self.varlist) + "\n"

    def init(self) -> str:
        """known_range from @init first box"""
        if not self.init_stmt or not self.init_stmt.value.boxes:
            return ""
        box = self.init_stmt.value.boxes[0]
        lines = []
        for v, iv in zip(self.varlist, box.intervals):
            low = float(iv.lower.value)
            high = float(iv.upper.value)
            lines.append(f"    __ASTREE_known_range(({v};[{low},{high}]));")
        return "\n".join(lines) + "\n"

    def stmt(self, stmt):
        """Single statement → C"""
        if isinstance(stmt, AssignStmt):
            return f"{stmt.variable} = {self.expr(stmt.expr)};"
        elif isinstance(stmt, WhileStmt):
            body = "\n".join(f"        {self.stmt(s)}" for s in stmt.body)
            return f"while ({self.cond(stmt.condition)}) {{\n{body}\n    }}"
        elif isinstance(stmt, IfStmt):
            then_b = "\n".join(f"        {self.stmt(s)}" for s in stmt.then_body)
            else_b = (
                f" else {{\n{self.block(stmt.else_body)}\n    }}"
                if stmt.else_body
                else ""
            )
            return f"if ({self.cond(stmt.condition)}) {{\n{then_b}\n    }}{else_b}"
        return ""

    def expr(self, expr):
        """ExprNode → C expression"""
        if isinstance(expr, VarNode):
            return expr.name
        if isinstance(expr, NumNode) and isinstance(expr.value, (int, float)):
            return f"{float(expr.value)}f"
        if isinstance(expr, BinOpNode):
            return f"({self.expr(expr.left)} {expr.op} {self.expr(expr.right)})"
        return "0.0f"

    def cond(self, cond):
        """Condition/Powerset → C boolean, with spaces for readability"""
        if isinstance(cond, PowersetNode):
            ors = []
            for box in cond.boxes:
                ands = []
                for i, iv in enumerate(box.intervals):
                    v = self.varlist[i]
                    low, high = float(iv.lower.value), float(iv.upper.value)
                    ands.append(f"{v} >= {low}f && {v} <= {high}f")
                ors.append("(" + " && ".join(ands) + ")")
            return " || ".join(ors)
        if isinstance(cond, ComparisonNode):
            return f"{self.expr(cond.left)} {cond.op} {self.expr(cond.right)}"
        if isinstance(cond, AndNode):
            return " && ".join(f"({self.cond(o)})" for o in cond.operands)
        if isinstance(cond, OrNode):
            return " || ".join(f"({self.cond(o)})" for o in cond.operands)
        return "true"

    def block(self, block):
        """Block → indented stmts"""
        return "\n".join(f"        {self.stmt(s)}" for s in block)

    def assert_stmt(self, stmt):
        """Assert → __ASTREE_assert((...)) with extra parentheses for C parser, formatted for readability"""
        cond = stmt.condition
        # If it's an OrNode or PowersetNode, pretty print each clause on its own line
        if isinstance(cond, OrNode):
            clauses = [self.cond(c) for c in cond.operands]
            joined = "\n        || ".join(f"({clause})" for clause in clauses)
            return f"__ASTREE_assert((\n        {joined}\n    ));"
        elif isinstance(cond, PowersetNode):
            # Each box is a clause
            clauses = []
            for box in cond.boxes:
                ands = []
                for i, iv in enumerate(box.intervals):
                    v = self.varlist[i]
                    low, high = float(iv.lower.value), float(iv.upper.value)
                    ands.append(f"{v} >= {low}f && {v} <= {high}f")
                clause = " && ".join(ands)
                clauses.append(f"({clause})")
            joined = "\n        || ".join(clauses)
            return f"__ASTREE_assert((\n        {joined}\n    ));"
        else:
            # For other cases, just add spaces around operators for readability
            expr = self.cond(cond)
            expr = expr.replace("&&", " && ").replace("||", " || ")
            return f"__ASTREE_assert(({expr}));"


def main():
    parser = argparse.ArgumentParser(
        description="Converts *.txt benchmark files to Astrée C format (*_astree.c).",
        epilog="Example: python astree_gen.py -b benchmarks/ -n motivation",
    )
    parser.add_argument(
        "-b", "--benchmark", required=True, help="Path to the benchmarks directory"
    )
    parser.add_argument(
        "-n",
        "--name-benchmark",
        dest="benchmark_name",
        default=None,
        help="Process only this benchmark (e.g., 'motivation'); omit to process all benchmarks",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite existing output files",
    )
    args = parser.parse_args()

    bench = Path(args.benchmark)
    if not bench.is_dir():
        print(f"Not directory: {bench}")
        return 1

    parser = NRAParser(str(_ROOT / "grammar.lark"))

    # If a specific benchmark name is provided, only process that subdirectory
    if args.benchmark_name:
        bench_dir = bench / args.benchmark_name
        if not bench_dir.is_dir():
            print(f"Benchmark '{args.benchmark_name}' not found in {bench}")
            return 1
        txt_files = list(bench_dir.glob("*.txt"))
        if not txt_files:
            print(f"No .txt files in {bench_dir}")
            return 1
    else:
        txt_files = list(bench.glob("**/*.txt"))  # Recursive

    print(f"Found {len(txt_files)} .txt files")
    for txt in txt_files:
        try:
            print(f"Processing: {txt}")
            ast = parser.parse_file(str(txt))
            gen = AstreeGenerator(ast)
            out = txt.parent / f"{txt.stem}_astree.c"
            gen.generate(out, force=args.force)
        except Exception as e:
            print(f"Error: {txt}: {e}")
            traceback.print_exc()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
