#!/usr/bin/env python3
"""
NRA → MOPSA Universal Language Generator

Converts *.txt benchmark files in the given directory to MOPSA universal language format (*.u).
Usage: python mopsa_gen.py -b <benchmark_directory> [-n <benchmark_name>] [-f]
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

# Resolve project root relative to this script's location so the script works
# regardless of the current working directory.
_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT = _SCRIPT_DIR.parent  # scripts/ → project root
sys.path.insert(0, str(_ROOT / "src"))

from parser import (  # noqa: E402
    AndNode,
    AssertStmt,
    AssignStmt,
    BinOpNode,
    BoundsStmt,
    ComparisonNode,
    IfStmt,
    InitStmt,
    NRAParser,
    NumNode,
    OrNode,
    PowersetNode,
    VarNode,
    VarsDeclStmt,
    WhileStmt,
)


class MopsaGenerator:
    """NRA AST → MOPSA universal language (.u)"""

    def __init__(self, ast):
        self.ast = ast
        self.vars_decl = next((s for s in ast if isinstance(s, VarsDeclStmt)), None)
        self.bounds_stmt = next((s for s in ast if isinstance(s, BoundsStmt)), None)
        self.init_stmt = next((s for s in ast if isinstance(s, InitStmt)), None)
        self.varlist = self.vars_decl.variables if self.vars_decl else []

        # Map var -> (low_str, high_str) for global bounds
        self.global_bounds = {}
        if self.bounds_stmt and self.varlist:
            for v, iv in zip(self.varlist, self.bounds_stmt.box.intervals):
                low = self._numlit(iv.lower.value)
                high = self._numlit(iv.upper.value)
                self.global_bounds[v] = (low, high)

    def generate(self, output_path: Path, force: bool = False):
        """Write MOPSA .u file"""
        if output_path.exists() and not force:
            print(f"File exists, skipping: {output_path}")
            return

        code = self.program()
        with open(output_path, "w") as f:
            f.write(code)

        print(f"Generated: {output_path}")

    # --------------------------
    # Top-level structure
    # --------------------------

    def program(self) -> str:
        parts = []
        parts.append(self.decls())
        parts.append("")
        parts.append(self.global_bounds_block())
        parts.append("")
        parts.append(self.init_bounds_block())
        parts.append("")
        parts.append(self.stmts_block())
        parts.append("")
        parts.append("print();")
        parts.append("")
        return "\n".join(parts)

    def decls(self) -> str:
        if not self.varlist:
            return ""
        return "\n".join(f"real {v};" for v in self.varlist)

    def global_bounds_block(self) -> str:
        if not self.global_bounds:
            return ""
        lines = ["// global bounds (@bounds)"]
        for v in self.varlist:
            if v not in self.global_bounds:
                continue
            low, high = self.global_bounds[v]
            lines.append(f"assume({v} >= {low});")
            lines.append(f"assume({v} <= {high});")
        return "\n".join(lines)

    def init_bounds_block(self) -> str:
        # From @init first box, if present
        if not self.init_stmt or not getattr(self.init_stmt, "value", None):
            return ""
        if not getattr(self.init_stmt.value, "boxes", None):
            return ""
        if not self.init_stmt.value.boxes:
            return ""

        box0 = self.init_stmt.value.boxes[0]
        lines = ["// initial bounds (@init)"]
        for v, iv in zip(self.varlist, box0.intervals):
            low = self._numlit(iv.lower.value)
            high = self._numlit(iv.upper.value)
            lines.append(f"assume({v} >= {low});")
            lines.append(f"assume({v} <= {high});")
        return "\n".join(lines)

    def stmts_block(self) -> str:
        lines = []
        for stmt in self.ast:
            # skip declarations/bounds/init/asserts
            if isinstance(stmt, (VarsDeclStmt, BoundsStmt, InitStmt, AssertStmt)):
                continue
            if isinstance(stmt, (AssignStmt, WhileStmt, IfStmt)):
                lines.append(self.stmt(stmt))
        return "\n".join(lines)

    # --------------------------
    # Enforce bounds
    # --------------------------

    def enforce_lhs_global_bounds(self, varname: str) -> str:
        """Re-enforce global bounds only for the given variable (if known)."""
        if varname not in self.global_bounds:
            return ""
        low, high = self.global_bounds[varname]
        return "\n".join(
            [
                f"assume({varname} >= {low});",
                f"assume({varname} <= {high});",
            ]
        )

    # --------------------------
    # Statement rendering
    # --------------------------

    def stmt(self, stmt) -> str:
        if isinstance(stmt, AssignStmt):
            lhs = stmt.variable
            rhs = self.expr(stmt.expr)
            out = [f"{lhs} = {rhs};"]
            enf = self.enforce_lhs_global_bounds(lhs)
            if enf:
                out.append(enf)
            return "\n".join(out)

        if isinstance(stmt, WhileStmt):
            body = "\n".join(
                self.stmt(s) for s in stmt.body if not isinstance(s, AssertStmt)
            )
            return f"while ({self.cond(stmt.condition)}) {{\n{self._indent(body)}\n}}"

        if isinstance(stmt, IfStmt):
            then_body = "\n".join(
                self.stmt(s) for s in stmt.then_body if not isinstance(s, AssertStmt)
            )
            else_body = ""
            if stmt.else_body:
                else_rendered = "\n".join(
                    self.stmt(s)
                    for s in stmt.else_body
                    if not isinstance(s, AssertStmt)
                )
                else_body = f"\nelse {{\n{self._indent(else_rendered)}\n}}"
            return f"if ({self.cond(stmt.condition)}) {{\n{self._indent(then_body)}\n}}{else_body}"

        return ""

    # --------------------------
    # Expressions / conditions
    # --------------------------

    def expr(self, expr) -> str:
        if isinstance(expr, VarNode):
            return expr.name
        if isinstance(expr, NumNode) and isinstance(expr.value, (int, float)):
            return self._numlit(expr.value)
        if isinstance(expr, BinOpNode):
            return f"({self.expr(expr.left)} {expr.op} {self.expr(expr.right)})"
        return "0"

    def cond(self, cond) -> str:
        if isinstance(cond, PowersetNode):
            ors = []
            for box in cond.boxes:
                ands = []
                for i, iv in enumerate(box.intervals):
                    if i >= len(self.varlist):
                        continue
                    v = self.varlist[i]
                    low = self._numlit(iv.lower.value)
                    high = self._numlit(iv.upper.value)
                    ands.append(f"{v} >= {low} && {v} <= {high}")
                ors.append("(" + " && ".join(ands) + ")")
            return " || ".join(ors)

        if isinstance(cond, ComparisonNode):
            return f"{self.expr(cond.left)} {cond.op} {self.expr(cond.right)}"

        if isinstance(cond, AndNode):
            return " && ".join(f"({self.cond(o)})" for o in cond.operands)

        if isinstance(cond, OrNode):
            return " || ".join(f"({self.cond(o)})" for o in cond.operands)

        return "true"

    # --------------------------
    # Helpers
    # --------------------------

    def _indent(self, s: str, spaces: int = 2) -> str:
        if not s.strip():
            return ""
        pad = " " * spaces
        return "\n".join(
            pad + line if line.strip() else line for line in s.splitlines()
        )

    def _numlit(self, x) -> str:
        # Keep numbers readable and stable (e.g., 10 instead of 10.0)
        try:
            xf = float(x)
            return f"{xf:g}"
        except Exception:
            return str(x)


def main():
    ap = argparse.ArgumentParser(
        description="Converts *.txt benchmark files to MOPSA universal language format (*.u).",
        epilog="Example: python mopsa_gen.py -b benchmarks/ -n motivation",
    )
    ap.add_argument(
        "-b", "--benchmark", required=True, help="Path to the benchmarks directory"
    )
    ap.add_argument(
        "-n",
        "--benchmark-name",
        "--name-benchmark",
        dest="benchmark_name",
        default=None,
        help="Process only this benchmark (e.g., 'motivation'); omit to process all benchmarks",
    )
    ap.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite existing output files",
    )
    args = ap.parse_args()

    bench = Path(args.benchmark)
    if not bench.is_dir():
        print(f"Not directory: {bench}")
        return 1

    parser = NRAParser(str(_ROOT / "grammar.lark"))

    if args.benchmark_name:
        # Specific benchmark
        bench_dir = bench / args.benchmark_name
        if not bench_dir.is_dir():
            print(f"Benchmark '{args.benchmark_name}' not found in {bench}")
            return 1
        txt_files = list(bench_dir.glob("*.txt"))
        if not txt_files:
            print(f"No .txt files in {bench_dir}")
            return 1
    else:
        # All benchmarks
        txt_files = list(bench.glob("**/*.txt"))  # recursive

    print(f"Found {len(txt_files)} .txt files")

    for txt in txt_files:
        try:
            print(f"Processing: {txt}")
            ast = parser.parse_file(str(txt))

            gen = MopsaGenerator(ast)
            out = txt.parent / f"{txt.stem}.u"
            gen.generate(out, force=args.force)

        except Exception as e:
            print(f"Error: {txt}: {e}")
            traceback.print_exc()

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
