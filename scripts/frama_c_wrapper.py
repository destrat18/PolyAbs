#!/usr/bin/env python3
"""
Frama-C/Eva Wrapper

Eva emits one show-line per execution-path split. Each line contains
ALL variables as a comma-separated tuple, in declaration order:

    [eva] file.c:44:
      Frama_C_show_each_POST_var:
      [lo0 .. hi0], [lo1 .. hi1], {v2}

One show-line  →  one box  →  N rows in the CSV (one per variable),
all sharing the same split_index so boxes can be reconstructed later.

CSV columns:
    program, log_folder, log, split_index, variable,
    lower, upper, assertion_result, duration_seconds
"""

import argparse
import csv
import datetime
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# Resolve project root relative to this script's location so the script works
# regardless of the current working directory.
_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT = _SCRIPT_DIR.parent  # scripts/ → project root
sys.path.insert(0, str(_ROOT / "src"))

from parser import NRAParser, VarsDeclStmt

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

SHOW_FN = "Frama_C_show_each_POST_var"

# Regex-driven extraction of Frama-C/Eva POST payloads.
#
# A payload starts right after "Frama_C_show_each_POST_var:" and ends before
# the next Frama-C log tag line (e.g. "[eva]", "[kernel]", "[report]", ...)
# or end-of-file. Value lines such as "[-0. .. 10.]" are preserved because
# they do not start with "[<letter>".
_RE_SHOW_BLOCK = re.compile(
    rf"{re.escape(SHOW_FN)}:\s*(?P<payload>.*?)(?=\n\s*\[[A-Za-z][^\]]*\]|\Z)",
    re.DOTALL,
)

# One value token in a payload: interval, singleton, or bare number.
_RE_VALUE_TOKEN = re.compile(
    r"\[[^\[\]]*\]|\{[^{}]*\}|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)

_RE_VALID = re.compile(r"\[\s*Valid\s*\].*[Aa]ssertion")
_RE_UNKNOWN = re.compile(r"assertion got status unknown")
_RE_INVALID = re.compile(r"\[\s*Invalid\s*\].*[Aa]ssertion")

_CSV_FIELDS = [
    "program",
    "log_folder",
    "log",
    "split_index",
    "variable",
    "lower",
    "upper",
    "assertion_result",
    "duration_seconds",
]

_STATS_FIELDS = [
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


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _grammar_file() -> str:
    return str(_ROOT / "grammar.lark")


def _get_varlist(txt_path: Path) -> list[str]:
    nra_parser = NRAParser(grammar_file=_grammar_file())
    ast = nra_parser.parse_file(str(txt_path))
    decl = next((s for s in ast if isinstance(s, VarsDeclStmt)), None)
    return list(decl.variables) if decl else []


def _parse_bound(s: str) -> float:
    s = s.strip()
    if s in ("--", "+inf", "inf", "+∞", "MAX"):
        return float("inf")
    if s in ("-inf", "-∞", "-MAX"):
        return float("-inf")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _parse_one_token(token: str) -> tuple[float, float]:
    """
    Parse a single Eva value token into (lo, hi).

    Supported forms:
        [lo .. hi]   — interval
        {v}          — singleton  → (v, v)
        bare number  — singleton  → (v, v)
    """
    token = token.strip()
    if token.startswith("[") and token.endswith("]"):
        inner = token[1:-1]
        parts = inner.split("..")
        if len(parts) == 2:
            return _parse_bound(parts[0]), _parse_bound(parts[1])
    if token.startswith("{") and token.endswith("}"):
        v = _parse_bound(token[1:-1])
        return v, v
    # bare number
    try:
        v = float(token)
        return v, v
    except ValueError:
        return float("nan"), float("nan")


def _split_value_tokens(s: str) -> list[str]:
    """
    Split a comma-separated list of Eva value tokens, respecting brackets.

    Input:  "[0.1 .. 10.], [0.05 .. 1.], {1.}"
    Output: ["[0.1 .. 10.]", "[0.05 .. 1.]", "{1.}"]
    """
    tokens = []
    depth = 0
    buf = []
    for ch in s:
        if ch in ("[", "{"):
            depth += 1
            buf.append(ch)
        elif ch in ("]", "}"):
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            t = "".join(buf).strip()
            if t:
                tokens.append(t)
            buf = []
        else:
            buf.append(ch)
    t = "".join(buf).strip()
    if t:
        tokens.append(t)
    return tokens


# ──────────────────────────────────────────────────────────────────────────────
# Core parser
# ──────────────────────────────────────────────────────────────────────────────
def _collect_boxes(eva_output: str) -> list[list[tuple[float, float]]]:
    """
    Collect all Frama_C_show_each_POST_var boxes from Eva output.

    Eva emits values either:
      (A) All on one line (few variables):
            [eva] file.c:29:
              Frama_C_show_each_POST_var: [3. .. 4.], [3. .. 4.]

      (B) One value per continuation line (many variables):
            [eva] file.c:126:
              Frama_C_show_each_POST_var:
              [-0. .. 9.99],
              [1.4e-45 .. 10.],
              {1.},
              {0}

    Strategy:
      1. Find each SHOW_FN header line.
      2. Collect the full raw payload string by:
         - Taking whatever is after "SHOW_FN:" on the header line, AND
         - Appending all following non-[eva]-tag lines until a new tag appears.
      3. Split the full payload string into individual tokens using
         _split_value_tokens (bracket-aware comma split).
      4. Parse each token into (lo, hi).
    """
    boxes: list[list[tuple[float, float]]] = []

    for m in _RE_SHOW_BLOCK.finditer(eva_output):
        payload = m.group("payload")
        tokens = [
            t.group(0).strip().rstrip(",") for t in _RE_VALUE_TOKEN.finditer(payload)
        ]
        if not tokens:
            continue
        boxes.append([_parse_one_token(t) for t in tokens])

    return boxes


def _parse_assert_status(eva_output: str) -> str:
    if _RE_INVALID.search(eva_output):
        return "unsafe"
    if _RE_UNKNOWN.search(eva_output):
        return "unknown"
    if _RE_VALID.search(eva_output):
        return "safe"
    return "unknown"


def _discover_benchmarks(bench_root: str) -> list[str]:
    if not os.path.isdir(bench_root):
        return []
    names = []
    for entry in sorted(os.listdir(bench_root)):
        path = os.path.join(bench_root, entry)
        if os.path.isdir(path) and any(f.endswith(".txt") for f in os.listdir(path)):
            names.append(entry)
    return names


# ──────────────────────────────────────────────────────────────────────────────
# Build CSV rows
# ──────────────────────────────────────────────────────────────────────────────


def build_rows(
    boxes: list[list[tuple[float, float]]],
    varlist: list[str],
    assert_status: str,
    duration: float,
    program: str,
    log_folder: str,
    logname: str,
) -> list[dict]:
    """
    Convert boxes into CSV rows.

    Each box  →  one split_index.
    Each variable in the box  →  one row with that split_index.

    split_index lets you reconstruct boxes later:
        df.groupby('split_index')[['variable','lower','upper']]
    """
    rows = []
    for split_idx, box in enumerate(boxes):
        for var_idx, var in enumerate(varlist):
            if var_idx < len(box):
                lo, hi = box[var_idx]
            else:
                lo, hi = float("nan"), float("nan")
            rows.append(
                {
                    "program": program,
                    "log_folder": log_folder,
                    "log": logname,
                    "split_index": split_idx,
                    "variable": var,
                    "lower": lo,
                    "upper": hi,
                    "assertion_result": assert_status,
                    "duration_seconds": f"{duration:.6f}",
                }
            )
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Output writing
# ──────────────────────────────────────────────────────────────────────────────


def write_outputs(
    benchmark: str,
    timestamp: str,
    output_dir: str,
    eva_output: str,
    rows: list[dict],
    duration: float,
) -> str:
    expr_dir = os.path.join(
        output_dir,
        benchmark,
        f"expr_framac_{benchmark}_{timestamp}",
    )
    os.makedirs(expr_dir, exist_ok=True)

    # 1. Raw Eva log
    logname = f"log_framac_{benchmark}_{timestamp}.log"
    with open(os.path.join(expr_dir, logname), "w") as f:
        f.write(eva_output)

    # 2. Stats CSV — single row, total_s only
    statsname = f"stats_framac_{benchmark}_{timestamp}.csv"
    with open(os.path.join(expr_dir, statsname), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(_STATS_FIELDS)
        w.writerow(["runtime", "", "", "", "", "", f"{duration:.6f}", "", "", ""])

    # 3. Per-variable results CSV
    csv_name = f"framac_{benchmark}_{timestamp}.csv"
    with open(os.path.join(expr_dir, csv_name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    n_boxes = len({r["split_index"] for r in rows})
    print(f"    Expr dir : {expr_dir}")
    print(f"    Log      : {logname}")
    print(f"    Stats    : {statsname}")
    print(f"    CSV      : {csv_name}  ({n_boxes} boxes, {len(rows)} records)")
    return expr_dir


# ──────────────────────────────────────────────────────────────────────────────
# Run Eva
# ──────────────────────────────────────────────────────────────────────────────


def run_eva(c_path: str, precision: int, frama_c_path: str) -> tuple[str, float]:
    cmd = [
        frama_c_path,
        c_path,
        "-eva",
        "-eva-precision",
        str(precision),
        "-report",
    ]
    print(f"  Running: {' '.join(cmd)}")
    start = time.perf_counter()
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return result.stdout, time.perf_counter() - start


# ──────────────────────────────────────────────────────────────────────────────
# Per-benchmark runner
# ──────────────────────────────────────────────────────────────────────────────


def run_benchmark(
    benchmark: str,
    bench_dir: str,
    output_dir: str,
    timestamp: str,
    precision: int,
    frama_c_path: str,
) -> bool:
    txt_files = [f for f in os.listdir(bench_dir) if f.endswith(".txt")]
    c_files = [f for f in os.listdir(bench_dir) if f.endswith("_framac.c")]

    if not txt_files:
        print(f"  [skip] {benchmark}: no .txt file found")
        return False
    if not c_files:
        print(f"  [skip] {benchmark}: no _framac.c file (run frama_c_gen.py first)")
        return False

    txt_path = os.path.join(bench_dir, txt_files[0])
    c_path = os.path.join(bench_dir, c_files[0])

    try:
        varlist = _get_varlist(Path(txt_path))
    except Exception as e:
        print(f"  [error] {benchmark}: could not parse .txt – {e}")
        return False

    eva_output, duration = run_eva(c_path, precision, frama_c_path)
    print(f"  Elapsed : {duration:.3f}s")

    boxes = _collect_boxes(eva_output)
    assert_status = _parse_assert_status(eva_output)

    print(f"  Boxes   : {len(boxes)}")
    for i, box in enumerate(boxes):
        parts = ", ".join(f"{v}=[{lo}..{hi}]" for v, (lo, hi) in zip(varlist, box))
        print(f"    [{i}] {parts}")
    print(f"  Assert  : {assert_status}")

    log_folder = f"expr_framac_{benchmark}_{timestamp}"
    logname = f"log_framac_{benchmark}_{timestamp}.log"

    rows = build_rows(
        boxes=boxes,
        varlist=varlist,
        assert_status=assert_status,
        duration=duration,
        program=benchmark,
        log_folder=log_folder,
        logname=logname,
    )

    write_outputs(
        benchmark=benchmark,
        timestamp=timestamp,
        output_dir=output_dir,
        eva_output=eva_output,
        rows=rows,
        duration=duration,
    )
    return True


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Frama-C/Eva analysis over NRA benchmarks"
    )
    parser.add_argument(
        "--benchmark",
        "-b",
        default="benchmarks",
        help="Benchmark directory containing subdirectories for each benchmark "
        "(default: benchmarks)",
    )
    parser.add_argument(
        "-n",
        "--benchmark-name",
        dest="benchmark_name",
        default=None,
        help="Specific benchmark name to run (e.g. 'motivation'). "
        "Omit to run all benchmarks.",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/frama_c",
        help="Root output directory for logs and CSVs (default: experiments/frama_c)",
    )
    parser.add_argument(
        "--eva-precision",
        type=int,
        default=11,
        help="Eva precision level passed to -eva-precision (default: 11)",
    )
    parser.add_argument(
        "--frama-c-path",
        default="frama-c",
        help="Path to the frama-c executable (default: frama-c)",
    )

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    benchmarks = _discover_benchmarks(args.benchmark)
    if not benchmarks:
        print(f"Error: no benchmarks found in '{args.benchmark}'.")
        sys.exit(1)
    print(f"Found benchmarks: {', '.join(benchmarks)}")

    if args.benchmark_name:
        if args.benchmark_name not in benchmarks:
            print(
                f"Error: '{args.benchmark_name}' not found. "
                f"Available: {', '.join(benchmarks)}"
            )
            sys.exit(1)
        benchmarks = [args.benchmark_name]

    timestamp = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")
    print(f"Timestamp: {timestamp}\n")

    failed = []
    for bench in benchmarks:
        print(f"[{bench}]")
        ok = run_benchmark(
            benchmark=bench,
            bench_dir=os.path.join(args.benchmark, bench),
            output_dir=args.output_dir,
            timestamp=timestamp,
            precision=args.eva_precision,
            frama_c_path=args.frama_c_path,
        )
        if not ok:
            failed.append(bench)
        print()

    if failed:
        print(f"Failed benchmarks: {', '.join(failed)}")
        sys.exit(1)
    print("All analyses completed.")


if __name__ == "__main__":
    main()
