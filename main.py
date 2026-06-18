#!/usr/bin/env python3
"""
NRA Program Analysis Tool

Modes:
  interpret:      Run abstract interpretation to compute fixpoint invariants.
  interpret-all:  Run abstract interpretation on all benchmarks in a directory.
  approximate:    Approximate program assertions by iterative box splitting.

Usage:
    python -m main interpret -i <file> -c <config> [-o <output_parent_dir>]
  python -m main interpret-all -i <dir> -c <config> -o <output_dir>
  python -m main approximate -i <file> -c <config> -l <limit>
"""
import argparse
import configparser
import datetime
import logging
import os
import sys
from typing import Tuple

from src import cfg
from src.abstract_interpretator import AbstractInterpreter
from src.canonicalization import Canonicalization
from src.domains import PowerSetBoundedBoxDomain
from src.nra.BoxChecker import BoxChecker, GurobiSolver, HighsSolver, ORToolsSolver
from src.parser import BoundsStmt, InitStmt, VarsDeclStmt
from src.semantics import PowerSetBoundedBoxAbstractSemantic
from src.semantics.power_set_bounded_box_abstract_semantics_grid import (
    PowerSetBoundedBoxAbstractSemanticWithGrid,
)

# --- Configuration & Setup Helpers ---


def ensure_logging_configured(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers:
        return

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def load_config(config_path: str) -> configparser.ConfigParser:
    if not os.path.exists(config_path):
        raise ValueError(f"Config file not found: {config_path}")
    parser = configparser.ConfigParser()
    parser.optionxform = str
    if not parser.read(config_path, encoding="utf-8"):
        raise ValueError(f"Unable to read config file: {config_path}")
    return parser


def setup_environment(
    input_path: str,
    config_path: str,
    cache_dir_arg: str = None,
    output_parent_dir_override: str = None,
) -> Tuple[str, str, configparser.ConfigParser]:
    """Prepares output directories, logging, and configuration."""
    # Load config
    config = load_config(config_path)

    # Output Directory: ./<input_dir>/expr_<input_base>_<timestamp>/
    # If output_parent_dir_override is given, it is used as the parent instead of input_dir.
    input_base = os.path.splitext(os.path.basename(input_path))[0]
    timestamp = datetime.datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    if output_parent_dir_override is not None:
        output_dir = os.path.join(
            output_parent_dir_override, f"expr_{input_base}_{timestamp}"
        )
    else:
        input_dir = os.path.dirname(input_path) or "."
        output_dir = os.path.join(input_dir, f"expr_{input_base}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # Cache Directory
    cache_dir = cache_dir_arg
    if cache_dir is None and config.has_option("util", "cache_dir"):
        cache_dir = config.get("util", "cache_dir").strip()
        if not os.path.isabs(cache_dir):
            cache_dir = os.path.join(os.path.dirname(config_path), cache_dir)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    # Logging
    loglevel_str = config.get("util", "log_level", fallback="INFO").upper()
    loglevel = getattr(logging, loglevel_str, logging.INFO)
    logfile = os.path.join(output_dir, f"log_{input_base}_{timestamp}.log")

    # Configure root logger and handlers so both console and file use the same level
    root = logging.getLogger()
    root.setLevel(loglevel)

    # Clear any existing handlers (e.g., from basicConfig)
    for h in list(root.handlers):
        root.removeHandler(h)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(loglevel)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(logfile, mode="w")
    file_handler.setLevel(loglevel)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    logging.info(f"Output directory: {output_dir}")

    return output_dir, cache_dir, config


def create_solver(config: configparser.ConfigParser):
    choice = config.get("grid", "solver", fallback="highs").strip().lower()
    if choice == "highs":
        return HighsSolver(verbose=False)
    if choice == "ortools":
        return ORToolsSolver(verbose=False)
    if choice == "gurobi":
        return GurobiSolver(verbose=False)
    raise ValueError(f"Unknown solver: {choice}")


def parse_program(input_path: str):
    """Parses the NRA program and returns AST, CFG, Variables, and Global Bounds."""
    parser = cfg.NRAParser("grammar.lark")
    ast = parser.parse_file(input_path)
    program_cfg = parser.build_cfg(ast)

    vars_decl = next((s for s in ast if isinstance(s, VarsDeclStmt)), None)
    bounds_stmt = next((s for s in ast if isinstance(s, BoundsStmt)), None)
    init_stmt = next((s for s in ast if isinstance(s, InitStmt)), None)

    if not vars_decl or not bounds_stmt:
        raise ValueError("Program must contain 'vars' and 'bounds' declarations.")

    varlist = list(vars_decl.variables)
    intervals = bounds_stmt.box.intervals

    if len(intervals) != len(varlist):
        raise ValueError(
            f"Bounds count ({len(intervals)}) does not match variable count ({len(varlist)})."
        )

    globals_by_var = {
        var: (float(iv.lower.value), float(iv.upper.value))
        for var, iv in zip(varlist, intervals)
    }

    return ast, program_cfg, varlist, globals_by_var, init_stmt


# --- Command Handlers ---


def run_interpretation(args):
    output_dir, cache_dir, config = setup_environment(
        args.input,
        args.config,
        args.cache_dir,
        getattr(args, "output_parent_dir_override", None),
    )

    # Config parameters
    semantics_name = config.get("interpreter", "semantics").strip()
    max_workers = args.max_workers or config.getint(
        "interpreter", "max_workers", fallback=None
    )

    # Create Solver & BoxChecker
    solver = create_solver(config)
    boxchecker = BoxChecker(max_workers=max_workers, solver=solver, cache_dir=cache_dir)

    try:
        # Parse Program
        ast, program_cfg, varlist, globals_by_var, init_stmt = parse_program(args.input)

        # Initial State
        if init_stmt and init_stmt.value:
            start_state = PowerSetBoundedBoxDomain.constant(
                init_stmt.value, var_names=varlist, globals_by_var=globals_by_var
            )
        else:
            start_state = PowerSetBoundedBoxDomain.top(
                var_names=varlist, globals_by_var=globals_by_var
            )

        # Semantics
        canon = Canonicalization()
        if semantics_name == "default":
            semantics = PowerSetBoundedBoxAbstractSemantic(
                var_names=varlist, canonicalization=canon
            )
        elif semantics_name in ("grid", "gridding"):
            semantics = PowerSetBoundedBoxAbstractSemanticWithGrid(
                var_names=varlist,
                degree=config.getint("grid", "handelman_polynomial_degree"),
                globals_by_var=globals_by_var,
                max_guard_box_refinement_count_per_iteration=config.getint(
                    "grid", "max_guard_box_refinement_count_per_iteration"
                ),
                max_assertion_refinement_count_per_iteration=config.getint(
                    "grid", "max_assertion_refinement_count_per_iteration"
                ),
                canonicalization=canon,
                box_checker=boxchecker,
                split_on_largest_dimension_only=config.getboolean(
                    "grid", "split_on_largest_dimension_only", fallback=False
                ),
            )
        else:
            raise ValueError(f"Unknown semantics: {semantics_name}")

        # Read rounding digits
        rounding_digits_str = config.get("grid", "rounding_digits", fallback="None")
        if rounding_digits_str.lower() == "none":
            rounding_digits = None
        else:
            rounding_digits = int(rounding_digits_str)

        # Save CFG?
        if config.getboolean("util", "save_cfg_as_dot", fallback=False):
            base = os.path.splitext(args.input)[0]
            dotpath = cfg.export_cfg_to_dot(program_cfg, base)
            logging.info(f"Saved CFG DOT -> {dotpath}")

        # Logging Info
        logging.info("=" * 60)
        cfg.print_cfg(program_cfg)
        logging.info(f"Start State: {start_state}")
        logging.info(f"Semantics: {semantics_name}")
        logging.info("Running Abstract Interpretation...")

        # Read k_collapsor
        k_collapsor_str = config.get("interpreter", "k_collapsor", fallback="")
        if k_collapsor_str.strip() == "":
            k_collapsor = None
        else:
            k_collapsor = int(k_collapsor_str)

        # Interpreter
        interpreter = AbstractInterpreter(
            cfg=program_cfg,
            semantic=semantics,
            init=start_state,
            var_names=varlist,
            globals_by_var=globals_by_var,
            epsilon=config.getfloat("grid", "epsilon", fallback=0.0),
            max_guard_box_refinement_count_per_iteration=config.getint(
                "grid", "max_guard_box_refinement_count_per_iteration"
            ),
            max_assertion_refinement_count_per_iteration=config.getint(
                "grid", "max_assertion_refinement_count_per_iteration"
            ),
            apply_widening=config.getboolean("interpreter", "apply_widening"),
            apply_narrowing=config.getboolean("interpreter", "apply_narrowing"),
            max_phase1_iteration=config.getint("interpreter", "max_phase1_iteration"),
            max_phase2_iteration=config.getint("interpreter", "max_phase2_iteration"),
            max_post_phase_iteration=config.getint(
                "interpreter", "max_post_phase_iteration", fallback=0
            ),
            canonicalization=canon,
            box_checker=boxchecker,
            output_dir=output_dir,
            max_workers=config.getint("interpreter", "max_workers", fallback=None),
            rounding_digits=rounding_digits,
            k_collapsor=k_collapsor,
        )

        results = interpreter.interpret()

        # Output Results
        logging.debug("Final Invariants:")
        for nid in sorted(results.keys()):
            logging.debug(f"  Node {nid}: {results[nid]}")

    except Exception as e:
        logging.exception(f"Interpretation failed: {e}")
        sys.exit(1)
    finally:
        boxchecker.shutdown()
    return output_dir


def run_approximation(args):
    from src.approximate import approximate_all_assertions

    output_dir, cache_dir, config = setup_environment(
        args.input, args.config, args.cache_dir
    )

    max_workers = args.max_workers or config.getint(
        "interpreter", "max_workers", fallback=None
    )
    degree = config.getint("grid", "handelman_polynomial_degree")
    solver = create_solver(config)

    try:
        approximate_all_assertions(
            input_path=args.input,
            refine_limit=args.limit,
            handelman_degree=degree,
            solver=solver,
            max_workers=max_workers,
            cache_dir=cache_dir,
            output_dir=output_dir,
        )
    except Exception as e:
        logging.exception(f"Approximation failed: {e}")
        sys.exit(1)


def run_interpretation_all(args):
    import types

    ensure_logging_configured()

    bench_dir = os.path.abspath(args.input)
    config_path = args.config

    # Discover benchmarks: immediate subdirs where <bench_name>/<bench_name>.txt exists
    benchmarks = []
    for name in sorted(os.listdir(bench_dir)):
        subdir = os.path.join(bench_dir, name)
        if not os.path.isdir(subdir):
            continue
        txt = os.path.join(subdir, f"{name}.txt")
        if os.path.isfile(txt):
            benchmarks.append((name, txt))

    logging.info(
        f"[interpret-all] Found {len(benchmarks)} benchmarks: {[b[0] for b in benchmarks]}"
    )

    # Create session directory: <output>/PolyAbs_<session_ts>/
    session_ts = datetime.datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    session_dir = os.path.join(args.output, f"PolyAbs_{session_ts}")
    os.makedirs(session_dir, exist_ok=True)
    logging.info(f"[interpret-all] Session directory: {session_dir}")

    # Run each benchmark
    for bench_name, bench_txt in benchmarks:
        logging.info(f"[interpret-all] Running benchmark: {bench_name} ...")
        bench_parent = os.path.join(session_dir, bench_name)
        os.makedirs(bench_parent, exist_ok=True)

        single_args = types.SimpleNamespace(
            input=bench_txt,
            config=config_path,
            cache_dir=None,
            max_workers=args.max_workers,
            output_parent_dir_override=bench_parent,
        )

        try:
            output_dir = run_interpretation(single_args)
            logging.info(f"[interpret-all] '{bench_name}' done -> {output_dir}")
        except (Exception, SystemExit) as e:
            logging.info(f"[interpret-all] '{bench_name}' FAILED: {e}")


# --- Main Entry Point ---


def main():
    parser = argparse.ArgumentParser(
        description="NRA Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True, help="Analysis Mode"
    )

    # Shared Arguments
    def add_shared_args(p):
        p.add_argument("-i", "--input", required=True, help="Input program file")
        p.add_argument("-c", "--config", required=True, help="Config file")
        p.add_argument("-d", "--cache-dir", help="Cache directory (optional)")
        p.add_argument("--max-workers", type=int, help="Override max workers")

    # Interpret
    p_interpret = subparsers.add_parser(
        "interpret",
        help="Run Abstract Interpretation",
    )
    add_shared_args(p_interpret)
    p_interpret.add_argument(
        "-o",
        "--output-parent-dir",
        dest="output_parent_dir_override",
        help="Parent directory where expr_<program>_<timestamp> will be created",
    )
    p_interpret.set_defaults(func=run_interpretation)

    # Interpret All
    p_interpret_all = subparsers.add_parser(
        "interpret-all",
        help="Run Abstract Interpretation on all benchmarks in a directory",
    )
    p_interpret_all.add_argument(
        "-i",
        "--input",
        required=True,
        help="Directory containing benchmark subdirectories",
    )
    p_interpret_all.add_argument("-c", "--config", required=True, help="Config file")
    p_interpret_all.add_argument(
        "-o",
        "--output",
        required=True,
        help="Base output directory (PolyAbs_<timestamp> session folder created inside)",
    )
    p_interpret_all.add_argument("--max-workers", type=int, help="Override max workers")
    p_interpret_all.set_defaults(func=run_interpretation_all)

    # Approximate
    p_approx = subparsers.add_parser("approximate", help="Approximate Assertions")
    add_shared_args(p_approx)
    p_approx.add_argument(
        "-l", "--limit", type=int, required=True, help="Max box splits per assertion"
    )
    p_approx.set_defaults(func=run_approximation)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
