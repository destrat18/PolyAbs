import argparse
import csv
import glob
import itertools
import math
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

import main
from scripts.astree_wrapper import parse_log
from src.domains.bounded_box_domain import BoundedBoxDomain
from src.domains.powerset_domain import PowerSetBoundedBoxDomain
from src.parser import AssertStmt, PowersetNode

# Canonical program order matching the paper tables
ALL_PROGRAMS_ORDER = [
    "circle",
    "circle-if",
    "hyperbola",
    "hyperbola-if",
    "motivation",
    "motivation-pos",
    "freire1",
    "sqrt",
    "exponential-decay",
    "simple-harmonic-oscillator",
    "van-der-pol-oscillator",
    "diffeq",
    "dijkstra",
    "hard",
]


def _sort_programs(programs):
    """Sort programs in canonical paper order; unknown programs go at the end."""
    order = {p: i for i, p in enumerate(ALL_PROGRAMS_ORDER)}
    return sorted(programs, key=lambda p: order.get(p, len(ALL_PROGRAMS_ORDER)))


# Plot styling parameters (tweak these to control appearance)
ASSERTION_LINEWIDTH = 0.5
REACHABLE_LINEWIDTH = 2.5
POINT_MARKER_SIZE = 100
GRID_LINESTYLE = "--"
GRID_LINEWIDTH = 1.0
GRID_ALPHA = 0.9
TICK_TARGET = 5

# Seaborn style settings (tweak these)
SEABORN_STYLE = "white"
SEABORN_CONTEXT = "paper"
SEABORN_FONT_SCALE = 1.2


# Assertion style: 'solid', 'dashed', or 'dotted'
ASSERTION_STYLE = "dashed"


def plot_boxes(
    varlist,
    assertion_ps,
    fixed_point_ps,
    output_dir,
    program,
    tool_name,
    globals_by_var,
):
    # Use seaborn styling for publication-quality plots
    sns.set_style(SEABORN_STYLE)
    sns.set_context(SEABORN_CONTEXT, font_scale=SEABORN_FONT_SCALE)

    # Map user-facing assertion style into matplotlib linestyle
    _style_map = {"solid": "-", "dashed": "--", "dotted": ":"}
    assertion_linestyle = _style_map.get(ASSERTION_STYLE, "-")

    if len(varlist) <= 2:
        fig, ax = plt.subplots()
    elif len(varlist) == 3:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
    else:
        print(f"[WARN] Cannot plot for {len(varlist)} variables")
        return

    # Add grid for 1D and 2D plots to improve readability
    if len(varlist) <= 2:
        ax.grid(
            True, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH, alpha=GRID_ALPHA
        )

    # Choose publication-friendly colors from seaborn palettes
    assertion_color = sns.color_palette("flare", 4)[2]
    reachable_color = sns.color_palette("crest", 4)[2]

    # Helper to compute a 'nice' tick step and set ticks for an axis
    def _set_ticks(axis, vmin, vmax, ntarget=5):
        span = float(vmax) - float(vmin)
        if span <= 0:
            try:
                axis.set_ticks([vmin])
            except Exception:
                pass
            return
        raw_step = span / float(ntarget)
        # nice step: 1,2,5 * 10^k
        exp = math.floor(math.log10(raw_step))
        base = 10**exp
        for mul in [1, 2, 5, 10]:
            step = base * mul
            if step >= raw_step:
                break
        # compute nice tick range
        start = math.ceil(vmin / step) * step
        ticks = []
        t = start
        while t <= vmax + 1e-9 and len(ticks) < ntarget + 3:
            ticks.append(round(t, max(0, -exp + 2)))
            t += step
        try:
            axis.set_ticks(ticks)
        except Exception:
            # axis may be xaxis/yaxis/zaxis object or mpl axis
            try:
                axis.axes.set_xticks(ticks)
            except Exception:
                pass

    # Plot assertion boxes in red (dashed)
    for box in assertion_ps._elements:
        is_point = all(iv.lower == iv.upper for iv in box.intervals)
        if is_point:
            pos = [iv.lower for iv in box.intervals]
            if len(varlist) == 1:
                ax.scatter(
                    pos[0],
                    0,
                    s=POINT_MARKER_SIZE,
                    color=assertion_color,
                )
            elif len(varlist) == 2:
                ax.scatter(
                    pos[0],
                    pos[1],
                    s=POINT_MARKER_SIZE,
                    color=assertion_color,
                )
            elif len(varlist) == 3:
                ax.scatter(
                    pos[0],
                    pos[1],
                    pos[2],
                    s=POINT_MARKER_SIZE,
                    color=assertion_color,
                )
        else:
            if len(varlist) == 1:
                x0, x1 = box.intervals[0].lower, box.intervals[0].upper
                ax.plot(
                    [x0, x1],
                    [0, 0],
                    color=assertion_color,
                    linewidth=ASSERTION_LINEWIDTH,
                    linestyle=assertion_linestyle,
                )
            elif len(varlist) == 2:
                x0, x1 = box.intervals[0].lower, box.intervals[0].upper
                y0, y1 = box.intervals[1].lower, box.intervals[1].upper
                rect = plt.Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor=assertion_color,
                    linewidth=ASSERTION_LINEWIDTH,
                    linestyle=assertion_linestyle,
                )
                ax.add_patch(rect)
            elif len(varlist) == 3:
                x0, x1 = box.intervals[0].lower, box.intervals[0].upper
                y0, y1 = box.intervals[1].lower, box.intervals[1].upper
                z0, z1 = box.intervals[2].lower, box.intervals[2].upper
                # Plot the 12 edges of the box
                edges = [
                    ([x0, x1], [y0, y0], [z0, z0]),  # bottom front
                    ([x0, x1], [y1, y1], [z0, z0]),
                    ([x0, x0], [y0, y1], [z0, z0]),
                    ([x1, x1], [y0, y1], [z0, z0]),
                    ([x0, x1], [y0, y0], [z1, z1]),  # top front
                    ([x0, x1], [y1, y1], [z1, z1]),
                    ([x0, x0], [y0, y1], [z1, z1]),
                    ([x1, x1], [y0, y1], [z1, z1]),
                    ([x0, x0], [y0, y0], [z0, z1]),  # vertical
                    ([x0, x0], [y1, y1], [z0, z1]),
                    ([x1, x1], [y0, y0], [z0, z1]),
                    ([x1, x1], [y1, y1], [z0, z1]),
                ]
                for edge in edges:
                    ax.plot3D(
                        edge[0],
                        edge[1],
                        edge[2],
                        color=assertion_color,
                        linewidth=ASSERTION_LINEWIDTH,
                        linestyle=assertion_linestyle,
                    )

    # Plot reachable boxes in blue (solid)
    for box in fixed_point_ps._elements:
        is_point = all(iv.lower == iv.upper for iv in box.intervals)
        if is_point:
            pos = [iv.lower for iv in box.intervals]
            if len(varlist) == 1:
                ax.scatter(
                    pos[0],
                    0,
                    s=POINT_MARKER_SIZE,
                    color=reachable_color,
                )
            elif len(varlist) == 2:
                ax.scatter(
                    pos[0],
                    pos[1],
                    s=POINT_MARKER_SIZE,
                    color=reachable_color,
                )
            elif len(varlist) == 3:
                ax.scatter(
                    pos[0],
                    pos[1],
                    pos[2],
                    s=POINT_MARKER_SIZE,
                    color=reachable_color,
                )
        else:
            if len(varlist) == 1:
                x0, x1 = box.intervals[0].lower, box.intervals[0].upper
                ax.plot(
                    [x0, x1],
                    [0, 0],
                    color=reachable_color,
                    linewidth=REACHABLE_LINEWIDTH,
                )
            elif len(varlist) == 2:
                x0, x1 = box.intervals[0].lower, box.intervals[0].upper
                y0, y1 = box.intervals[1].lower, box.intervals[1].upper
                rect = plt.Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor=reachable_color,
                    linewidth=REACHABLE_LINEWIDTH,
                    linestyle="-",
                )
                ax.add_patch(rect)
            elif len(varlist) == 3:
                x0, x1 = box.intervals[0].lower, box.intervals[0].upper
                y0, y1 = box.intervals[1].lower, box.intervals[1].upper
                z0, z1 = box.intervals[2].lower, box.intervals[2].upper
                # Plot the 12 edges of the box
                edges = [
                    ([x0, x1], [y0, y0], [z0, z0]),  # bottom front
                    ([x0, x1], [y1, y1], [z0, z0]),
                    ([x0, x0], [y0, y1], [z0, z0]),
                    ([x1, x1], [y0, y1], [z0, z0]),
                    ([x0, x1], [y0, y0], [z1, z1]),  # top front
                    ([x0, x1], [y1, y1], [z1, z1]),
                    ([x0, x0], [y0, y1], [z1, z1]),
                    ([x1, x1], [y0, y1], [z1, z1]),
                    ([x0, x0], [y0, y0], [z0, z1]),  # vertical
                    ([x0, x0], [y1, y1], [z0, z1]),
                    ([x1, x1], [y0, y0], [z0, z1]),
                    ([x1, x1], [y1, y1], [z0, z1]),
                ]
                for edge in edges:
                    ax.plot3D(
                        edge[0],
                        edge[1],
                        edge[2],
                        color=reachable_color,
                        linewidth=REACHABLE_LINEWIDTH,
                    )
    # Do not display legend for publication plots; add axis labels
    try:
        ax.set_xlabel(varlist[0], fontsize=10)
    except Exception:
        pass
    if len(varlist) >= 2:
        try:
            ax.set_ylabel(varlist[1], fontsize=10)
        except Exception:
            pass
    if len(varlist) == 3:
        try:
            ax.set_zlabel(varlist[2], fontsize=10)
        except Exception:
            pass

    # Set axis limits to global bounds (cut plot to global bounds)
    xlim = (globals_by_var[varlist[0]][0], globals_by_var[varlist[0]][1])
    ax.set_xlim(xlim)
    _set_ticks(ax.xaxis, xlim[0], xlim[1])
    if len(varlist) >= 2:
        ylim = (globals_by_var[varlist[1]][0], globals_by_var[varlist[1]][1])
        ax.set_ylim(ylim)
        _set_ticks(ax.yaxis, ylim[0], ylim[1])
    if len(varlist) == 3:
        zlim = (globals_by_var[varlist[2]][0], globals_by_var[varlist[2]][1])
        ax.set_zlim(zlim)
        try:
            _set_ticks(ax.zaxis, zlim[0], zlim[1])
        except Exception:
            pass
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"{program}_{tool_name}_plot.pdf")
    # Save as high-density PDF for publication (vector graphics)
    plt.savefig(plot_path, dpi=600, bbox_inches="tight", format="pdf")
    print(f"[INFO] Plot saved to {plot_path}")
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Run expansion ratio experiment.")
    parser.add_argument(
        "-t",
        "--tools",
        choices=["polyabs", "astree", "MOPSA", "frama_c"],
        nargs="+",
        required=True,
        help="Tools to use (can specify multiple)",
    )
    parser.add_argument(
        "-b", "--benchmark_dir", required=True, help="Path to benchmark directory"
    )
    parser.add_argument(
        "-r",
        "--result_dir",
        required=False,
        default=None,
        help="Path to root results directory (will append tool name). Not required when --polyabs-session-dir is used.",
    )
    parser.add_argument(
        "--polyabs-session-dir",
        required=False,
        default=None,
        dest="polyabs_session_dir",
        help="Path to a PolyAbs session directory (e.g. experiments-core1/PolyAbs_<ts>/) "
        "used directly as the result root, bypassing the tool-subfolder lookup. "
        "When set, -r is not required for the polyabs tool.",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        required=True,
        help="Path to base output directory (will create timestamped subdir)",
    )
    return parser.parse_args()


def run_ours(benchmark_dir, result_dir, output_dir, tool):
    os.makedirs(result_dir, exist_ok=True)

    # List all programs in benchmark_dir (subdirs)
    programs = _sort_programs(
        [
            d
            for d in os.listdir(benchmark_dir)
            if os.path.isdir(os.path.join(benchmark_dir, d))
        ]
    )
    print(f"[INFO] Programs in benchmark_dir ({benchmark_dir}): {programs}")
    # List all programs with results in result_dir
    result_programs = [
        d for d in os.listdir(result_dir) if os.path.isdir(os.path.join(result_dir, d))
    ]
    print(f"[INFO] Programs in result_dir ({result_dir}): {result_programs}")

    results = [{"program": p, "r": ""} for p in programs]
    for program in programs:
        print(f"[INFO] Processing program: {program}")
        program_dir = os.path.join(benchmark_dir, program)
        txt_files = [f for f in os.listdir(program_dir) if f.endswith(".txt")]
        if not txt_files:
            print(f"[WARN] No .txt file found for program {program}")
            continue
        program_txt = os.path.join(program_dir, txt_files[0])

        try:
            ast, program_cfg, varlist, globals_by_var, init_stmt = main.parse_program(
                program_txt
            )
        except Exception as e:
            print(f"[ERROR] Failed to parse program file {program_txt}: {e}")
            continue

        # Find the assertion node in the AST
        from src.parser import AssertStmt, PowersetNode

        assertion_node = None
        for node in ast:
            if isinstance(node, AssertStmt):
                assertion_node = node
        if assertion_node is None:
            print(f"[WARN] No AssertStmt found in AST for {program}")
            continue
        assertion_condition = assertion_node.condition
        # If the assertion is a powerset, use it directly
        if isinstance(assertion_condition, PowersetNode):
            assertion_powerset = assertion_condition
        else:
            print(f"[WARN] Assertion is not a PowersetNode for {program}")
            continue

        assertion_ps = PowerSetBoundedBoxDomain(
            assertion_powerset, var_names=varlist, globals_by_var=globals_by_var
        )

        program_result_dir = os.path.join(result_dir, program)
        if not os.path.isdir(program_result_dir):
            print(f"[WARN] No result dir for program {program} in {result_dir}")
            continue
        log_dirs = [d for d in os.listdir(program_result_dir) if d.startswith("expr_")]
        if not log_dirs:
            print(
                f"[WARN] No log dirs found for program {program} in {program_result_dir}"
            )
            continue
        log_dirs.sort()
        expr_dir = os.path.join(program_result_dir, log_dirs[-1])
        assertion_csvs = [
            f
            for f in os.listdir(expr_dir)
            if f.startswith("assertion") and f.endswith(".csv")
        ]
        if not assertion_csvs:
            print(f"[WARN] No assertion CSV found in {expr_dir}")
            continue
        assertion_csv = os.path.join(expr_dir, assertion_csvs[0])

        try:
            df = pd.read_csv(assertion_csv)
        except Exception as e:
            print(f"[ERROR] Failed to read assertion CSV {assertion_csv}: {e}")
            continue
        var_bounds = []
        for v in varlist:
            lower_col = f"{v}_lower"
            upper_col = f"{v}_upper"
            if lower_col in df.columns and upper_col in df.columns:
                var_bounds.append((lower_col, upper_col))
        if not var_bounds:
            print(f"[WARN] No variable bounds columns found in {assertion_csv}")
            continue
        boxes = []
        for _, row in df.iterrows():
            box = []
            for lower_col, upper_col in var_bounds:
                box.append((row[lower_col], row[upper_col]))
            boxes.append(box)
        if not boxes:
            print(f"[WARN] No boxes found in assertion CSV for {program}")
            continue
        fixed_point_ps = PowerSetBoundedBoxDomain(
            boxes, var_names=varlist, globals_by_var=globals_by_var
        )

        try:
            r = assertion_ps.find_minimum_expansion_ratio_covering_fixed_point(
                assertion_ps, fixed_point_ps
            )
        except Exception as e:
            print(f"[ERROR] Failed to compute r for {program}: {e}")
            continue
        print(f"[INFO] Program: {program}, r: {r}")
        for i, res in enumerate(results):
            if res["program"] == program:
                results[i]["r"] = r
                break

        # Plot if <= 3 variables
        if len(varlist) <= 3:
            plot_boxes(
                varlist,
                assertion_ps,
                fixed_point_ps,
                output_dir,
                program,
                tool,
                globals_by_var,
            )

    # Write results to CSV in output_dir
    now = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, f"{tool}_ratio_{now}.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["program", "r"])
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    print(f"Results written to {out_csv}")

    # Collect times
    times = [
        {
            "program": p,
            "pre_s": "",
            "step_s": "",
            "narrow_or_widen_s": "",
            "post_s": "",
            "total_s": "",
        }
        for p in programs
    ]
    for program in programs:
        program_result_dir = os.path.join(result_dir, program)
        if not os.path.isdir(program_result_dir):
            continue
        log_dirs = [d for d in os.listdir(program_result_dir) if d.startswith("expr_")]
        if not log_dirs:
            continue
        log_dirs.sort()
        expr_dir = os.path.join(program_result_dir, log_dirs[-1])
        stats_csvs = [
            f
            for f in os.listdir(expr_dir)
            if f.startswith("stats") and f.endswith(".csv")
        ]
        if not stats_csvs:
            continue
        stats_csv = os.path.join(expr_dir, stats_csvs[0])
        try:
            df_stats = pd.read_csv(stats_csv)
            time_cols = ["pre_s", "step_s", "narrow_or_widen_s", "post_s", "total_s"]
            for col in time_cols:
                if col in df_stats.columns:
                    sum_val = df_stats[col].sum()
                    for i, t in enumerate(times):
                        if t["program"] == program:
                            times[i][col] = sum_val
                            break
        except Exception as e:
            print(f"[ERROR] Failed to read stats CSV {stats_csv}: {e}")
    # Write times to CSV
    time_csv = os.path.join(output_dir, f"{tool}_time_{now}.csv")
    with open(time_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "program",
                "pre_s",
                "step_s",
                "narrow_or_widen_s",
                "post_s",
                "total_s",
            ],
        )
        writer.writeheader()
        for row in times:
            writer.writerow(row)
    print(f"Times written to {time_csv}")
    # For polyabs: compute control points and total boxes
    if tool == "polyabs":
        boxes = [
            {"program": p, "control_points": "", "total_boxes": ""} for p in programs
        ]
        for program in programs:
            program_result_dir = os.path.join(result_dir, program)
            if not os.path.isdir(program_result_dir):
                continue
            log_dirs = [
                d for d in os.listdir(program_result_dir) if d.startswith("expr_")
            ]
            if not log_dirs:
                continue
            log_dirs.sort()
            expr_dir = os.path.join(program_result_dir, log_dirs[-1])
            # Sum avg_boxes from stats CSV
            stats_csvs = [
                f
                for f in os.listdir(expr_dir)
                if f.startswith("stats") and f.endswith(".csv")
            ]
            sum_avg = None
            if stats_csvs:
                stats_csv = os.path.join(expr_dir, stats_csvs[0])
                try:
                    df_stats = pd.read_csv(stats_csv)
                    if "avg_boxes" in df_stats.columns:
                        sum_avg = df_stats["avg_boxes"].sum()
                except Exception as e:
                    print(
                        f"[ERROR] Failed to read stats CSV for boxes {stats_csv}: {e}"
                    )
            # Count unique node_id in phase1_states.csv
            control_points = None
            phase1_path = os.path.join(expr_dir, "phase1_states.csv")
            if os.path.isfile(phase1_path):
                try:
                    df_phase1 = pd.read_csv(phase1_path)
                    if "node_id" in df_phase1.columns:
                        control_points = df_phase1["node_id"].nunique()
                    else:
                        # if header not present, assume first column is node_id
                        control_points = df_phase1.iloc[:, 0].nunique()
                except Exception as e:
                    print(
                        f"[ERROR] Failed to read phase1_states CSV {phase1_path}: {e}"
                    )
            # Fill boxes entry
            for i, b in enumerate(boxes):
                if b["program"] == program:
                    b["control_points"] = (
                        control_points if control_points is not None else ""
                    )
                    if (sum_avg is not None) and (control_points is not None):
                        try:
                            b["total_boxes"] = float(sum_avg) * int(control_points)
                        except Exception:
                            b["total_boxes"] = ""
                    else:
                        b["total_boxes"] = ""
                    break
        boxes_csv = os.path.join(output_dir, f"{tool}_boxes_{now}.csv")
        with open(boxes_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["program", "control_points", "total_boxes"]
            )
            writer.writeheader()
            for row in boxes:
                writer.writerow(row)
        print(f"Boxes written to {boxes_csv}")
        # Compute phase1, phase2 and overall time sums per program
        phase_rows = [
            {"program": p, "phase1_s": "", "phase2_s": "", "total_s": ""}
            for p in programs
        ]
        for program in programs:
            program_result_dir = os.path.join(result_dir, program)
            if not os.path.isdir(program_result_dir):
                continue
            log_dirs = [
                d for d in os.listdir(program_result_dir) if d.startswith("expr_")
            ]
            if not log_dirs:
                continue
            log_dirs.sort()
            expr_dir = os.path.join(program_result_dir, log_dirs[-1])
            stats_csvs = [
                f
                for f in os.listdir(expr_dir)
                if f.startswith("stats") and f.endswith(".csv")
            ]
            if not stats_csvs:
                continue
            stats_csv = os.path.join(expr_dir, stats_csvs[0])
            try:
                df_stats = pd.read_csv(stats_csv)
                # phase1: rows where phase == 'phase1'
                phase1_sum = 0.0
                phase2_sum = 0.0
                total_sum = 0.0
                if "total_s" in df_stats.columns and "phase" in df_stats.columns:
                    phase1_sum = df_stats.loc[
                        df_stats["phase"] == "phase1", "total_s"
                    ].sum()
                    phase2_sum = df_stats.loc[
                        df_stats["phase"].isin(
                            ["narrowing_skip_else", "narrowing_include_else"]
                        ),
                        "total_s",
                    ].sum()
                    total_sum = df_stats["total_s"].sum()
                for i, r in enumerate(phase_rows):
                    if r["program"] == program:
                        phase_rows[i]["phase1_s"] = phase1_sum
                        phase_rows[i]["phase2_s"] = phase2_sum
                        phase_rows[i]["total_s"] = total_sum
                        break
            except Exception as e:
                print(f"[ERROR] Failed to compute phase sums from {stats_csv}: {e}")
        phase_csv = os.path.join(output_dir, f"{tool}_phase_times_{now}.csv")
        with open(phase_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["program", "phase1_s", "phase2_s", "total_s"]
            )
            writer.writeheader()
            for row in phase_rows:
                writer.writerow(row)
        print(f"Phase times written to {phase_csv}")


def run_astree(benchmark_dir, result_dir, output_dir, tool):

    print(f"[INFO] Astree: benchmark_dir={benchmark_dir}, result_dir={result_dir}")
    # List all programs in benchmark_dir (subdirs)
    programs = _sort_programs(
        [
            d
            for d in os.listdir(benchmark_dir)
            if os.path.isdir(os.path.join(benchmark_dir, d))
        ]
    )
    print(f"[INFO] Programs in benchmark_dir ({benchmark_dir}): {programs}")
    # For each program, parse the log in expr_ dir
    results = [{"program": p, "r": ""} for p in programs]
    times = [{"program": p, "time": ""} for p in programs]
    for program in programs:
        print(f"[INFO] Processing program: {program}")
        # Find program file (e.g., freire1-0.txt)
        program_dir = os.path.join(benchmark_dir, program)
        txt_files = [f for f in os.listdir(program_dir) if f.endswith(".txt")]
        if not txt_files:
            print(f"[WARN] No .txt file found for program {program}")
            continue
        program_txt = os.path.join(program_dir, txt_files[0])
        try:
            ast, program_cfg, varlist, globals_by_var, init_stmt = main.parse_program(
                program_txt
            )
        except Exception as e:
            print(f"[ERROR] Failed to parse program file {program_txt}: {e}")
            continue

        # Find the assertion node in the AST
        assertion_node = None
        for node in ast:
            if isinstance(node, AssertStmt):
                assertion_node = node
        if assertion_node is None:
            print(f"[WARN] No AssertStmt found in AST for {program}")
            continue
        assertion_condition = assertion_node.condition
        if isinstance(assertion_condition, PowersetNode):
            assertion_powerset = assertion_condition
        else:
            print(f"[WARN] Assertion is not a PowersetNode for {program}")
            continue
        assertion_ps = PowerSetBoundedBoxDomain(
            assertion_powerset, var_names=varlist, globals_by_var=globals_by_var
        )

        # Find the expr dir for this program
        program_result_dir = os.path.join(result_dir, program)
        if not os.path.isdir(program_result_dir):
            print(f"[WARN] No result dir for program {program} in {result_dir}")
            continue
        expr_dirs = [d for d in os.listdir(program_result_dir) if d.startswith("expr_")]
        if not expr_dirs:
            print(
                f"[WARN] No expr dirs found for program {program} in {program_result_dir}"
            )
            continue
        expr_dirs.sort()
        expr_dir = os.path.join(program_result_dir, expr_dirs[-1])
        log_files = [f for f in os.listdir(expr_dir) if f.endswith(".log")]
        if not log_files:
            print(f"[WARN] No log file found in {expr_dir}")
            continue
        log_file = os.path.join(expr_dir, log_files[0])
        rows = parse_log(log_file)
        if not rows:
            print(f"[WARN] No data parsed from {log_file}")
            continue
        # Group by variable
        var_intervals = {}
        for row in rows:
            var = row["variable"]
            if var not in var_intervals:
                var_intervals[var] = []
            var_intervals[var].append((row["lower"], row["upper"]))
        # If any variable has no intervals, skip
        if any(len(bounds) == 0 for bounds in var_intervals.values()):
            print(f"[WARN] Missing bounds for some variables in {program}")
            continue
        # Compute the product of intervals to form boxes
        interval_lists = [var_intervals[v] for v in varlist]
        boxes = [list(box) for box in itertools.product(*interval_lists)]
        if not boxes:
            print(f"[WARN] No boxes formed for {program}")
            continue
        fixed_point_ps = PowerSetBoundedBoxDomain(
            boxes, var_names=varlist, globals_by_var=globals_by_var
        )
        try:
            r = assertion_ps.find_minimum_expansion_ratio_covering_fixed_point(
                assertion_ps, fixed_point_ps
            )
        except Exception as e:
            print(f"[ERROR] Failed to compute r for {program}: {e}")
            continue
        print(f"[INFO] Program: {program}, r: {r}")
        for i, res in enumerate(results):
            if res["program"] == program:
                results[i]["r"] = r
                break

        # Plot if <= 3 variables
        if len(varlist) <= 3:
            plot_boxes(
                varlist,
                assertion_ps,
                fixed_point_ps,
                output_dir,
                program,
                tool,
                globals_by_var,
            )

    # Write results to CSV in output_dir
    now = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, f"{tool}_ratio_{now}.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["program", "r"])
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    print(f"Results written to {out_csv}")

    # Collect times
    # times already initialized
    for program in programs:
        program_result_dir = os.path.join(result_dir, program)
        if not os.path.isdir(program_result_dir):
            continue
        expr_dirs = [d for d in os.listdir(program_result_dir) if d.startswith("expr_")]
        if not expr_dirs:
            continue
        expr_dirs.sort()
        expr_dir = os.path.join(program_result_dir, expr_dirs[-1])
        stats_csvs = [
            f
            for f in os.listdir(expr_dir)
            if f.startswith("stats") and f.endswith(".csv")
        ]
        if not stats_csvs:
            continue
        stats_csv = os.path.join(expr_dir, stats_csvs[0])
        try:
            df_stats = pd.read_csv(stats_csv)
            total_time = df_stats["total_s"].iloc[0]
            for i, t in enumerate(times):
                if t["program"] == program:
                    times[i]["time"] = total_time
                    break
        except Exception as e:
            print(f"[ERROR] Failed to read stats CSV {stats_csv}: {e}")
    # Write times to CSV
    time_csv = os.path.join(output_dir, f"{tool}_time_{now}.csv")
    with open(time_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["program", "time"])
        writer.writeheader()
        for row in times:
            writer.writerow(row)
    print(f"Times written to {time_csv}")


def run_mopsa(benchmark_dir, result_dir, output_dir, tool):

    print(f"[INFO] MOPSA: benchmark_dir={benchmark_dir}, result_dir={result_dir}")
    # List all programs in benchmark_dir (subdirs)
    programs = _sort_programs(
        [
            d
            for d in os.listdir(benchmark_dir)
            if os.path.isdir(os.path.join(benchmark_dir, d))
        ]
    )
    print(f"[INFO] Programs in benchmark_dir ({benchmark_dir}): {programs}")
    # For each program, read the MOPSA CSV in expr_ dir
    results = [{"program": p, "r": ""} for p in programs]
    times = [{"program": p, "time": ""} for p in programs]
    for program in programs:
        print(f"[INFO] Processing program: {program}")
        # Find program file (e.g., freire1-0.txt)
        program_dir = os.path.join(benchmark_dir, program)
        txt_files = [f for f in os.listdir(program_dir) if f.endswith(".txt")]
        if not txt_files:
            print(f"[WARN] No .txt file found for program {program}")
            continue
        program_txt = os.path.join(program_dir, txt_files[0])
        try:
            ast, program_cfg, varlist, globals_by_var, init_stmt = main.parse_program(
                program_txt
            )
        except Exception as e:
            print(f"[ERROR] Failed to parse program file {program_txt}: {e}")
            continue

        # Find the assertion node in the AST
        assertion_node = None
        for node in ast:
            if isinstance(node, AssertStmt):
                assertion_node = node
        if assertion_node is None:
            print(f"[WARN] No AssertStmt found in AST for {program}")
            continue
        assertion_condition = assertion_node.condition
        if isinstance(assertion_condition, PowersetNode):
            assertion_powerset = assertion_condition
        else:
            print(f"[WARN] Assertion is not a PowersetNode for {program}")
            continue
        assertion_ps = PowerSetBoundedBoxDomain(
            assertion_powerset, var_names=varlist, globals_by_var=globals_by_var
        )

        # Find the expr dir for this program
        program_result_dir = os.path.join(result_dir, program)
        if not os.path.isdir(program_result_dir):
            print(f"[WARN] No result dir for program {program} in {result_dir}")
            continue
        expr_dirs = [d for d in os.listdir(program_result_dir) if d.startswith("expr_")]
        if not expr_dirs:
            print(
                f"[WARN] No expr dirs found for program {program} in {program_result_dir}"
            )
            continue
        expr_dirs.sort()
        expr_dir = os.path.join(program_result_dir, expr_dirs[-1])
        csv_files = [
            f
            for f in os.listdir(expr_dir)
            if f.endswith(".csv") and not f.startswith("stats")
        ]
        if not csv_files:
            print(f"[WARN] No CSV file found in {expr_dir}")
            continue
        csv_file = os.path.join(expr_dir, csv_files[0])
        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            print(f"[ERROR] Failed to read CSV {csv_file}: {e}")
            continue
        # Filter for this program? The CSV has program column, but in this case it's 'experiments'
        # But variables are there
        var_intervals = {}
        for _, row in df.iterrows():
            var = row["variable"]
            lower = row["lower"]
            upper = row["upper"]
            if var not in var_intervals:
                var_intervals[var] = []
            var_intervals[var].append((lower, upper))
        # If any variable has no intervals, skip
        if any(len(bounds) == 0 for bounds in var_intervals.values()):
            print(f"[WARN] Missing bounds for some variables in {program}")
            continue
        # Compute the product of intervals to form boxes
        interval_lists = [var_intervals[v] for v in varlist]
        boxes = [list(box) for box in itertools.product(*interval_lists)]
        if not boxes:
            print(f"[WARN] No boxes formed for {program}")
            continue
        fixed_point_ps = PowerSetBoundedBoxDomain(
            boxes, var_names=varlist, globals_by_var=globals_by_var
        )
        try:
            r = assertion_ps.find_minimum_expansion_ratio_covering_fixed_point(
                assertion_ps, fixed_point_ps
            )
        except Exception as e:
            print(f"[ERROR] Failed to compute r for {program}: {e}")
            continue
        print(f"[INFO] Program: {program}, r: {r}")
        for i, res in enumerate(results):
            if res["program"] == program:
                results[i]["r"] = r
                break

        # Plot if <= 3 variables
        if len(varlist) <= 3:
            plot_boxes(
                varlist,
                assertion_ps,
                fixed_point_ps,
                output_dir,
                program,
                tool,
                globals_by_var,
            )

    # Write results to CSV in output_dir
    now = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, f"{tool}_ratio_{now}.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["program", "r"])
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    print(f"Results written to {out_csv}")

    # Collect times
    # times already initialized
    for program in programs:
        program_result_dir = os.path.join(result_dir, program)
        if not os.path.isdir(program_result_dir):
            continue
        expr_dirs = [d for d in os.listdir(program_result_dir) if d.startswith("expr_")]
        if not expr_dirs:
            continue
        expr_dirs.sort()
        expr_dir = os.path.join(program_result_dir, expr_dirs[-1])
        stats_csvs = [
            f
            for f in os.listdir(expr_dir)
            if f.startswith("stats") and f.endswith(".csv")
        ]
        if not stats_csvs:
            continue
        stats_csv = os.path.join(expr_dir, stats_csvs[0])
        try:
            df_stats = pd.read_csv(stats_csv)
            total_time = df_stats["total_s"].iloc[0]
            for i, t in enumerate(times):
                if t["program"] == program:
                    times[i]["time"] = total_time
                    break
        except Exception as e:
            print(f"[ERROR] Failed to read stats CSV {stats_csv}: {e}")
    # Write times to CSV
    time_csv = os.path.join(output_dir, f"{tool}_time_{now}.csv")
    with open(time_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["program", "time"])
        writer.writeheader()
        for row in times:
            writer.writerow(row)
    print(f"Times written to {time_csv}")


def run_frama_c(benchmark_dir, result_dir, output_dir, tool):
    print(f"[INFO] Frama-C: benchmark_dir={benchmark_dir}, result_dir={result_dir}")
    programs = _sort_programs(
        [
            d
            for d in os.listdir(benchmark_dir)
            if os.path.isdir(os.path.join(benchmark_dir, d))
        ]
    )
    print(f"[INFO] Programs in benchmark_dir ({benchmark_dir}): {programs}")
    results = [{"program": p, "r": ""} for p in programs]
    times = [{"program": p, "time": ""} for p in programs]
    for program in programs:
        print(f"[INFO] Processing program: {program}")
        program_dir = os.path.join(benchmark_dir, program)
        txt_files = [f for f in os.listdir(program_dir) if f.endswith(".txt")]
        if not txt_files:
            print(f"[WARN] No .txt file found for program {program}")
            continue
        program_txt = os.path.join(program_dir, txt_files[0])
        try:
            ast, program_cfg, varlist, globals_by_var, init_stmt = main.parse_program(
                program_txt
            )
        except Exception as e:
            print(f"[ERROR] Failed to parse program file {program_txt}: {e}")
            continue

        assertion_node = None
        for node in ast:
            if isinstance(node, AssertStmt):
                assertion_node = node
        if assertion_node is None:
            print(f"[WARN] No AssertStmt found in AST for {program}")
            continue
        assertion_condition = assertion_node.condition
        if isinstance(assertion_condition, PowersetNode):
            assertion_powerset = assertion_condition
        else:
            print(f"[WARN] Assertion is not a PowersetNode for {program}")
            continue
        assertion_ps = PowerSetBoundedBoxDomain(
            assertion_powerset, var_names=varlist, globals_by_var=globals_by_var
        )

        program_result_dir = os.path.join(result_dir, program)
        if not os.path.isdir(program_result_dir):
            print(f"[WARN] No result dir for program {program} in {result_dir}")
            continue
        expr_dirs = [d for d in os.listdir(program_result_dir) if d.startswith("expr_")]
        if not expr_dirs:
            print(
                f"[WARN] No expr dirs found for program {program} in {program_result_dir}"
            )
            continue
        expr_dirs.sort()
        expr_dir = os.path.join(program_result_dir, expr_dirs[-1])
        csv_files = [
            f
            for f in os.listdir(expr_dir)
            if f.endswith(".csv") and not f.startswith("stats")
        ]
        if not csv_files:
            print(f"[WARN] No CSV file found in {expr_dir}")
            continue
        csv_file = os.path.join(expr_dir, csv_files[0])
        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            print(f"[ERROR] Failed to read CSV {csv_file}: {e}")
            continue

        # Reconstruct boxes: group by split_index when present, else Cartesian product
        if "split_index" in df.columns:
            boxes = []
            for split_id, group in df.groupby("split_index", sort=True):
                box_row = {
                    row["variable"]: (row["lower"], row["upper"])
                    for _, row in group.iterrows()
                }
                if not all(v in box_row for v in varlist):
                    print(
                        f"[WARN] split_index={split_id} missing variables for {program}, skipping box"
                    )
                    continue
                boxes.append([box_row[v] for v in varlist])
        else:
            var_intervals: dict = {}
            for _, row in df.iterrows():
                var = row["variable"]
                if var not in var_intervals:
                    var_intervals[var] = []
                var_intervals[var].append((row["lower"], row["upper"]))
            if any(len(bounds) == 0 for bounds in var_intervals.values()):
                print(f"[WARN] Missing bounds for some variables in {program}")
                continue
            interval_lists = [var_intervals[v] for v in varlist]
            boxes = [list(box) for box in itertools.product(*interval_lists)]

        if not boxes:
            print(f"[WARN] No boxes formed for {program}")
            continue
        fixed_point_ps = PowerSetBoundedBoxDomain(
            boxes, var_names=varlist, globals_by_var=globals_by_var
        )
        try:
            r = assertion_ps.find_minimum_expansion_ratio_covering_fixed_point(
                assertion_ps, fixed_point_ps
            )
        except Exception as e:
            print(f"[ERROR] Failed to compute r for {program}: {e}")
            continue
        print(f"[INFO] Program: {program}, r: {r}")
        for i, res in enumerate(results):
            if res["program"] == program:
                results[i]["r"] = r
                break

        if len(varlist) <= 3:
            plot_boxes(
                varlist,
                assertion_ps,
                fixed_point_ps,
                output_dir,
                program,
                tool,
                globals_by_var,
            )

    now = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, f"{tool}_ratio_{now}.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["program", "r"])
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    print(f"Results written to {out_csv}")

    for program in programs:
        program_result_dir = os.path.join(result_dir, program)
        if not os.path.isdir(program_result_dir):
            continue
        expr_dirs = [d for d in os.listdir(program_result_dir) if d.startswith("expr_")]
        if not expr_dirs:
            continue
        expr_dirs.sort()
        expr_dir = os.path.join(program_result_dir, expr_dirs[-1])
        stats_csvs = [
            f
            for f in os.listdir(expr_dir)
            if f.startswith("stats") and f.endswith(".csv")
        ]
        if not stats_csvs:
            continue
        stats_csv = os.path.join(expr_dir, stats_csvs[0])
        try:
            df_stats = pd.read_csv(stats_csv)
            total_time = df_stats["total_s"].iloc[0]
            for i, t in enumerate(times):
                if t["program"] == program:
                    times[i]["time"] = total_time
                    break
        except Exception as e:
            print(f"[ERROR] Failed to read stats CSV {stats_csv}: {e}")
    time_csv = os.path.join(output_dir, f"{tool}_time_{now}.csv")
    with open(time_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["program", "time"])
        writer.writeheader()
        for row in times:
            writer.writerow(row)
    print(f"Times written to {time_csv}")


def main_entry():
    global args
    args = parse_args()
    tools = args.tools
    benchmark_dir = args.benchmark_dir
    root_result_dir = args.result_dir
    base_output_dir = args.output_dir

    now = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    output_dir = os.path.join(base_output_dir, f"output_{now}")
    os.makedirs(output_dir, exist_ok=True)

    for tool in tools:
        if tool == "polyabs":
            if args.polyabs_session_dir:
                tool_result_dir = args.polyabs_session_dir
                print(f"[INFO] Using --polyabs-session-dir directly: {tool_result_dir}")
            elif root_result_dir:
                tool_result_dir = os.path.join(root_result_dir, "polyabs")
            else:
                raise ValueError(
                    "For the polyabs tool you must provide either -r/--result_dir "
                    "or --polyabs-session-dir."
                )
            run_ours(benchmark_dir, tool_result_dir, output_dir, tool)
        elif tool == "astree":
            if not root_result_dir:
                raise ValueError("astree tool requires -r/--result_dir.")
            tool_result_dir = os.path.join(root_result_dir, "astree")
            run_astree(benchmark_dir, tool_result_dir, output_dir, tool)
        elif tool == "MOPSA":
            if not root_result_dir:
                raise ValueError("MOPSA tool requires -r/--result_dir.")
            tool_result_dir = os.path.join(root_result_dir, "mopsa")
            run_mopsa(benchmark_dir, tool_result_dir, output_dir, tool)
        elif tool == "frama_c":
            if not root_result_dir:
                raise ValueError("frama_c tool requires -r/--result_dir.")
            tool_result_dir = os.path.join(root_result_dir, "frama_c")
            run_frama_c(benchmark_dir, tool_result_dir, output_dir, tool)
        else:
            raise ValueError(f"Unknown tool: {tool}")


if __name__ == "__main__":
    main_entry()
