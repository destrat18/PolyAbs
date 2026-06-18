import argparse
import glob
import logging
import os

import pandas as pd

OUTPUT_DIR = "/workspace/experiments/final/output_2026_04_02__09_47_00"
PAPER_MATERIALS_DIR = "/workspace/paper"

logger = logging.getLogger(__name__)

"""
Create comparison and time LaTeX tables.

Usage: python3 table.py [-o PAPER_DIR] [-r RESULTS_DIR]

This script reads result CSVs from `RESULTS_DIR` (default: OUTPUT_DIR) and
writes two files into `PAPER_DIR`: `comparison_table.tex` and
`comparison_table_time.tex`.
"""


def fmt_num(v):
    s = "{:.2f}".format(v).rstrip("0").rstrip(".")
    return s


def fmt_ratio_csv(v):
    """Format a ratio value for CSV output (human-readable, no LaTeX)."""
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    try:
        vf = float(v)
    except Exception:
        return str(v)
    if vf == 0.0:
        return "checkmark"
    if vf == -1.0:
        return "inf"
    s = "{:.2f}".format(vf).rstrip("0").rstrip(".")
    return s


def fmt_time_csv(v):
    """Format a time/boxes value for CSV output."""
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    try:
        vf = float(v)
    except Exception:
        return str(v)
    if vf == -1:
        return "inf"
    s = "{:.2f}".format(vf).rstrip("0").rstrip(".")
    return s


ALL_TOOLS = ["astree", "polyabs", "mopsa", "frama_c"]
ALL_PROGRAMS = [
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


def main(
    paper_dir,
    results_dir=None,
    write_csv=True,
    tools=None,
    programs=None,
    drop_empty=False,
):
    tools = tools or ALL_TOOLS
    # Preserve canonical ordering regardless of input order
    tools = [t for t in ALL_TOOLS if t in tools]
    # Read ratio CSVs
    results_dir = results_dir or OUTPUT_DIR
    csv_files = glob.glob(os.path.join(results_dir, "*_ratio_*.csv"))
    dfs = []
    for csv_file in csv_files:
        filename = os.path.basename(csv_file).lower()
        if "polyabs" in filename:
            tool = "polyabs"
        elif "mopsa" in filename:
            tool = "mopsa"
        elif "astree" in filename:
            tool = "astree"
        elif "frama_c" in filename:
            tool = "frama_c"
        else:
            continue
        df_tool = pd.read_csv(csv_file)
        df_tool["tool"] = tool
        dfs.append(df_tool)
    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    # Drop rows with NaN in 'r' column
    if not df.empty:
        df = df.dropna(subset=["r"])

    # ── Ratio comparison table ────────────────────────────────────────────────
    target_programs_ordered = [
        p for p in ALL_PROGRAMS if programs is None or p in programs
    ]

    if drop_empty and not df.empty:
        df_pivot_check = df.pivot_table(
            index="program", columns="tool", values="r", aggfunc="first"
        )

        def _has_data(prog):
            if prog not in df_pivot_check.index:
                return False
            return any(
                not pd.isna(df_pivot_check.loc[prog].get(t, float("nan")))
                for t in tools
                if t in df_pivot_check.columns
            )

        target_programs_ordered = [p for p in target_programs_ordered if _has_data(p)]

    def fmt_ratio(v):
        """Format a ratio value for the comparison table (no bolding here)."""
        if v is None:
            return "--"
        try:
            if pd.isna(v):
                return "--"
        except Exception:
            pass
        try:
            vf = float(v)
        except Exception:
            return str(v)
        if vf == 0.0:
            return r"\checkmark"
        if vf == -1.0:
            return r"$\infty$"
        return fmt_num(vf)

    if not df.empty:
        df_pivot = df.pivot_table(
            index="program", columns="tool", values="r", aggfunc="first"
        )
        # Build dynamic column spec and header
        _ratio_tool_labels = {
            "astree": r"Astr\'{e}e",
            "polyabs": r"\toolname",
            "mopsa": "MOPSA",
            "frama_c": "Frama-C",
        }
        ncols = 1 + len(tools)  # program + one col per tool
        col_spec = "l" + "c" * len(tools)
        header_cols = " & ".join([_ratio_tool_labels[t] for t in tools])
        ratio_lines = [
            r"\begin{tabular}{" + col_spec + r"}",
            r"\toprule",
            r"Program & " + header_cols + r" \\",
            r"\midrule",
        ]
        for prog in target_programs_ordered:
            row = (
                df_pivot.loc[prog] if prog in df_pivot.index else pd.Series(dtype=float)
            )
            rendered = {t: fmt_ratio(row.get(t)) for t in tools}
            # Bold: best finite value wins; all tie at inf → all bold
            vals = {t: row.get(t) for t in tools}
            finite_vals = {}
            all_inf = True
            for k, vv in vals.items():
                try:
                    vvf = float(vv)
                except Exception:
                    continue
                if pd.isna(vvf):
                    continue
                if vvf != -1:
                    all_inf = False
                    finite_vals[k] = vvf
            if all_inf:
                bold_keys = set(
                    k
                    for k, vv in vals.items()
                    if vv is not None
                    and not pd.isna(float(vv) if vv is not None else float("nan"))
                )
            elif finite_vals:
                best = min(finite_vals.values())
                bold_keys = {k for k, vvf in finite_vals.items() if vvf == best}
            else:
                bold_keys = set()

            def maybe_bold(r, key):
                return r"\textbf{" + r + "}" if key in bold_keys else r

            cols = " & ".join(maybe_bold(rendered[t], t) for t in tools)
            prog_tex = str(prog).replace("_", "\\_")
            ratio_lines.append(f"{prog_tex} & {cols} \\\\")
        ratio_lines.extend([r"\bottomrule", r"\end{tabular}"])
        out_path_ratio = os.path.join(paper_dir, "comparison_table.tex")
        os.makedirs(os.path.dirname(out_path_ratio) or ".", exist_ok=True)
        with open(out_path_ratio, "w", encoding="utf-8") as f:
            f.write("\n".join(ratio_lines))
        logger.info(f"Wrote ratio LaTeX table to {out_path_ratio}")

        if write_csv:
            import csv as _csv

            out_path_ratio_csv = os.path.join(paper_dir, "comparison_table.csv")
            with open(out_path_ratio_csv, "w", newline="", encoding="utf-8") as f:
                writer = _csv.writer(f)
                writer.writerow(["program"] + tools)
                for prog in target_programs_ordered:
                    row = (
                        df_pivot.loc[prog]
                        if prog in df_pivot.index
                        else pd.Series(dtype=float)
                    )
                    writer.writerow([prog] + [fmt_ratio_csv(row.get(t)) for t in tools])
            logger.info(f"Wrote ratio CSV table to {out_path_ratio_csv}")

    # Get programs from ratio data (for filtering time table)
    programs_from_ratios = set(df["program"].unique()) if not df.empty else set()
    time_csv_files = glob.glob(os.path.join(results_dir, "*_time_*.csv"))
    time_csv_files += glob.glob(os.path.join(results_dir, "*_phase_times_*.csv"))
    time_csv_files += glob.glob(os.path.join(results_dir, "*_boxes_*.csv"))

    astree_times = {}
    mopsa_times = {}
    frama_c_times = {}
    poly_phase1 = {}
    poly_phase2 = {}
    poly_total = {}
    poly_boxes = {}

    for tfile in time_csv_files:
        filename = os.path.basename(tfile).lower()
        if "polyabs" in filename:
            tool = "polyabs"
        elif "mopsa" in filename:
            tool = "mopsa"
        elif "astree" in filename:
            tool = "astree"
        elif "frama_c" in filename:
            tool = "frama_c"
        else:
            continue
        try:
            dft = pd.read_csv(tfile)
        except Exception:
            continue
        # Astree/MOPSA: expect a total/time column (named 'time' or 'total_s')
        if tool == "astree":
            if "total_s" in dft.columns:
                s = dft.set_index("program")["total_s"].to_dict()
            elif "time" in dft.columns:
                s = dft.set_index("program")["time"].to_dict()
            else:
                s = {}
            for k, v in s.items():
                try:
                    astree_times[k] = float(v)
                except Exception:
                    astree_times[k] = v
        elif tool == "mopsa":
            if "total_s" in dft.columns:
                s = dft.set_index("program")["total_s"].to_dict()
            elif "time" in dft.columns:
                s = dft.set_index("program")["time"].to_dict()
            else:
                s = {}
            for k, v in s.items():
                try:
                    mopsa_times[k] = float(v)
                except Exception:
                    mopsa_times[k] = v
        elif tool == "frama_c":
            if "total_s" in dft.columns:
                s = dft.set_index("program")["total_s"].to_dict()
            elif "time" in dft.columns:
                s = dft.set_index("program")["time"].to_dict()
            else:
                s = {}
            for k, v in s.items():
                try:
                    frama_c_times[k] = float(v)
                except Exception:
                    frama_c_times[k] = v
        else:  # polyabs
            if "phase_times" in filename or set(
                ["phase1_s", "phase2_s", "total_s"]
            ).issubset(set(dft.columns)):
                for _, r in dft.iterrows():
                    prog = r.get("program")
                    if prog is None:
                        continue
                    try:
                        poly_phase1[prog] = float(r.get("phase1_s", float("nan")))
                    except Exception:
                        poly_phase1[prog] = r.get("phase1_s")
                    try:
                        poly_phase2[prog] = float(r.get("phase2_s", float("nan")))
                    except Exception:
                        poly_phase2[prog] = r.get("phase2_s")
                    try:
                        poly_total[prog] = float(r.get("total_s", float("nan")))
                    except Exception:
                        poly_total[prog] = r.get("total_s")
            # boxes file
            if "_boxes_" in filename or "boxes" in filename:
                # expected columns: program, total_boxes
                for _, r in dft.iterrows():
                    prog = r.get("program")
                    if prog is None:
                        continue
                    try:
                        poly_boxes[prog] = float(r.get("total_boxes", float("nan")))
                    except Exception:
                        poly_boxes[prog] = r.get("total_boxes")

    # Build LaTeX table with PolyAbs subcolumns: Phase1, Phase2, Total, #Boxes
    # Dynamic column spec: polyabs expands to 4 sub-columns, others get 1
    _time_ncols = sum(4 if t == "polyabs" else 1 for t in tools)
    col_spec = "l" + "c" * _time_ncols

    top_headers = []
    sub_headers = []
    for t in tools:
        if t == "astree":
            top_headers.append(r"\multicolumn{1}{c}{Astr\'{e}e}")
            sub_headers.append(r"\multicolumn{1}{c}{(s)}")
        elif t == "polyabs":
            top_headers.append(r"\multicolumn{4}{c}{\toolname}")
            sub_headers += [
                r"\multicolumn{1}{c}{Phase1}",
                r"\multicolumn{1}{c}{Phase2}",
                r"\multicolumn{1}{c}{Total}",
                r"\multicolumn{1}{c}{\#Boxes}",
            ]
        elif t == "mopsa":
            top_headers.append(r"\multicolumn{1}{c}{MOPSA}")
            sub_headers.append(r"\multicolumn{1}{c}{(s)}")
        elif t == "frama_c":
            top_headers.append(r"\multicolumn{1}{c}{Frama-C}")
            sub_headers.append(r"\multicolumn{1}{c}{(s)}")

    lines = [
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{" + col_spec + r"}",
        r"\toprule",
        r"Program & " + " & ".join(top_headers) + r" \\",
        r" & " + " & ".join(sub_headers) + r" \\",
        r"\midrule",
    ]

    # Use the same ordered program list as the ratio table
    programs = list(target_programs_ordered)

    def fmt_time(v):
        """Format a time value: plain number, -- for missing, $\\infty$ for -1."""
        if v is None:
            return "--"
        try:
            if pd.isna(v):
                return "--"
        except Exception:
            pass
        try:
            vf = float(v)
        except Exception:
            return str(v)
        if vf == -1:
            return r"$\infty$"
        return fmt_num(vf)

    def fmt_boxes(v):
        """Format box count as an integer."""
        if v is None:
            return "--"
        try:
            if pd.isna(v):
                return "--"
        except Exception:
            pass
        try:
            return str(int(round(float(v))))
        except Exception:
            return str(v)

    for prog in programs:
        prog_tex = str(prog).replace("_", "\\_")
        cols = []
        for t in tools:
            if t == "astree":
                cols.append(fmt_time(astree_times.get(prog)))
            elif t == "polyabs":
                cols += [
                    fmt_time(poly_phase1.get(prog)),
                    fmt_time(poly_phase2.get(prog)),
                    fmt_time(poly_total.get(prog)),
                    fmt_boxes(poly_boxes.get(prog)),
                ]
            elif t == "mopsa":
                cols.append(fmt_time(mopsa_times.get(prog)))
            elif t == "frama_c":
                cols.append(fmt_time(frama_c_times.get(prog)))
        lines.append(prog_tex + " & " + " & ".join(cols) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    out_path_time = os.path.join(paper_dir, "comparison_table_time.tex")
    os.makedirs(os.path.dirname(out_path_time) or ".", exist_ok=True)
    with open(out_path_time, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Wrote time LaTeX table to {out_path_time}")

    if write_csv:
        import csv as _csv

        def _bx(v):
            if v is None:
                return ""
            try:
                if pd.isna(v):
                    return ""
            except Exception:
                pass
            if v == -1 or v == -1.0:
                return "inf"
            try:
                return str(int(round(float(v))))
            except Exception:
                return str(v)

        # Build CSV column names matching the tools selection
        csv_cols = ["program"]
        for t in tools:
            if t == "astree":
                csv_cols.append("astree_s")
            elif t == "polyabs":
                csv_cols += [
                    "polyabs_phase1_s",
                    "polyabs_phase2_s",
                    "polyabs_total_s",
                    "polyabs_boxes",
                ]
            elif t == "mopsa":
                csv_cols.append("mopsa_s")
            elif t == "frama_c":
                csv_cols.append("frama_c_s")

        out_path_time_csv = os.path.join(paper_dir, "comparison_table_time.csv")
        with open(out_path_time_csv, "w", newline="", encoding="utf-8") as f:
            writer = _csv.writer(f)
            writer.writerow(csv_cols)
            for prog in programs:
                row = [prog]
                for t in tools:
                    if t == "astree":
                        row.append(fmt_time_csv(astree_times.get(prog)))
                    elif t == "polyabs":
                        row += [
                            fmt_time_csv(poly_phase1.get(prog)),
                            fmt_time_csv(poly_phase2.get(prog)),
                            fmt_time_csv(poly_total.get(prog)),
                            _bx(poly_boxes.get(prog)),
                        ]
                    elif t == "mopsa":
                        row.append(fmt_time_csv(mopsa_times.get(prog)))
                    elif t == "frama_c":
                        row.append(fmt_time_csv(frama_c_times.get(prog)))
                writer.writerow(row)
        logger.info(f"Wrote time CSV table to {out_path_time_csv}")


def parse_args():
    p = argparse.ArgumentParser(description="Generate comparison and time LaTeX tables")
    p.add_argument(
        "-o",
        "--output",
        dest="output",
        default=PAPER_MATERIALS_DIR,
        help=f"Directory to write LaTeX files (comparison_table.tex, comparison_table_time.tex). Default: {PAPER_MATERIALS_DIR}",
    )
    p.add_argument(
        "-r",
        "--results",
        dest="results",
        default=OUTPUT_DIR,
        help=f"Results directory containing CSV files. Default: {OUTPUT_DIR}",
    )
    p.add_argument(
        "--csv",
        dest="csv",
        action="store_true",
        default=True,
        help="Also write CSV versions of both tables (default: enabled).",
    )
    p.add_argument(
        "--no-csv",
        dest="csv",
        action="store_false",
        help="Suppress CSV output.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose logging output (default: quiet).",
    )
    p.add_argument(
        "--tools",
        dest="tools",
        nargs="+",
        choices=ALL_TOOLS,
        default=None,
        metavar="TOOL",
        help=(
            "Tools to include as columns. Choices: astree polyabs mopsa frama_c. "
            "Default: all tools."
        ),
    )
    p.add_argument(
        "--programs",
        dest="programs",
        nargs="+",
        default=None,
        metavar="PROG",
        help=(
            "Programs to include as rows. Default: all programs. "
            f"Available: {', '.join(ALL_PROGRAMS)}"
        ),
    )
    p.add_argument(
        "--drop-empty",
        dest="drop_empty",
        action="store_true",
        default=False,
        help="Drop rows where all selected tool columns have no data.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(message)s",
    )
    main(
        args.output,
        args.results,
        write_csv=args.csv,
        tools=args.tools,
        programs=args.programs,
        drop_empty=args.drop_empty,
    )
