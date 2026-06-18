#!/usr/bin/env python3
"""
Mopsa Wrapper Script

This script provides a command-line interface to run Mopsa analysis using mopsa-universal.
It allows customization of key parameters through command-line arguments.
"""

import argparse
import csv
import datetime
import glob
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Resolve script location so defaults work regardless of CWD.
_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT = _SCRIPT_DIR.parent  # scripts/ → project root


# --- Log parsing and CSV writing functions ---
def parse_interval(interval_str):
    interval_str = interval_str.strip()
    if "U" in interval_str:
        parts = interval_str.split("U")
        intervals = []
        for part in parts:
            part = part.strip()
            if part.startswith("[") and part.endswith("]"):
                values = part[1:-1].split(",")
                low_str = values[0].strip()
                high_str = values[1].strip()
                low = float(low_str) if low_str != "-∞" else float("-inf")
                high = float(high_str) if high_str != "+∞" else float("inf")
                intervals.append((low, high))
            elif part.startswith("{") and part.endswith("}"):
                value = float(part[1:-1].strip())
                intervals.append((value, value))
        return intervals
    elif interval_str.startswith("[") and interval_str.endswith("]"):
        parts = interval_str[1:-1].split(",")
        low_str = parts[0].strip()
        high_str = parts[1].strip()
        low = float(low_str) if low_str != "-∞" else float("-inf")
        high = float(high_str) if high_str != "+∞" else float("inf")
        return [(low, high)]
    elif interval_str.startswith("{") and interval_str.endswith("}"):
        value = float(interval_str[1:-1].strip())
        return [(value, value)]
    else:
        return [(float("-inf"), float("inf"))]


def parse_mopsa_interval_section(content):
    # Find the section with intervals
    # Look for lines like var:file:line ⇀ interval
    result = {}
    lines = content.split("\n")
    in_cur = False
    for line in lines:
        line = line.strip()
        if line.startswith("cur :"):
            in_cur = True
            continue
        if in_cur and "⇀" in line:
            # e.g., N:benchmarks/hard-0/hard-0.u:24.7-8 ⇀ [0,10],
            parts = line.split("⇀")
            if len(parts) == 2:
                var_part = parts[0].strip()
                interval_part = parts[1].strip().rstrip(",")
                # var_part like N:benchmarks/hard-0/hard-0.u:24.7-8
                var = var_part.split(":")[0]
                try:
                    intervals = parse_interval(interval_part)
                    result[var] = intervals
                except Exception as e:
                    log(
                        f"[mopsa_wrapper] Warning: Could not parse interval for {var}: '{interval_part}' - {e}"
                    )
    return result


def get_assertion_result(content):
    if "No alarm" in content:
        return "safe"
    elif "Alarm" in content:
        return "unsafe"
    else:
        return "unknown"


def get_duration(content):
    duration_match = re.search(r"Analysis time:\s*([\d.]+)s", content, re.IGNORECASE)
    if duration_match:
        return float(duration_match.group(1))
    return None


def parse_log(file_path):
    with open(file_path, "r") as f:
        content = f.read()
    var_intervals = parse_mopsa_interval_section(content)
    if not var_intervals:
        return []
    assertion_result = get_assertion_result(content)
    duration = get_duration(content)
    log_folder = os.path.basename(os.path.dirname(file_path))
    program = os.path.basename(os.path.dirname(os.path.dirname(file_path)))
    logname = os.path.basename(file_path)
    rows = []
    for var, intervals in var_intervals.items():
        for low, high in intervals:
            rows.append(
                {
                    "program": program,
                    "log_folder": log_folder,
                    "log": logname,
                    "variable": var,
                    "lower": low,
                    "upper": high,
                    "assertion_result": assertion_result,
                    "duration_seconds": duration,
                }
            )
    # Write extracted info into the log file itself
    with open(file_path, "a") as f:
        f.write(f"\n# Program: {program}\n")
        for var, intervals in var_intervals.items():
            for low, high in intervals:
                f.write(f"# {var}: [{low}, {high}]\n")
        f.write(f"# Assertion result: {assertion_result}\n")
        f.write(f"# Duration: {duration}s\n")
    return rows


def write_expr_and_stats(report_file, benchmark, timestamp, output_dir):
    """Create expr directory, copy log into it and write a stats CSV.

    Stats CSV has header:
    phase,iteration,pre_s,step_s,narrow_or_widen_s,post_s,total_s,min_boxes,max_boxes,avg_boxes

    Currently we only populate total_s from the report file Duration (if present),
    leaving other fields empty when they are not available.
    """
    bench_dir = os.path.join(output_dir, benchmark)
    expr_dir = os.path.join(bench_dir, f"expr_mopsa_{benchmark}_{timestamp}")
    os.makedirs(expr_dir, exist_ok=True)

    # Read report/log content
    try:
        with open(report_file, "r") as rf:
            content = rf.read()
    except Exception as e:
        log(f"[mopsa_wrapper] WARNING: could not read report file {report_file}: {e}")
        content = ""

    # Write the log into the expr directory with the requested format
    logname = f"log_mopsa_{benchmark}_{timestamp}.log"
    logpath = os.path.join(expr_dir, logname)
    try:
        with open(logpath, "w") as lf:
            lf.write(content)
    except Exception as e:
        log(f"[mopsa_wrapper] WARNING: could not write log file {logpath}: {e}")

    # Write the stats CSV with header and a single row (total_s if available)
    statsname = f"stats_mopsa_{benchmark}_{timestamp}.csv"
    statspath = os.path.join(expr_dir, statsname)
    duration = get_duration(content)
    total_s = f"{duration:.6f}" if duration is not None else ""
    try:
        with open(statspath, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                [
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
            )
            # Fill only total_s when detailed timings are not available
            writer.writerow(["runtime", "", "", "", "", "", total_s, "", "", ""])
    except Exception as e:
        log(f"[mopsa_wrapper] WARNING: could not write stats file {statspath}: {e}")

    log(
        f"[mopsa_wrapper] expr dir created: {expr_dir} (log: {logname}, stats: {statsname})"
    )
    # Return created paths for further use
    return expr_dir, logpath, statspath


def run_analysis(args, benchmark, report_file):
    """Run the Mopsa analysis for a specific benchmark."""

    # Find the .u file
    bench_dir = os.path.join(args.benchmark, benchmark)
    u_file = os.path.join(bench_dir, f"{benchmark}.u")
    if not os.path.exists(u_file):
        log(f"[mopsa_wrapper] ERROR: {u_file} not found")
        return False

    # Use the original .u file, no modification needed
    temp_u_file = u_file

    # Construct the command
    config_path = os.path.abspath(args.config_file)
    cmd = [
        args.mopsa_path,
        temp_u_file,
        "-config",
        config_path,
    ]

    log(f"[mopsa_wrapper] running command for {benchmark}: {' '.join(cmd)}")

    try:
        # Run the command
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())

        # Write output to report_file
        with open(report_file, "w") as f:
            f.write(result.stdout)
            if result.stderr:
                f.write("\nSTDERR:\n")
                f.write(result.stderr)

        # Mirror output to log
        if result.stdout:
            log("[mopsa_wrapper] STDOUT:")
            log(result.stdout)

        if result.stderr:
            log("[mopsa_wrapper] STDERR:")
            log(result.stderr)

        log(f"[mopsa_wrapper] exit code: {result.returncode}")

        if result.returncode == 0:
            log(
                f"[mopsa_wrapper] analysis completed successfully for {benchmark}. "
                f"Results saved to {report_file}"
            )
            return True
        else:
            log(f"[mopsa_wrapper] analysis failed for {benchmark}.")
            return False

    except FileNotFoundError:
        log(f"[mopsa_wrapper] ERROR: mopsa-universal not found at {args.mopsa_path}")
        return False
    except Exception as e:
        log(f"[mopsa_wrapper] ERROR running mopsa-universal: {e}")
        return False


# ---------------------------------------------------------------------------
# Global log helper – initialised in main() once the output dir is known.
# ---------------------------------------------------------------------------
_log_file = None
_quiet = False


def log(msg: str) -> None:
    """Print *msg* to stdout (unless quiet) and to the run log file."""
    if not _quiet:
        print(msg, flush=True)
    if _log_file is not None:
        try:
            _log_file.write(msg + "\n")
            _log_file.flush()
        except Exception:
            pass


def main():
    # ------------------------------------------------------------------
    # STEP 1 – bootstrap logging to stderr so nothing is lost before we
    # know the final output directory.  We redirect to a file in step 3.
    # ------------------------------------------------------------------
    startup_ts = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")

    # ------------------------------------------------------------------
    # STEP 2 – parse arguments
    # ------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Run Mopsa analysis with mopsa-universal"
    )

    parser.add_argument(
        "--output-dir",
        default="experiments/mopsa",
        help="Output directory for results (default: experiments/mopsa)",
    )

    parser.add_argument(
        "--report-file",
        default=None,
        help="Report file name (default: <output-dir>/all.txt or per benchmark)",
    )

    parser.add_argument(
        "--benchmark",
        "-b",
        default="benchmarks",
        help="Benchmark directory containing subdirectories for benchmarks (default: benchmarks)",
    )

    parser.add_argument(
        "-n",
        "--benchmark-name",
        dest="benchmark_name",
        default=None,
        help="Specific benchmark name to run (e.g., 'hard-0')",
    )

    parser.add_argument(
        "--mopsa-path",
        default="/opt/mopsa/bin/mopsa-universal",
        help="Path to mopsa-universal executable (default: /opt/mopsa/bin/mopsa-universal)",
    )

    parser.add_argument(
        "--config-file",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "mopsa_config.json"
        ),
        help="Path to Mopsa config file (default: mopsa_config.json next to this script)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress stdout progress output (errors still go to log file).",
    )

    args = parser.parse_args()

    global _quiet
    _quiet = args.quiet

    log(f"[mopsa_wrapper] starting – {startup_ts}")

    log(
        f"[mopsa_wrapper] args parsed – output-dir={args.output_dir} "
        f"benchmark={args.benchmark} benchmark-name={args.benchmark_name} "
        f"mopsa-path={args.mopsa_path} config-file={args.config_file}"
    )

    # ------------------------------------------------------------------
    # STEP 3 – open the persistent log file now that output_dir is known
    # ------------------------------------------------------------------
    global _log_file
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, f"mopsa_wrapper_{startup_ts}.log")
    try:
        _log_file = open(log_path, "w", encoding="utf-8")
        log(f"[mopsa_wrapper] logging to {log_path}")
    except Exception as exc:
        print(
            f"[mopsa_wrapper] WARNING: could not open log file {log_path}: {exc}",
            flush=True,
        )

    # Discover benchmarks by scanning the provided benchmarks directory
    def discover_benchmarks(benchmarks_dir):
        if not os.path.isdir(benchmarks_dir):
            log(
                f"[mopsa_wrapper] Warning: Benchmarks directory '{benchmarks_dir}' not found. Trying local 'benchmarks' directory."
            )
            benchmarks_dir = "benchmarks"
        if not os.path.isdir(benchmarks_dir):
            return []
        names = []
        for entry in sorted(os.listdir(benchmarks_dir)):
            path = os.path.join(benchmarks_dir, entry)
            if os.path.isdir(path):
                files = os.listdir(path)
                if any(f.endswith(".u") for f in files):
                    names.append(entry)
        return names

    benchmarks = discover_benchmarks(args.benchmark)
    if not benchmarks:
        log(f"[mopsa_wrapper] ERROR: no benchmarks found in '{args.benchmark}'.")
        sys.exit(1)
    log(
        f"[mopsa_wrapper] found {len(benchmarks)} benchmark(s): {', '.join(benchmarks)}"
    )

    if args.benchmark_name:
        # Run for specific benchmark name (found in the benchmarks directory)
        if args.benchmark_name not in benchmarks:
            log(
                f"[mopsa_wrapper] ERROR: benchmark '{args.benchmark_name}' not recognised. "
                f"Available: {', '.join(benchmarks)}"
            )
            sys.exit(1)

        # Generate timestamp
        timestamp = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")

        bench_dir = os.path.join(args.output_dir, args.benchmark_name)
        # Do NOT create benchmark dir or per-run log dir here. Use a report file in the main output dir
        report_file = os.path.join(
            args.output_dir, f"{args.benchmark_name}_report_{timestamp}.log"
        )

        success = run_analysis(args, args.benchmark_name, report_file)
        if success:
            log(f"[mopsa_wrapper] analysis completed for {args.benchmark_name}.")
            # Parse and append bounds to log (parse_log appends details to the report file)
            rows = parse_log(report_file)

            # Create an expr directory and write a log copy and a stats CSV
            try:
                expr_dir, logpath, statspath = write_expr_and_stats(
                    report_file, args.benchmark_name, timestamp, args.output_dir
                )
            except Exception as e:
                log(f"[mopsa_wrapper] WARNING: failed to create expr/stats files: {e}")
                expr_dir = os.path.join(args.output_dir, args.benchmark_name)

            if rows:
                csv_filename = f"mopsa_{args.benchmark_name}_{timestamp}.csv"
                try:
                    with open(
                        os.path.join(expr_dir, csv_filename), "w", newline=""
                    ) as csvfile:
                        fieldnames = [
                            "program",
                            "log_folder",
                            "log",
                            "variable",
                            "lower",
                            "upper",
                            "assertion_result",
                            "duration_seconds",
                        ]
                        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                        writer.writeheader()
                        for row in rows:
                            writer.writerow(row)
                    log(
                        f"[mopsa_wrapper] CSV created: "
                        f"{os.path.join(expr_dir, csv_filename)} ({len(rows)} records)"
                    )
                except Exception as e:
                    log(
                        f"[mopsa_wrapper] WARNING: could not write mopsa CSV to expr dir: {e}"
                    )
        else:
            sys.exit(1)

    else:
        # Run for all benchmarks separately
        timestamp = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")
        log(
            f"[mopsa_wrapper] running analysis for all {len(benchmarks)} benchmark(s), timestamp: {timestamp}"
        )

        failures = 0
        for idx, bench in enumerate(benchmarks, 1):
            log(f"[mopsa_wrapper] [{idx}/{len(benchmarks)}] {bench}...")
            report_file = os.path.join(
                args.output_dir, f"{bench}_report_{timestamp}.log"
            )
            success = run_analysis(args, bench, report_file)
            if not success:
                log(f"[mopsa_wrapper] [{idx}/{len(benchmarks)}] {bench}... FAILED")
                failures += 1
            else:
                rows = parse_log(report_file)

                try:
                    expr_dir, logpath, statspath = write_expr_and_stats(
                        report_file, bench, timestamp, args.output_dir
                    )
                except Exception as e:
                    log(
                        f"[mopsa_wrapper] WARNING: failed to create expr/stats files for {bench}: {e}"
                    )
                    expr_dir = os.path.join(args.output_dir, bench)

                if rows:
                    csv_filename = f"mopsa_{bench}_{timestamp}.csv"
                    try:
                        with open(
                            os.path.join(expr_dir, csv_filename), "w", newline=""
                        ) as csvfile:
                            fieldnames = [
                                "program",
                                "log_folder",
                                "log",
                                "variable",
                                "lower",
                                "upper",
                                "assertion_result",
                                "duration_seconds",
                            ]
                            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                            writer.writeheader()
                            for row in rows:
                                writer.writerow(row)
                        log(
                            f"[mopsa_wrapper] CSV created: "
                            f"{os.path.join(expr_dir, csv_filename)} ({len(rows)} records)"
                        )
                    except Exception as e:
                        log(
                            f"[mopsa_wrapper] WARNING: could not write mopsa CSV for {bench}: {e}"
                        )
                log(f"[mopsa_wrapper] [{idx}/{len(benchmarks)}] {bench}... done")

        if failures:
            log(f"[mopsa_wrapper] completed with {failures} failure(s).")
            sys.exit(1)
        log("[mopsa_wrapper] all analyses completed successfully.")

    if _log_file is not None:
        _log_file.close()


if __name__ == "__main__":
    main()
