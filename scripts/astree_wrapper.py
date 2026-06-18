#!/usr/bin/env python3
"""
ASTREE Wrapper Script

This script provides a command-line interface to run ASTREE analysis using alauncher.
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
import time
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
                low = float(values[0].strip())
                high = float(values[1].strip())
                intervals.append((low, high))
            elif part.startswith("{") and part.endswith("}"):
                value = float(part[1:-1].strip())
                intervals.append((value, value))
        return intervals
    elif interval_str.startswith("[") and interval_str.endswith("]"):
        parts = interval_str[1:-1].split(",")
        low = float(parts[0].strip())
        high = float(parts[1].strip())
        return [(low, high)]
    elif interval_str.startswith("{") and interval_str.endswith("}"):
        value = float(interval_str[1:-1].strip())
        return [(value, value)]
    else:
        return [(float("-inf"), float("inf"))]


def parse_float_interval_section(float_interval_text):
    text = float_interval_text.strip()
    if text.startswith("<float-interval:"):
        text = text[len("<float-interval:") :].strip()
    if text.endswith(">"):
        text = text[:-1].strip()
    result = {}
    pattern = r"(\w+)\s+in\s+"
    matches = list(re.finditer(pattern, text))
    for i, match in enumerate(matches):
        var = match.group(1).strip()
        start = match.end()
        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)
        interval_str = text[start:end].strip()
        if interval_str.endswith(","):
            interval_str = interval_str[:-1].strip()
        try:
            intervals = parse_interval(interval_str)
            result[var] = intervals
        except Exception as e:
            print(
                f"  Warning: Could not parse interval for {var}: '{interval_str}' - {e}"
            )
    return result


def get_assertion_result(content):
    if (
        "ALARM (A) assert_failure" not in content
        and "ALARM A assertfailure" not in content
    ):
        return "safe"
    elif "Definite assertion failure" in content or "analysis_stopped" in content:
        return "unsafe"
    else:
        return "unknown"


def get_duration(content):
    duration_match = re.search(r"Duration:\s*<(\d+)s", content, re.IGNORECASE)
    if duration_match:
        return int(duration_match.group(1))
    duration_match = re.search(r"Duration:\s*(\d+)s", content, re.IGNORECASE)
    if duration_match:
        return int(duration_match.group(1))
    return None


def parse_log(file_path, duration=None):
    with open(file_path, "r") as f:
        content = f.read()
    call_blocks = []
    i = 0
    while i < len(content):
        match = re.search(r"\[\s*call#main", content[i:])
        if not match:
            break
        start = i + match.start()
        bracket_count = 0
        pos = start
        block_start = start
        while pos < len(content):
            if content[pos] == "[":
                bracket_count += 1
            elif content[pos] == "]":
                bracket_count -= 1
                if bracket_count == 0:
                    call_blocks.append(content[block_start : pos + 1])
                    i = pos + 1
                    break
            pos += 1
        else:
            i = start + 1
    target_block = None
    for block in call_blocks:
        if "log:" in block and "<float-interval:" in block:
            target_block = block
    if not target_block:
        if "<float-interval:" in content:
            target_block = content
        else:
            return []
    float_interval_match = re.search(r"<float-interval:[^>]+>", target_block, re.DOTALL)
    if not float_interval_match:
        return []
    float_interval_text = float_interval_match.group(0)
    var_intervals = parse_float_interval_section(float_interval_text)
    if not var_intervals:
        return []
    assertion_result = get_assertion_result(content)
    # Prefer externally provided duration (measured around the analysis run).
    # Fall back to parsing the report content if not provided.
    if duration is None:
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


def write_expr_and_stats(report_file, benchmark, timestamp, output_dir, duration=None):
    """Create expr directory, copy log into it and write a stats CSV.

    Stats CSV has header:
    phase,iteration,pre_s,step_s,narrow_or_widen_s,post_s,total_s,min_boxes,max_boxes,avg_boxes

    Currently we only populate total_s from the report file Duration (if present),
    leaving other fields empty when they are not available.
    """
    bench_dir = os.path.join(output_dir, benchmark)
    expr_dir = os.path.join(bench_dir, f"expr_astree_{benchmark}_{timestamp}")
    os.makedirs(expr_dir, exist_ok=True)

    # Read report/log content
    try:
        with open(report_file, "r") as rf:
            content = rf.read()
    except Exception as e:
        print(f"Warning: could not read report file {report_file}: {e}")
        content = ""

    # Write the log into the expr directory with the requested format
    logname = f"log_astree_{benchmark}_{timestamp}.log"
    logpath = os.path.join(expr_dir, logname)
    try:
        with open(logpath, "w") as lf:
            lf.write(content)
    except Exception as e:
        print(f"Warning: could not write log file {logpath}: {e}")

    # Write the stats CSV with header and a single row (total_s if available)
    statsname = f"stats_astree_{benchmark}_{timestamp}.csv"
    statspath = os.path.join(expr_dir, statsname)
    # Use externally provided duration when available, otherwise fall back
    if duration is None:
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
        print(f"Warning: could not write stats file {statspath}: {e}")

    print(f"Expr dir created: {expr_dir} (log: {logname}, stats: {statsname})")
    # Return created paths for further use
    return expr_dir, logpath, statspath


def run_analysis(args, benchmark, report_file):
    """Run the ASTREE analysis for a specific benchmark."""

    # Parse and filter the DAX file
    try:
        tree = ET.parse(args.import_file)
        root = tree.getroot()

        # Define namespace
        ns_uri = "http://www.absint.com/dax"
        ET.register_namespace("", ns_uri)

        # Update config-file path (absolute so alauncher finds it from any CWD)
        _astree_cfg = str(_SCRIPT_DIR / "astree.cfg")
        for options in root.findall(f".//{{{ns_uri}}}options"):
            config_file_elem = options.find(f"{{{ns_uri}}}config-file")
            if config_file_elem is not None:
                config_file_elem.text = _astree_cfg

        # Ensure preprocess base points to the (absolute) output directory to avoid
        # duplicated relative paths (e.g., experiments/astree/experiments/astree)
        preprocess = root.find(f".//{{{ns_uri}}}preprocess")
        if preprocess is not None:
            base_elem = preprocess.find(f"{{{ns_uri}}}base")
            if base_elem is not None:
                base_elem.text = os.path.abspath(args.output_dir)

        # Find the preprocess config with files
        for config in root.findall(f".//{{{ns_uri}}}config"):
            if config.get("name") == "Default configuration":
                files_elem = config.find(f"{{{ns_uri}}}files")
                if files_elem is not None:
                    # Filter files containing the benchmark name
                    filtered_files = []
                    for file_elem in files_elem.findall(f"{{{ns_uri}}}file"):
                        file_path = file_elem.text
                        if benchmark in file_path:
                            new_file = ET.Element(f"{{{ns_uri}}}file")
                            new_file.text = file_path
                            filtered_files.append(new_file)

                    # Clear and add filtered files
                    files_elem.clear()
                    for f in filtered_files:
                        files_elem.append(f)
            elif config.get("name") == "Wrapper and stubs":
                files_elem = config.find(f"{{{ns_uri}}}files")
                if files_elem is not None:
                    for file_elem in files_elem.findall(f"{{{ns_uri}}}file"):
                        if file_elem.text in ("astree.cfg", "../../astree.cfg"):
                            file_elem.text = _astree_cfg

        # Write filtered DAX to temp file
        temp_dax = os.path.join(args.output_dir, f"temp_{benchmark}.dax")
        tree.write(temp_dax, encoding="utf-8", xml_declaration=True)
        import_file = temp_dax

    except ET.ParseError as e:
        print(f"Error parsing DAX file: {e}")
        return False
    except Exception as e:
        print(f"Error processing benchmark filter: {e}")
        return False

    # Construct the command
    cmd = [
        args.alauncher_path,
        "-b",
        "a3",
        "-s",
        args.server,
        "--user",
        args.user,
        "--import",
        import_file,
        "--report-file",
        report_file,
    ]

    if args.drop:
        cmd.append("--drop")

    print(f"Running command for {benchmark}: {' '.join(cmd)}")

    duration = None
    try:
        # Time the external command execution precisely
        start = time.perf_counter()
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())
        end = time.perf_counter()
        duration = end - start

        # Print stdout and stderr
        if result.stdout:
            print("STDOUT:")
            print(result.stdout)

        if result.stderr:
            print("STDERR:")
            print(result.stderr)

        print(f"Exit code: {result.returncode}")
        print(f"Elapsed time: {duration:.6f}s")

        if result.returncode == 0:
            print(
                f"Analysis completed successfully for {benchmark}. Results saved to {report_file}"
            )
            return True, duration
        else:
            print(f"Analysis failed for {benchmark}.")
            return False, duration

    except FileNotFoundError:
        print(f"Error: alauncher not found at {args.alauncher_path}")
        return False, duration
    except Exception as e:
        print(f"Error running alauncher: {e}")
        return False, duration
    finally:
        # Clean up temp DAX file
        if os.path.exists(temp_dax):
            os.remove(temp_dax)


def main():
    parser = argparse.ArgumentParser(description="Run ASTREE analysis with alauncher")

    # Default values based on the provided command
    parser.add_argument(
        "--server",
        "-s",
        default="localhost:36000",
        help="Server address (default: localhost:36000)",
    )

    parser.add_argument(
        "--user",
        default="destrat18@12345678",
        help="User credentials (default: destrat18@12345678)",
    )

    parser.add_argument(
        "--import-file",
        default=str(_SCRIPT_DIR / "astree.dax"),
        help="DAX file to import (default: astree.dax next to this script)",
    )

    parser.add_argument(
        "--output-dir",
        default="experiments/astree",
        help="Output directory for results (default: experiments/astree)",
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
        help="Specific benchmark name to run (e.g., 'motivation')",
    )

    parser.add_argument(
        "--drop", action="store_true", help="Drop analysis results after completion"
    )

    parser.add_argument(
        "--alauncher-path",
        default="/usr/local/bin/alauncher",
        help="Path to alauncher executable (default: /usr/local/bin/alauncher)",
    )

    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    # Discover benchmarks by scanning the provided benchmarks directory
    def discover_benchmarks(benchmarks_dir):
        if not os.path.isdir(benchmarks_dir):
            print(
                f"Warning: Benchmarks directory '{benchmarks_dir}' not found. Trying local 'benchmarks' directory."
            )
            benchmarks_dir = "benchmarks"
        if not os.path.isdir(benchmarks_dir):
            return []
        names = []
        for entry in sorted(os.listdir(benchmarks_dir)):
            path = os.path.join(benchmarks_dir, entry)
            if os.path.isdir(path):
                files = os.listdir(path)
                if any(
                    f.endswith("_astree.c")
                    or f == "config.server.ini"
                    or f.endswith(".txt")
                    for f in files
                ):
                    names.append(entry)
        return names

    benchmarks = discover_benchmarks(args.benchmark)
    if not benchmarks:
        print(f"Error: No benchmarks found in '{args.benchmark}'.")
        sys.exit(1)
    print(f"Found benchmarks: {', '.join(benchmarks)}")

    if args.benchmark_name:
        # Run for specific benchmark name (found in the benchmarks directory)
        if args.benchmark_name not in benchmarks:
            print(
                f"Error: Benchmark '{args.benchmark_name}' not recognized. Available: {', '.join(benchmarks)}"
            )
            sys.exit(1)

        # Generate timestamp
        timestamp = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")

        bench_dir = os.path.join(args.output_dir, args.benchmark_name)
        # Do NOT create benchmark dir or per-run log dir here. Use a report file in the main output dir
        report_file = os.path.join(
            args.output_dir, f"{args.benchmark_name}_report_{timestamp}.log"
        )

        success, duration = run_analysis(args, args.benchmark_name, report_file)
        if success:
            print(f"Analysis completed for {args.benchmark_name}.")
            # Parse and append bounds to log (parse_log appends details to the report file)
            rows = parse_log(report_file, duration)

            # Create an expr directory and write a log copy and a stats CSV (with total_s populated when possible)
            try:
                expr_dir, logpath, statspath = write_expr_and_stats(
                    report_file,
                    args.benchmark_name,
                    timestamp,
                    args.output_dir,
                    duration,
                )
            except Exception as e:
                print(f"Warning: failed to create expr/stats files: {e}")
                expr_dir = os.path.join(args.output_dir, args.benchmark_name)

            if rows:
                csv_filename = f"astree_{args.benchmark_name}_{timestamp}.csv"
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
                    print(
                        f"CSV created: {os.path.join(expr_dir, csv_filename)} ({len(rows)} records)"
                    )
                except Exception as e:
                    print(f"Warning: could not write astree CSV to expr dir: {e}")
        else:
            sys.exit(1)

    else:
        # Run for all benchmarks separately
        timestamp = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")
        print(f"Running analysis for all benchmarks with timestamp: {timestamp}")

        for bench in benchmarks:
            bench_dir = os.path.join(args.output_dir, bench)
            # Use a report file in the main output dir to avoid creating per-benchmark log directories
            report_file = os.path.join(
                args.output_dir, f"{bench}_report_{timestamp}.log"
            )
            success, duration = run_analysis(args, bench, report_file)
            if not success:
                print(f"Failed for {bench}, continuing...")
            else:
                # Parse and append bounds to log (parse_log appends details to the report file)
                rows = parse_log(report_file, duration)

                # Create an expr directory and write a log copy and a stats CSV (with total_s populated when possible)
                try:
                    expr_dir, logpath, statspath = write_expr_and_stats(
                        report_file, bench, timestamp, args.output_dir, duration
                    )
                except Exception as e:
                    print(
                        f"Warning: failed to create expr/stats files for {bench}: {e}"
                    )
                    expr_dir = os.path.join(args.output_dir, bench)

                if rows:
                    csv_filename = f"astree_{bench}_{timestamp}.csv"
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
                        print(
                            f"CSV created: {os.path.join(expr_dir, csv_filename)} ({len(rows)} records)"
                        )
                    except Exception as e:
                        print(
                            f"Warning: could not write astree CSV to expr dir for {bench}: {e}"
                        )
        print("All analyses completed.")


if __name__ == "__main__":
    main()
