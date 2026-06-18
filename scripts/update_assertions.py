#!/usr/bin/env python3
"""
Script to update assertions in benchmark programs with approximated powersets.

For each benchmark directory containing approximated results,
reads the merged CSV file, extracts the boxes, and updates the program
by commenting the original assertion and adding the new approximated one.
"""

import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from main import parse_program


def main():
    parser = argparse.ArgumentParser(
        description="Update benchmark programs with approximated assertions."
    )
    parser.add_argument(
        "-b", "--benchmarks", default="benchmarks", help="Path to benchmarks directory"
    )
    parser.add_argument(
        "-n",
        "--name",
        help="Benchmark subdirectory name or path to process (default: all)",
    )
    args = parser.parse_args()

    benchmarks_dir = args.benchmarks

    if not os.path.exists(benchmarks_dir):
        print(f"Benchmarks directory '{benchmarks_dir}' does not exist.")
        return

    # Build list of target benchmark directories to process
    target_dirs = []
    if args.name:
        specified = args.name
        # If specified contains path separators or is absolute, treat as a path
        if os.path.isabs(specified) or os.path.sep in specified:
            specified_path = os.path.abspath(specified)
            if not os.path.isdir(specified_path):
                print(
                    f"Specified benchmark path '{specified}' does not exist or is not a directory."
                )
                return
            target_dirs = [specified_path]
        else:
            candidate = os.path.join(benchmarks_dir, specified)
            if not os.path.isdir(candidate):
                print(
                    f"Specified benchmark '{specified}' not found in '{benchmarks_dir}'."
                )
                return
            target_dirs = [candidate]
    else:
        # Find all subdirectories in benchmarks
        for subdir in sorted(os.listdir(benchmarks_dir)):
            subdir_path = os.path.join(benchmarks_dir, subdir)
            if not os.path.isdir(subdir_path):
                continue
            target_dirs.append(subdir_path)

    # Process each target directory
    for subdir_path in target_dirs:
        subdir = os.path.basename(os.path.normpath(subdir_path))

        csv_file = None

        # First, check for any directory starting with 'approx' (e.g., approx1000, approx100)
        approx_dirs = [
            d
            for d in os.listdir(subdir_path)
            if d.startswith("approx") and os.path.isdir(os.path.join(subdir_path, d))
        ]
        if approx_dirs:
            # Prefer the lexicographically largest approx dir (e.g., approx1000 over approx100)
            approx_dirs.sort(reverse=True)
            approx_dir = os.path.join(subdir_path, approx_dirs[0])
            csv_pattern = os.path.join(approx_dir, "approx_assertion_*_merged.csv")
            csv_files = glob.glob(csv_pattern)
            if csv_files:
                csv_file = csv_files[0]

        # If not found, look in the latest log directory
        if csv_file is None:
            log_dirs = [
                d
                for d in os.listdir(subdir_path)
                if d.startswith("log_") and os.path.isdir(os.path.join(subdir_path, d))
            ]
            if log_dirs:
                log_dirs.sort(reverse=True)
                log_dir = log_dirs[0]
                log_path = os.path.join(subdir_path, log_dir)
                csv_pattern = os.path.join(log_path, "approx_assertion_*_merged.csv")
                csv_files = glob.glob(csv_pattern)
                if csv_files:
                    csv_file = csv_files[0]

        if csv_file is None:
            continue

        # Determine program file
        program_file = os.path.join(subdir_path, f"{subdir}.txt")
        if not os.path.exists(program_file):
            print(f"Program file '{program_file}' not found for {subdir}.")
            continue

        # Use main.py's parse_program to get variable order
        try:
            ast, program_cfg, varlist, globals_by_var, init_stmt = parse_program(
                program_file
            )
        except Exception as e:
            print(f"Failed to parse {program_file}: {e}")
            continue
        vars_order = varlist

        # Read program
        with open(program_file, "r") as f:
            program_lines = f.readlines()

        # Find assert statements, commented or not, anywhere in the line
        assert_indices = [
            i for i, line in enumerate(program_lines) if "assert(" in line
        ]

        # Read CSV and build boxes
        boxes = []
        with open(csv_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                box_intervals = []
                for var in vars_order:
                    lower = row.get(f"{var}_lower")
                    upper = row.get(f"{var}_upper")
                    if lower is None or upper is None:
                        print(f"Missing bounds for variable {var} in {csv_file}.")
                        break
                    box_intervals.append(f"[{lower}, {upper}]")
                else:
                    boxes.append(f"[{', '.join(box_intervals)}]")

        if not boxes:
            print(f"No valid boxes found in {csv_file}.")
            continue

        # Create powerset string with each box on a new line
        powerset_str = "{\n" + ",\n".join(boxes) + "\n}"
        new_assert = f"assert( {powerset_str} )\n"

        update_comment = (
            f"// [AUTOMATICALLY UPDATED] Assertion updated by update_assertions.py using approx CSV powerset.\n"
            f"// To revert, restore the previous assertion (now commented).\n"
        )
        # Only add the comment if not already present
        if not any("[AUTOMATICALLY UPDATED]" in line for line in program_lines[:2]):
            program_lines = [update_comment] + program_lines

        if assert_indices:
            # Assume one assert (take the first)
            assert_idx = assert_indices[0]
            # Comment the original assert if not already commented
            if not program_lines[assert_idx].lstrip().startswith("//"):
                program_lines[assert_idx] = "// " + program_lines[assert_idx]
            # Insert new assert after the commented one
            program_lines.insert(assert_idx + 1, new_assert)
        else:
            # No assert found, just append the new assert at the end
            program_lines.append("\n" + new_assert)

        with open(program_file, "w") as f:
            f.writelines(program_lines)
        print(program_file)


if __name__ == "__main__":
    main()
