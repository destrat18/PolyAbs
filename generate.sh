#!/usr/bin/env bash
# generate.sh – Process experiment results and generate LaTeX tables + CSVs.
#
# Usage:
#   ./generate.sh <artifact-output-dir> [--verbose]
#
# Expects that <artifact-output-dir>/polyabs/ and <artifact-output-dir>/mopsa/
# have already been populated by run_all.sh / run_short.sh.
#
# Outputs:
#   <artifact-output-dir>/tables/comparison_table.tex
#   <artifact-output-dir>/tables/comparison_table_time.tex
#   <artifact-output-dir>/tables/*.csv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VERBOSE=0
ARTIFACT_ARG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --verbose) VERBOSE=1; shift ;;
    -*) echo "Unknown option: $1" >&2; exit 1 ;;
    *)
      if [[ -z "$ARTIFACT_ARG" ]]; then ARTIFACT_ARG="$1"
      else echo "Unexpected argument: $1" >&2; exit 1; fi
      shift ;;
  esac
done

if [[ -z "$ARTIFACT_ARG" ]]; then
  echo "Usage: $0 <artifact-output-dir> [--verbose]" >&2
  exit 1
fi

ARTIFACT_DIR="$(cd "$ARTIFACT_ARG" && pwd)"
BENCHMARK_DIR="$SCRIPT_DIR/benchmarks"
RESULTS_DIR="$ARTIFACT_DIR/results"
TABLES_DIR="$ARTIFACT_DIR/tables"

EXPERIMENT_EXTRA=""
TABLE_EXTRA=""
if [[ $VERBOSE -eq 0 ]]; then
  EXPERIMENT_EXTRA=""   # experiment.py has no --quiet yet; redirect to log only
  TABLE_EXTRA=""        # table.py is quiet by default (no --verbose)
else
  TABLE_EXTRA="--verbose"
fi

mkdir -p "$RESULTS_DIR"
mkdir -p "$TABLES_DIR"

GEN_LOG="$ARTIFACT_DIR/generate.log"
: > "$GEN_LOG"

echo "=== Generating tables ==="
echo "Artifact dir : $ARTIFACT_DIR"
echo "Log file     : $GEN_LOG"
echo ""

echo "[1/2] Processing experiment results (PolyAbs + MOPSA)..."
python3 "$SCRIPT_DIR/experiment.py" \
  --tools polyabs MOPSA \
  --benchmark_dir "$BENCHMARK_DIR" \
  --result_dir "$ARTIFACT_DIR" \
  --output_dir "$RESULTS_DIR" >> "$GEN_LOG" 2>&1

# experiment.py creates a timestamped subdir; find the latest one
LATEST_RESULTS="$(ls -dt "$RESULTS_DIR"/output_*/ 2>/dev/null | head -1)"

if [[ -z "$LATEST_RESULTS" ]]; then
  echo "ERROR: No output directory found under $RESULTS_DIR" >&2
  exit 1
fi

echo "[2/2] Writing LaTeX and CSV tables..."
python3 "$SCRIPT_DIR/table.py" \
  --results "$LATEST_RESULTS" \
  --output "$TABLES_DIR" \
  --csv \
  --tools polyabs mopsa \
  --drop-empty \
  $TABLE_EXTRA >> "$GEN_LOG" 2>&1

echo ""
echo "Tables written to: $TABLES_DIR"
ls -1 "$TABLES_DIR" | grep -E '\.(tex|csv)$' | sed 's/^/  /'
echo ""
echo "=== Done ==="
