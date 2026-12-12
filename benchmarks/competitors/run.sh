#!/usr/bin/env bash
# Reproduce the competitor benchmark table in benchmarks/competitors/README.md.
#   bash benchmarks/competitors/run.sh            # full run (34 min on a 4-CPU VM)
#   bash benchmarks/competitors/run.sh --quick    # skip the 30-taxon task; README untouched
# Extra arguments go to bench.py (--repeats N, --slow-cutoff S, --no-doc,
# --only-compare to re-run only the tree-comparison section).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bash "$here/setup.sh"
cd "$here/../.."
uv sync --frozen -q
"$here/.bench/venv/bin/python" "$here/bench.py" "$@"
