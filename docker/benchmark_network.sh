#!/usr/bin/env bash
# Thin wrapper around benchmark_network.py -- see that file for the actual
# logic and design rationale (payload-size-based measurement, preferred over
# iperf3 per the project brief, plus a best-effort Docker network-isolation
# check).
#
# Usage:
#   ./docker/benchmark_network.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Prefer the project venv's python if it exists.
if [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python"
else
    PYTHON="python3"
fi

exec "$PYTHON" "$SCRIPT_DIR/benchmark_network.py"
