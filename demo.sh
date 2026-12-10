#!/usr/bin/env bash
# One command to start the FleetGuard demo on this machine: ./demo.sh
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/streamlit ]; then
  python3 -m venv .venv && .venv/bin/pip install -q streamlit pandas numpy
fi
exec .venv/bin/streamlit run orchestrator/app.py --server.headless false "$@"
