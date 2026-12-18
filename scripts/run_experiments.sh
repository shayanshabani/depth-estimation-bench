#!/usr/bin/env bash
# Full benchmark only. The smaller follow-up uses python scripts/run_followup.py.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python scripts/run_followup.py --full
