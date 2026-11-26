#!/usr/bin/env bash
# Assistant-only local LoRA with preserved legacy launcher variables and artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Apple Silicon macOS required.' >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo 'Project Python environment required.' >&2; exit 2; }
source .venv/bin/activate
python scripts/rx_v08_compat_train.py
