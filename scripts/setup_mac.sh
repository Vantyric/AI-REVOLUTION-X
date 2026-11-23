#!/usr/bin/env bash
# One-time setup, never uses sudo, never modifies other projects.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Apple Silicon macOS required for the MLX backend." >&2
  exit 1
fi
if [[ -d .venv ]]; then
  echo "Existing .venv detected. Reuse manually; this script refuses to replace it." >&2
  exit 1
fi
PYTHON="$(command -v python3.11 || command -v python3.12 || command -v python3.13 || command -v python3 || true)"
if [[ -z "$PYTHON" ]]; then
  echo "Install Python >=3.11 before running setup." >&2
  exit 1
fi
"$PYTHON" - <<'PY'
import sys
assert sys.version_info >= (3,11), "Need Python >=3.11"
PY
"$PYTHON" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[mac,scratch,test]'
revolution-x doctor --output reports/mac_hardware.json
printf '\nSetup complete. To run the model:\n'
printf '  source .venv/bin/activate\n'
printf '  revolution-x chat\n'
