#!/usr/bin/env bash
# Deliberate allowlist for a reviewable archive without local history or weights.
set -euo pipefail
output=${1:?Provide a new output archive path}
if [[ -e "$output" ]]; then
  echo 'Choose a new archive path.' >&2
  exit 1
fi
git archive --format=tar.gz --prefix=AI-REVOLUTION-X/ --output="$output" HEAD -- \
  LICENSE CONTRIBUTING.md SECURITY.md pyproject.toml .dockerignore \
  README.md src deploy .github docs configs data scripts tests artifacts
