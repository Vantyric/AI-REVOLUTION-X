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
  README.md src deploy .github \
  docs/v06_audit.md docs/v06_model_card.md docs/v06_reproduction.md docs/v06_start_ar.md \
  data/lora_v06 data/lora_v02 data/lora_v03_pilot/valid_qa.json \
  data/lora_v04_pilot/valid_qa.json data/eval_smoke.json \
  scripts/rx_v05_train.py scripts/rx_v06_data.py scripts/rx_v06_eval.py \
  scripts/rx_v06_select.py scripts/rx_v06_screen.sh scripts/rx_v06_confirm_run.sh \
  scripts/rx_v06_efficiency.py scripts/rx_v06_release_source.sh tests/test_v06_serving.py
