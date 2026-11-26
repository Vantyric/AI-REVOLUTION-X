#!/usr/bin/env bash
# Run from the repository root with a complete, local safetensors snapshot.
set -euo pipefail
model=${1:?Provide the local MLX snapshot}
label=${2:?Provide the model label for reports}
[[ "$label" =~ ^[A-Za-z0-9][A-Za-z0-9._-]+$ ]] || exit 2
py=${RX_PYTHON:-python3}
data=${RX_BENCHMARK_DATA:-runtime/v07-data}
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
args=()
if [[ "${RX_NATIVE_TEMPLATE:-0}" == 1 ]]; then
  args+=(--native-template)
fi
for suite in public_qa mbpp_qa bbh_reasoning_qa ifeval_qa; do
  name=${suite%_qa}
  name=${name/_/-}
  output="reports/v07/$label-$name.json"
  if [[ ! -e "$output" ]]; then
    "$py" -u scripts/rx_v07_eval.py --model "$model" --data "$data/$suite.json" \
      --output "$output" "${args[@]}"
  else
    "$py" -m json.tool "$output" >/dev/null
  fi
done
