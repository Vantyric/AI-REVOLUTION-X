#!/usr/bin/env bash
# 10-step local controlled candidate, never modifies prior weights.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Apple Silicon required' >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo 'Existing .venv unavailable' >&2; exit 2; }
source .venv/bin/activate
[[ -f data/lora_v03_pilot/valid_qa.json ]] || { echo 'Missing v0.3 validation dataset: first run v0.3 preparation' >&2; exit 2; }
[[ -f data/eval_smoke.json ]] || { echo 'Missing smoke dataset' >&2; exit 2; }
python scripts/rx_v04_prepare.py
python scripts/validate_lora_data.py --dir data/lora_v04_pilot
python - <<'PY'
from revolution_x.doctor import inventory
r=inventory();mem=r.get('unified_memory_bytes');disk=r['disk_for_project_bytes']['free']
if mem is None or mem < 24*2**30: raise SystemExit('Blocked: verified unified RAM below 24GiB')
if disk < 12*2**30: raise SystemExit('Blocked: disk free below 12GiB')
print('Local preflight verified. 10-step run only.')
PY
command -v mlx_lm.lora >/dev/null || { echo 'MLX-LM LoRA missing' >&2; exit 2; }
command -v revolution-x >/dev/null || { echo 'Project CLI unavailable' >&2; exit 2; }
ID="${RX_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo 'Invalid RX_RUN_ID' >&2; exit 2; }
OUT="runtime/adapters/qwen3-v04-code-$ID"
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 2; }
mkdir -p reports "$OUT"
MODEL='mlx-community/Qwen3-4B-Instruct-2507-4bit'
CMD=(mlx_lm.lora --model "$MODEL" --train --data data/lora_v04_pilot \
  --fine-tune-type lora --mask-prompt --iters 10 --batch-size 1 \
  --num-layers 4 --max-seq-length 512 --grad-checkpoint --learning-rate 1e-6 \
  --steps-per-report 5 --steps-per-eval 5 --save-every 5 --adapter-path "$OUT")
printf '%q ' "${CMD[@]}" > "$OUT/run_command.txt"; printf '\n' >> "$OUT/run_command.txt"
echo "Training candidate ONLY: $OUT"
"${CMD[@]}" 2>&1 | tee "reports/v04-train-$ID.log"
[[ -f "$OUT/adapters.safetensors" ]] || { echo 'Training did not save adapter' >&2; exit 3; }
# Keep v0.4 TEST split sealed until after candidate selection.
run_bench() {
  local label="$1" data="$2" mode="$3" file="reports/v04-$ID-$1-$3.json"
  [[ ! -e "$file" ]] || { echo "Refuse overwrite: $file" >&2; exit 2; }
  local args=(revolution-x bench --model "$MODEL" --data "$data" --temperature 0 --max-tokens 160 --output "$file")
  [[ "$mode" == tuned ]] && args+=(--adapter "$OUT")
  "${args[@]}"
}
run_bench python_valid data/lora_v04_pilot/valid_qa.json base
run_bench python_valid data/lora_v04_pilot/valid_qa.json tuned
run_bench retention data/lora_v03_pilot/valid_qa.json base
run_bench retention data/lora_v03_pilot/valid_qa.json tuned
run_bench smoke data/eval_smoke.json base
run_bench smoke data/eval_smoke.json tuned
python scripts/rx_v04_score.py \
 --python-valid-base "reports/v04-$ID-python_valid-base.json" \
 --python-valid-tuned "reports/v04-$ID-python_valid-tuned.json" \
 --retention-base "reports/v04-$ID-retention-base.json" \
 --retention-tuned "reports/v04-$ID-retention-tuned.json" \
 --smoke-base "reports/v04-$ID-smoke-base.json" \
 --smoke-tuned "reports/v04-$ID-smoke-tuned.json" \
 --output "reports/v04-$ID-summary.json"
echo 'Training pilot completed. Nothing was promoted, deleted or overwritten.'
