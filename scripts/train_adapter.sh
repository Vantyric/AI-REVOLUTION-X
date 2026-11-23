#!/usr/bin/env bash
# QLoRA training on quantized Qwen3 4B. Never overwrites an adapter or another project.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Apple Silicon macOS required; training NOT started.' >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo 'First run bash scripts/setup_mac.sh' >&2; exit 2; }
source .venv/bin/activate
command -v mlx_lm.lora >/dev/null 2>&1 || { echo 'mlx_lm.lora missing in project environment' >&2; exit 2; }
python - <<'PY'
import sys, os
from revolution_x.doctor import inventory
r = inventory()
mem = r['unified_memory_bytes']
free = r['disk_for_project_bytes']['free']
print(f"Training preflight: unified RAM={None if mem is None else round(mem/2**30,1)} GiB; disk free={free/2**30:.1f} GiB")
if mem is None or mem < 16 * 2**30:
    sys.exit('BLOCK: unable to verify >=16 GiB RAM. No training started.')
if mem < 24 * 2**30 and os.environ.get('RX_ALLOW_LOW_MEMORY_LORA') != '1':
    sys.exit('BLOCK: RAM <24 GiB. Explicit override for experimental low-memory run: RX_ALLOW_LOW_MEMORY_LORA=1 bash scripts/train_adapter.sh')
if free < 12 * 2**30:
    sys.exit('BLOCK: disk free <12 GiB. No training started.')
PY
DATA="${RX_LORA_DATA:-data/lora_demo}"
case "$DATA" in
  data/lora_demo) [[ -f "$DATA/train.jsonl" ]] || python scripts/prepare_lora_data.py --output "$DATA" ;;
  data/lora_arithmetic_ar) [[ -f "$DATA/train.jsonl" ]] || python scripts/prepare_arabic_data.py --output "$DATA" ;;
esac
python scripts/validate_lora_data.py --dir "$DATA"
RUN_ID="${RX_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo 'Invalid RX_RUN_ID' >&2; exit 2; }
# The adapter path has to be unique to avoid modifying an earlier experiment.
OUTPUT="runtime/adapters/qwen3-4b-${RUN_ID}"
[[ ! -e "$OUTPUT" ]] || { echo "Refusing to overwrite: $OUTPUT" >&2; exit 2; }
mkdir -p "$OUTPUT" reports
LOG="reports/lora-${RUN_ID}.log"
CMD=(mlx_lm.lora --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --train --data "$DATA" --fine-tune-type lora --mask-prompt \
  --iters "${RX_LORA_ITERS:-60}" --batch-size 1 --num-layers 4 \
  --max-seq-length 256 --grad-checkpoint --learning-rate 1e-5 \
  --steps-per-report 10 --steps-per-eval 20 --save-every 20 \
  --adapter-path "$OUTPUT")
printf '%q ' "${CMD[@]}" > "$OUTPUT/run_command.txt"
printf '\n' >> "$OUTPUT/run_command.txt"
printf '{"model":"%s","data":"%s","status":"starting","run_id":"%s"}\n' 'mlx-community/Qwen3-4B-Instruct-2507-4bit' "$DATA" "$RUN_ID" > "$OUTPUT/run_meta.json"
echo "Running QLoRA; run=$RUN_ID; data=$DATA; output=$OUTPUT"
"${CMD[@]}" 2>&1 | tee "$LOG"
[[ -f "$OUTPUT/adapters.safetensors" ]] || { echo 'No adapter weights produced; training is NOT complete.' >&2; exit 3; }
python - "$OUTPUT/run_meta.json" <<'PY'
from pathlib import Path
import json, sys
p = Path(sys.argv[1]); obj = json.loads(p.read_text()); obj['status'] = 'adapter_file_created_not_yet_evaluated'
p.write_text(json.dumps(obj, indent=2) + '\n')
PY
echo "Adapter produced (NOT yet validated): $OUTPUT"
echo "Next: bash scripts/eval_adapter.sh $OUTPUT"
