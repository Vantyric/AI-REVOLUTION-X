#!/usr/bin/env bash
# Fetch public source material into a local directory. No credentials or uploads.
set -euo pipefail
out=${1:-runtime/v07-corpora}
mkdir -p "$out"
fetch() {
  file=$1
  url=$2
  if [[ ! -s "$out/$file" ]]; then
    curl --fail --location --silent --show-error --max-time 240 "$url" -o "$out/$file.partial"
    mv "$out/$file.partial" "$out/$file"
  fi
}
gsm=https://raw.githubusercontent.com/openai/grade-school-math/master
fetch gsm8k-train.jsonl "$gsm/grade_school_math/data/train.jsonl"
fetch gsm8k-test.jsonl "$gsm/grade_school_math/data/test.jsonl"
fetch gsm8k-LICENSE "$gsm/LICENSE"
fetch mbpp.json https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json
fetch bbh-logic.json https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/logical_deduction_three_objects.json
fetch mmmlu-ar.csv https://huggingface.co/datasets/openai/MMMLU/resolve/325a01dc3e173cac1578df94120499aaca2e2504/test/mmlu_AR-XY.csv
fetch ifeval.jsonl https://huggingface.co/datasets/google/IFEval/resolve/9381f5d15347ba8854ffa2a480984ce7e554ef56/ifeval_input_data.jsonl
