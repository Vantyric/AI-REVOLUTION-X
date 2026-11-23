# REVOLUTION-X v0.5: local experiment protocol

All prompts, data and weights stay local. All model loading uses an existing local
snapshot with Hugging Face offline mode. No external reporting is configured.
Do not promote a checkpoint just because validation loss decreased.

## Findings from the v0.4 audit

The installed MLX-LM 0.32.2 `default_loss` accepts token indices `<= length`.
Since `length` is a token count, token index `length` is the first padding token.
The corrected loss uses `offset <= token_index < length`. Numeric GPU tests verify
that prompt and padding targets contribute exactly zero gradient.

The cached converted model's `chat_template.jinja` injects an empty thinking block
in assistant training turns. Its generation prefix does not contain that block.
For this non-thinking Instruct checkpoint, the upstream template has no such
insertion. `revolution_x.sft` implements the equivalent upstream **single-turn text**
format explicitly, without modifying the shared model cache or installed packages.
It rejects unsupported message layouts and truncation and asserts token-prefix
identity between training and inference. Tool calls are outside this renderer's scope.

On 12 fixed v0.4 validation examples, the measured mean loss was 10.9427 with
legacy rendering/masking, 9.7969 after excluding padding, and 3.0483 after correcting
both rendering and masking. These are arithmetic means over the same small probe,
not a new full validation score or an accuracy improvement.

The old evaluator discards chat-system/history messages and appends a suffix.
The v0.5 evaluator preserves complete single-turn evaluation messages. Legacy
regression suites explicitly retain the prior system and suffix so their scores
can be compared. Each base/checkpoint pair hashes its actual prompt token IDs.

Sources: [installed upstream training implementation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/trainer.py),
[Qwen Instruct template](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/tokenizer_config.json).
The local installed files and measured reports are authoritative for this run;
remote source may change later.

## Dataset and selection discipline

`scripts/rx_v05_prepare.py` generates references from fixed local Python templates,
executes the original and wrapped programs with isolated CPython, and checks equal
outputs. No generated model code is executed. No external corpus is used.

There are 384 new training programs and 96 replay examples from **v0.2 TRAIN only**,
48 development programs and 80 final-test programs. Semantic program instances and
normalized AST structures are disjoint across splits. Development wraps computation
in a function; final test calls a display helper. Two extra arithmetic concepts are
test-only transfer probes. The concepts remain related synthetic tasks; wrapper
separation does not establish general coding competence. Prior heldout questions
are indexed as exclusions, with file hashes recorded in the data manifest.

The frozen recipe and rejection thresholds are in `configs/v05_experiment_plan.json`.
All four saved checkpoints receive paired development, legacy Python, retention
and smoke comparisons. Development is used for checkpoint selection and cannot
be described as untouched confirmation. If a checkpoint passes the development
gate, freeze exactly one candidate, then open the 80-item final test once. Require
at least +5 percentage points and one-sided exact paired p <= 0.05 there. Keep
all failed candidates for analysis. No final-test tuning, no automatic promotion.

## Local commands

Use the project's existing `.venv/bin/python`, Apple Silicon Metal, and the cached
local model directory. Do not use the legacy CLI trainer for v0.5.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH=src
# MODEL must be an existing local snapshot directory, not a remote model ID.
.venv/bin/python scripts/rx_v05_prepare.py
.venv/bin/python scripts/rx_v05_train.py --model "$MODEL" \
  --data data/lora_v05 --output runtime/adapters/UNIQUE-RUN \
  --iters 80 --save-every 40 --lr 1e-5 --layers 4 --batch 2
.venv/bin/python scripts/rx_v05_eval.py --model "$MODEL" \
  --output reports/UNIQUE-EVAL \
  --checkpoint runtime/adapters/UNIQUE-RUN/0000040_adapters.safetensors \
  --checkpoint runtime/adapters/UNIQUE-RUN/0000080_adapters.safetensors
.venv/bin/python scripts/rx_v05_score.py --directory reports/UNIQUE-EVAL \
  --output reports/UNIQUE-SUMMARY.json
.venv/bin/python scripts/rx_v05_select.py --summary reports/UNIQUE-SUMMARY.json \
  --eval-dir reports/UNIQUE-EVAL --output reports/UNIQUE-SELECTION.json
```

Final-test evaluation additionally requires `--final-test --selection ...` and
exactly one checkpoint matching the frozen selection hash. A selection with no
eligible checkpoint keeps the final test sealed. Never change the gate after
seeing final-test results.

Dataset generation is idempotent but refuses changed outputs. Training refuses an
existing output directory. Evaluation can reuse matching saved reports. For a new
code/model/dataset version use a new report directory. The trainer caps MLX memory
at 12 GiB and records macOS reclaimable-memory estimates, process RSS and host swap
every two seconds. Early-stop checks occur at callbacks, so an earlier checkpoint
is the recovery point if the process fails between callbacks. The 12 GiB allocator
limit is the immediate GPU allocation boundary; macOS estimates are observations.

LoRA safetensors contain adapter weights, **not optimizer state**. Restarting from
weights is a new experiment, not an exact optimizer resume. Every run records seed,
package versions, dataset hashes, trainable count and actual weight-change L2 norm.

## Separate scratch track

`src/revolution_x/scratch.py` remains independent of Qwen, MLX and all LoRA data.
It supports architecture changes, deterministic synthetic data, CPU/MPS selection,
optimizer and sampling-RNG checkpointing, and resume. The v0.5 smoke trained a
21,984-parameter byte-level transformer for 30 steps and resumed into a separate
40-step checkpoint. Its NLL is a toy language-model metric, not arithmetic accuracy.
Do not use repeated toy test NLL for model selection or infer general capability.

## Recovery and privacy

`safety/pre-v05-20261123` points to the exact existing v0.2-v0.4 source/data snapshot.
Original datasets, results and adapters are preserved and hash-inventoried locally.
Do not reset or delete the active checkout to roll back: inspect the tag or make a
separate branch/worktree after stopping active jobs. There is no configured GitHub
remote, and this request prohibits uploads, so no remote delivery or local cleanup
is performed. Keep private local paths and hardware identifiers out of future uploads.
