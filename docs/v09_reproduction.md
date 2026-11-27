# Reproducing v0.9

Use the exact source commit in the local delivery receipt and its archive SHA-256.
The research source archive excludes personal caches, logs, large foundation
weights and all sealed confirmation/final payloads. The evidence archive contains
selected training datasets, source rights, per-case exposed results, checkpoint
metadata and resource traces. Model and optimizer tensors are in the research
weights archive. Keep all three manifests together.

## Apple Silicon

Python 3.12 was measured on M4 Pro with 24 GiB unified memory.
`requirements/macos-v09.lock` captures the measured main environment; the
isolated PEFT loader test uses the additional pins in `requirements/linux-v09.in`.
Do not install the Linux Torch/CUDA environment into the MLX environment.
Provision the base locally using the Qwen3 MLX snapshot revision
`50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` and set its local path in
`runtime/v08/paths.json` (`base`, `four`, `nine` keys). A missing snapshot should
be downloaded explicitly with its license before an offline run.

```bash
export PYTHONPATH=src:scripts
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python scripts/rx_v09_manage.py prepare
python scripts/rx_v09_manage.py trials
python scripts/rx_v09_reason_trial.py
python scripts/rx_v09_replay.py
python scripts/rx_v09_attention_trial.py
python scripts/rx_v09_sign_data.py
python scripts/rx_v09_sign_trial.py
python scripts/rx_v09_soft_trial.py
python scripts/rx_v09_manage.py select
python scripts/rx_v09_manage.py confirm
```

These are controlled research entry points, not a blind unattended pipeline.
Use a fresh research copy with delivered data and inspect each preceding decision;
several scripts deliberately refuse overwriting prior outputs. Running `trials`
requires the supplied `context-data-v2` training fork. The reasoning trial requires
`reasoning-data`; replay needs its qualified training-only pool. The data generator
can regenerate datasets from pinned public source snapshots, but exact bytes and
all protected split metadata must match before resuming an existing checkpoint.
Sealed v0.9 splits are retained only by the local owner; external reviewers can
reproduce exposed development/Scratch/public results without opening them.

For a particular run, inspect `run-config.json`, `experiment-through-*.json` and
`step-*.state.json`. Resume the matching trainer with its original arguments and
`--resume path/to/step-000080.state.json`. The immutable config excludes only
output path, stop-after and resume flags. Do not rename the checkpoint directory
before resuming without a reviewed migration. Source hashes guard against using
a changed trainer. Current bitwise Scratch reproduction is limited to this CPU
stack; full cross-platform numerical identity is untested.

The ordinary user entry remains `bash scripts/train_adapter.sh`, followed by
`bash scripts/eval_adapter.sh path/to/run`. It uses audited assistant-only
supervision and emits legacy `adapters.safetensors` and `adapter_config.json`
artifacts. Demo training does not approve its output for serving.

## Independent Scratch and diagnostics

```bash
python scripts/rx_v09_scratch.py
python scripts/rx_v09_scratch_audit.py
python scripts/rx_v09_scratch_scale.py
python scripts/rx_v09_precision.py
python scripts/rx_v09_public_prepare.py
```

Public preparation requires pinned upstream corpus files and licenses included
in evidence. Use `rx_v09_public_eval.py` for the diagnostic suite. It adds the
macOS OS sandbox to bounded AST execution. This code verifier supports a small
subset, not arbitrary HumanEval programs. Never execute generated code through
an unrestricted Python shell. All score definitions and local protocol changes
are in the measured report.

## Linux/NVIDIA and hosting

`requirements/linux-v09.in`, existing Docker and CI definitions and
`scripts/rx_v09_cuda_accept.py` prepare offline full-model acceptance. On a
Linux/CUDA host, pin the complete dependency resolution, provision a licensed
Transformers foundation locally, then run the CUDA admission/acceptance script.
It refuses a CPU fallback and requires >=10 GiB free CUDA memory. A research
MLX adapter can be exported using `revolution_x.adapter_export`; pin the exact
upstream Transformers base revision before loading. MLX quantization and a
floating HF base do not imply identical outputs. The tiny PEFT CPU compatibility
test verifies format/math, not full 4B Linux inference or quality.

Full Linux/GPU and Windows execution are unexecuted: the owner has deferred the
external host until final deployment. Prepare owner-controlled private GitHub
and Hugging Face repositories only after account, target and visibility are
confirmed. Upload source, licensed weights and evidence, verify every digest and
perform external acceptance before routing production traffic. Paid hosting,
public publication and local deletion require the owner's explicit approval.
