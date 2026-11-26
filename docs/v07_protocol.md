# REVOLUTION-X v0.7 reproduction

The model runs locally. Use Python 3.12 and the pinned `mac` extra for Metal or
`portable` for a Transformers snapshot. The v0.6 source is under
`safety/pre-v07-c35e12e`.

## Data and tests

The original development and confirmation sets use separate scenario identifiers.
The confirmation set has 120 items in 24 groups. It assesses the distinction
between asking for an operation and mentioning numbers, Arabic multi-step math,
strict Arabic instructions, and Python output tracing. Some groups share
synthetic generation patterns, so the results apply to this task slice.
The public sets are separate from checkpoint selection.

| Source | Terms | Local use |
|---|---|---|
| [GSM8K](https://github.com/openai/grade-school-math) | MIT | Official train for SFT, 48 separate test questions |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | CC BY 4.0 | Sanitized original train IDs for SFT, 24 pure-code test IDs with passing reference assertions |
| [BIG-Bench Hard](https://github.com/suzgunmirac/BIG-Bench-Hard) | MIT | 32 three-object logical deduction tasks for evaluation |
| [IFEval](https://huggingface.co/datasets/google/IFEval/tree/9381f5d15347ba8854ffa2a480984ce7e554ef56) | Apache-2.0 | 20 cases scored with six deterministic local constraints |
| [MMMLU](https://huggingface.co/datasets/openai/MMMLU/tree/325a01dc3e173cac1578df94120499aaca2e2504) | MIT | 32 Arabic items for evaluation |

The public comparison can be affected by upstream pretraining contamination.
Download the source files into a directory with the expected names in
`scripts/rx_v07_data.py`, then check the SHA-256 values against the supplied
manifest. Public dataset payloads are kept outside the source export.
The programming score uses a restricted subset of Python and a worker timeout.
Solutions outside the implemented subset fail that score, even when they could
otherwise pass on unrestricted Python.

```bash
export PYTHONPATH=src
python scripts/rx_v07_data.py --corpora runtime/v07-corpora --output runtime/v07-data
python scripts/rx_v07_code.py runtime/v07-corpora/mbpp.json runtime/v07-data/mbpp_qa.json
python scripts/rx_v07_ifeval.py runtime/v07-corpora/ifeval.jsonl runtime/v07-data/ifeval_qa.json
python scripts/rx_v07_localize.py runtime/v07-data runtime/v07-localized-data
python scripts/rx_v05_train.py --model "$MODEL" --data runtime/v07-data \
  --output runtime/adapters/v07-mixed-708 --iters 80 --save-every 40 \
  --lr 7e-6 --batch 2 --accumulate 2 --seed 708 --schedule cosine
python scripts/rx_v07_eval.py --model "$MODEL" --data runtime/v07-data/valid_qa.json \
  --output reports/v07/base-dev.json
```

Repeat training with seed 707. Run both checkpoint steps with the same evaluation
options and `--checkpoint`. The localized run uses seed 708 and the same optimizer
recipe. It swaps 64 English math examples for Arabic math and contrast pairs.
The gate requires a development gain of at least five percentage points without
a domain loss or any DIRECT case lost. Freeze one checkpoint using
`scripts/rx_v07_select.py select`. The untouched confirm set requires a positive
lower bound from paired scenario bootstrap and the same regression constraints.
A diagnosis can show a real targeted gain even when the release gate fails.

The native non-thinking template option on `rx_v05_train.py` independently
checks prefix alignment for other Qwen variants. Distillation requires a
suitably licensed teacher and reliable traces. This iteration measured mixed
SFT and a curriculum composition change. It did not run distillation or a
staged curriculum schedule.

## Latency and deployment

`scripts/rx_v07_cache.py --model "$MODEL" --output reports/v07/cache.json`
measures alternating warm reused-prefix and full requests in four length groups,
plus a separate 4-bit KV arm. Per-request data include first-token and full time,
memory, generation throughput, and exact output parity. Calculator calls are
scored separately. Use `scripts/rx_v07_scratch.py` for the recurrent comparison.

`RX_APPROVED_ADAPTER_MANIFEST` is an operator-controlled MLX setting. In its
directory provide `adapter_config.json`, `adapters.safetensors`,
`approval-report.json`, and the manifest. Schema 1 requires
`approval: "chat"`, `backend: "mlx"`, `base_sha256` from
`model_fingerprint()`, a `files` map of the two SHA-256 hashes, and
`evaluation: {"passed":true,"report_sha256":"…"}`. The approval report must
name `scope: "chat"`, `passes_confirm: true`, and the same checkpoint hash.
This is a trusted operator attestation, not a cryptographic proof of competence.
The service never accepts a model or adapter path from a chat client. A failed
check aborts startup. Adapter artifacts are staged from verified bytes before
loading. API and web UI share this backend.

On a provisioned Linux GPU host run `scripts/rx_v07_cuda_smoke.py` with a
full Transformers safetensors snapshot. It requires CUDA, records peak GPU
memory, and fails instead of falling back to CPU. The application image can also
use `RX_REQUIRE_CUDA=1`. Linux hardware and a supported container runtime are
external prerequisites. Do not publish or activate an experimental checkpoint.

The prepared CUDA Compose service points to the Dockerfile, mounts the local
snapshot read-only, requires an API token, binds host port 8000 to loopback,
and verifies health. Provision Linux, Docker with NVIDIA Container Toolkit,
Compose with GPU support, and readable Transformers safetensors first. From
the code checkout, with the required environment variables supplied by the
operator, use `docker compose -f deploy/compose.cuda.yml up --build`. A TLS
reverse proxy is needed for access from another host. The separate
`Full model CUDA acceptance` workflow is manual and requires a trusted
self-hosted runner labeled `rx-gpu`. Both files remain local until release.

### Follow-up math and programming experiment

`rx_v071_curriculum.py` builds a separate train/dev/confirmation recipe. It
samples rows only from the v0.7 training split, adds worked Arabic math, and
adds 12 Arabic Python repairs whose corrected function passes the assertions
while the intentionally broken control fails. The new Arabic math confirmation
uses operation families held out from its own training generator. Verification
groups variants of the same operation together. MBPP development IDs come from
the official validation range, and confirmation comes from the official test
range with the earlier v0.7 MBPP slice excluded. Development and confirmation
are separate from v0.7's prior confirmation sets.

The v071 run starts from the original Qwen3-4B base rather than the rejected
v0.7 adapter. It uses seeds 711 and 712, a cosine schedule at 9e-6, batch size 2
with accumulation 2, 100 minibatches, and checkpoints at 50 and 100. The
checkpoint gate assesses both skills on development before a final measurement.
Development training NLL uses the short supervised math reference; it is a
diagnostic, while the benchmark grades freely generated answers and code tests.

### Reproduce the Qwen3.5 base comparison

The separate [4B MLX snapshot](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit/tree/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c)
and [9B MLX snapshot](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/tree/8b2b98c00a6b4d291155e4890773ca8f769aee53)
are based on Apache-2.0 Qwen weights. Provision the snapshots separately from
the code archive and verify that all indexed safetensors shards are present.
Use `RX_NATIVE_TEMPLATE=1 bash scripts/rx_v07_benchmark_snapshot.sh "$MODEL" Qwen3.5-9B`
for the four public slices. Reports from the same label are preserved. The
separate resource-bounded native 9B LoRA probe generates a train split of 16
examples and a development split of 8 examples through `rx_v07_probe_data.py`.
It runs 8 microsteps on 2 layers at batch size 1. This tests whether parameters
can update within the local envelope. It is not a matched hyperparameter trial.
