# REVOLUTION-X v0.8 — local adaptation and efficiency under 24 GiB

## Abstract

We report a local research iteration on Apple M4 Pro with 24 GiB unified memory. A verified mixed-domain factory supplies 1,044 training records and fresh validation, development, confirmation and final splits. Experiments include supervised low-rank adaptation, a coarsened preservation penalty, curriculum ordering, response distillation and a small preference-learning feasibility run. A corrected public generation budget raises the unchanged foundation’s GSM8K slice score from 32/48 to 42/48. Qwen3.5-9B reaches 43/48 while trading performance across domains and resources. Cache experiments distinguish state integrity, numerical differences and answer validity. Shared-depth Scratch models improve some token NLL measurements while generating zero exact addition answers in the measured task. No candidate passed the fixed development gate. Confirmation and final tests remain locked.

## Introduction and motivation

The project studies measured capability per local resource budget. Previous experiments demonstrated a routing improvement with a Python-tracing regression. The operational foundation remains Qwen3-4B-Instruct-2507-4bit until an independent gate establishes acceptable improvement. Evaluation, tools and trained weights receive distinct evidence.

## Related work

Low-rank adaptation supplies the trainable factors. Rank stabilization motivates explicit interpretation of the MLX scale multiplier. Preference learning uses a reference-relative DPO objective. Cross-layer sharing follows established parameter-sharing and recurrent-depth research. The local decoder experiment tests a small controlled configuration. Original sources are recorded in the research ledger. [LoRA](https://arxiv.org/abs/2106.09685), [rsLoRA](https://arxiv.org/abs/2312.03732), [DPO](https://arxiv.org/abs/2305.18290), [ALBERT](https://arxiv.org/abs/1909.11942), [recurrent depth](https://arxiv.org/abs/2502.05171).

## Hardware and software

The recorded CPU is Apple M4 Pro with 24 GiB physical unified memory. Core package versions are mlx 0.32.4, mlx-lm 0.32.2, torch 2.15.0, transformers 5.24.0, numpy 2.5.5, tokenizers 0.23.3, sentencepiece 0.2.3, matplotlib 3.11.2. Metal experiments use a shared process lock. Allocator, RSS, reclaimable-memory and swap limits constrain runs. Energy and temperature were unavailable. Desktop CPU activity can affect short wall-time measurements.

## Data preparation and split controls

Data v08.3 contains 850 GSM8K training records with verified arithmetic annotations, 38 supported MBPP references and 156 authored records. The 47-case validation split measures assistant NLL. The 88-case development split selects settings. Confirmation contains 231 cases in 55 groups, and the final locked split contains 230 cases in 55 groups. Exact and lexical duplicate screening, source attribution, sensitive-pattern checks and group isolation are implemented. General semantic deduplication and native-speaker validation remain open.

Code instructions were separated from generic numeric-final instructions before SFT and development. A training-only teacher pilot exposed the conflict. Every rejected pilot and earlier dataset version remains archived locally. Arithmetic witnesses and restricted executable assertions validate the stated numeric/code targets. They do not establish the correctness of all natural-language explanations.

## Training strategy and experimental setup

The main SFT experiment updates four attention Q/V layer pairs at rank eight with direct scale eight, AdamW, clipping at norm one and gradient accumulation two. Learning rate decays by cosine scheduling. Two seeds measure variation. A matched zero-preservation arm isolates the coarsened KL coefficient. Curriculum scheduling uses explicit syntax/length proxies. Sequence tokens and optimizer budgets are both disclosed. The preservation penalty retains 32 base token bins and a residual bin at training-only prefixes. It constrains a limited next-token distribution.

Optimizer, adapter, RNG and configuration states are saved at completed boundaries. The tested interrupted/uninterrupted control produces identical final adapter bytes. Public model comparisons use official non-thinking templates and an equal 1,024-token ceiling for expanded tasks. Exhausted budgets are retained. Strict JSON and exact-format tasks also measure compliance.

## Public foundation results

| Model | GSM8K | BBH | Arabic MMMLU | MBPP | IFEval | Suite seconds | Peak MLX GB | Budget exhausted |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 42/48 | 28/32 | 20/32 | 10/24 | 19/20 | 304.7 | 3.19 | 4 |
| Qwen3.5-4B | 42/48 | 4/32 | 22/32 | 5/24 | 18/20 | 308.1 | 3.58 | 2 |
| Qwen3.5-9B | 43/48 | 25/32 | 24/32 | 11/24 | 20/20 | 574.5 | 6.11 | 1 |

These are local slices, with possible upstream pretraining contamination. IFEval covers a locally implemented constraint subset. Python execution is limited to the declared AST subset. Regrading stored public generations under the numeric/JSON audit changed zero public pass/fail results. The improved baseline measurement is attributable to protocol changes.

## Weight updates and costs

| Experiment | Sequence tokens | Trainable parameters | Adapter L2 delta | Validation NLL | Wall seconds | Peak MLX GB |
|---|---|---|---|---|---|---|
| qwen3-4b-v08-entry-smoke-through-2 | 76 | 327680 | 0.0216 | 1.000 → 0.850 | 7.4 | 2.50 |
| v08-all-targets-808-through-80 | 16756 | 1835008 | 1.2287 | 4.453 → 1.274 | 112.9 | 3.28 |
| v08-correct-anchors-808-through-80 | 16756 | 327680 | 1.4570 | 4.453 → 1.049 | 151.3 | 3.28 |
| v08-curriculum-808-through-80 | 16372 | 327680 | 0.6576 | 4.453 → 2.851 | 112.3 | 3.18 |
| v08-distilled-808-through-40 | 8489 | 327680 | 0.3616 | 4.453 → 3.776 | 64.9 | 3.21 |
| v08-dpo-808-through-20 | 3137 | 327680 | 0.0687 | 4.453 → 4.465 | 67.0 | 3.32 |
| v08-early-808-through-40 | 8379 | 327680 | 1.2267 | 4.453 → 1.528 | 72.6 | 3.20 |
| v08-lr3e5-808-through-80 | 16756 | 327680 | 1.4073 | 4.453 → 1.171 | 110.7 | 3.20 |
| v08-no-kl-808-through-80 | 16756 | 327680 | 0.6548 | 4.453 → 2.849 | 77.7 | 3.23 |
| v08-resume-check-through-4 | 375 | 163840 | 0.0334 | 4.353 → 4.328 | 29.3 | 2.73 |
| v08-resume-check-through-8 | 803 | 163840 | 0.0485 | 4.353 → 4.309 | 29.3 | 2.76 |
| v08-sft-808-through-80 | 16756 | 327680 | 0.6505 | 4.453 → 2.865 | 110.6 | 3.20 |
| v08-sft-809-through-80 | 16965 | 327680 | 0.6525 | 4.453 → 2.884 | 115.5 | 3.25 |
| v08-targets-smoke-through-2 | 161 | 1835008 | 0.0460 | 4.453 → 4.436 | 27.9 | 2.76 |
| v08-uninterrupted-check-through-8 | 803 | 163840 | 0.0485 | 4.353 → 4.309 | 39.3 | 2.76 |

Sequence-token counts exclude auxiliary preservation and validation forwards. Wall time includes experiment setup and validation. The registry records induced weight-update Frobenius norms, source/data/checkpoint hashes, software versions, RSS and swap observations. A changed tensor hash establishes a weight update. Generation evaluation establishes whether that update is useful.

The local teacher accepted 25 of 44 outputs under the corrected instructions and strict verifier. Accepted responses substitute within the same training pool. Rejected responses remain available for review. The DPO feasibility run visits 20 arithmetic preference pairs from the training split. Its prepared programming pairs are outside this run’s visited prefix.

Conditional refinements test a 3e-5 learning rate, linear adapter attenuation, 137 training-only correct-token preservation positions and all supported linear targets within the same four layers. Earlier-checkpoint recovery repeats the planned 80-step schedule through step 40 and checks byte equality before reusing prior evaluation. Decision records distinguish executed seeds from conditional replications that did not qualify.

## Development, ablations and statistical analysis

| Candidate | Arabic math | Python tracing | Arabic instructions | CALC | DIRECT | Ordering | Iraqi meaning | Python execution |
|---|---|---|---|---|---|---|---|---|
| all-targets-808-000040 | 16/16 | 16/16 | 1/16 | 6/6 | 7/7 | 0/15 | 4/8 | 3/4 |
| all-targets-808-000080 | 16/16 | 16/16 | 4/16 | 6/6 | 7/7 | 0/15 | 4/8 | 3/4 |
| base | 16/16 | 15/16 | 0/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| correct-anchors-808-000040 | 15/16 | 14/16 | 3/16 | 6/6 | 7/7 | 0/15 | 4/8 | 3/4 |
| correct-anchors-808-000080 | 8/16 | 13/16 | 1/16 | 6/6 | 7/7 | 14/15 | 4/8 | 3/4 |
| curriculum-808-000040 | 16/16 | 14/16 | 1/16 | 0/6 | 7/7 | 0/15 | 6/8 | 3/4 |
| curriculum-808-000080 | 16/16 | 15/16 | 1/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| distilled-808-000040 | 16/16 | 14/16 | 1/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| dpo-808-000010 | 16/16 | 14/16 | 0/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| dpo-808-000020 | 16/16 | 15/16 | 0/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| early-808-000020 | 16/16 | 16/16 | 1/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| lr3e5-808-000040 | 15/16 | 12/16 | 5/16 | 6/6 | 7/7 | 0/15 | 4/8 | 3/4 |
| lr3e5-808-000080 | 7/16 | 14/16 | 5/16 | 6/6 | 7/7 | 14/15 | 4/8 | 3/4 |
| nine | 13/16 | 7/16 | 4/16 | 3/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| no-kl-808-000040 | 16/16 | 15/16 | 1/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| no-kl-808-000080 | 16/16 | 16/16 | 1/16 | 0/6 | 7/7 | 0/15 | 6/8 | 3/4 |
| scaled-all808-0.25 | 16/16 | 14/16 | 1/16 | 0/6 | 7/7 | 0/15 | 6/8 | 3/4 |
| scaled-all808-0.5 | 16/16 | 15/16 | 1/16 | 0/6 | 7/7 | 0/15 | 5/8 | 3/4 |
| scaled-lr808-0.25 | 16/16 | 14/16 | 1/16 | 0/6 | 7/7 | 0/15 | 6/8 | 3/4 |
| scaled-lr808-0.5 | 16/16 | 15/16 | 1/16 | 0/6 | 7/7 | 0/15 | 6/8 | 3/4 |
| sft-808-000040 | 16/16 | 16/16 | 1/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| sft-808-000080 | 16/16 | 16/16 | 1/16 | 0/6 | 7/7 | 0/15 | 6/8 | 3/4 |
| sft-809-000040 | 16/16 | 16/16 | 1/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |
| sft-809-000080 | 16/16 | 16/16 | 1/16 | 0/6 | 7/7 | 0/15 | 7/8 | 3/4 |

No candidate passed the fixed development gate. Confirmation and final tests remain locked.

The fixed gate requires at least five percentage points, protected-domain accuracy and individual DIRECT preservation. Confirmation also requires a strictly positive lower bound from 10,000 paired group-bootstrap resamples. This avoids treating generated variants as independent observations. Small domain samples and the limited number of groups constrain detection of small effects. Post-hoc content extraction diagnoses formatting separately and cannot choose checkpoints.

Twenty-three development candidates were compared. The best protected-domain result is 50/88 versus 48/88, with a grouped difference interval including zero. The high-rate adapter reaches 60/88 while reducing Arabic math from 16/16 to 7/16 and Iraqi comprehension from 7/8 to 4/8. All-target adaptation reaches 56/88 with the same Iraqi regression. Both are rejected. Post-hoc Arabic instruction content is 11/16 for the base and 12/16 for all-target adaptation, compared with strict scores of 0/16 and 4/16. Strict-format gains are therefore not synonymous with new reasoning knowledge.

## Efficiency and cache analysis

| Prefix tokens | Exact parity | Full correct | Cached correct | Full TTFT s | Cached TTFT s | Setup s | Cache MB |
|---|---|---|---|---|---|---|---|
| 294 | 36/40 | 26/40 | 26/40 | 0.504 | 0.073 | 0.483 | 75.5 |
| 666 | 40/40 | 24/40 | 24/40 | 1.046 | 0.074 | 1.010 | 113.2 |
| 1271 | 37/40 | 23/40 | 23/40 | 1.970 | 0.079 | 1.910 | 188.7 |

Exact cache output parity is 113/120 and answer-validity status agrees on 120/120. The shared prefix has identical token IDs, its state hash and offsets remain intact after cloned use, and 16 repeated full generations are stable. On the seven selected mismatch cases, native computation reproduces zero token matches and Float32 floating tensors produce seven matches. Maximum logit difference falls from 0.75 to approximately 0.000209. The result supports a numerical explanation and requires an independently sampled acceptance suite. Cache setup, storage and repeated-use amortization belong to its cost. The cache remains opt-in.

The separate eight-bit KV slice reaches token parity on 17/18 cases. It has its own task/output configuration. The historical four-bit KV experiment uses a different slice and is reported separately. Efficiency normalization by nominal billions of parameters and peak allocator memory is descriptive. It does not define a universal intelligence metric.


A preregistered independent Float32 cache suite adds 240 requests and matches 240/240 token sequences. Cache-parity gate: True. Both paths match the reference answer on only 81/240; parity does not establish high answer quality. Sixty fresh question variants are repeated across four prefixes, so these are not 240 independent skills. The comparison uses Float32 on both paths. Native-precision output equivalence remains unmeasured, and default activation remains disabled.

| Prefix tokens | Token parity | Full → cached TTFT s | Full → cached total s | Full → cached token/s | Setup s | Cache MB |
|---|---|---|---|---|---|---|
| 154 | 60/60 | 0.321 → 0.076 | 0.509 → 0.264 | 89.5 → 89.4 | 0.266 | 75.5 |
| 404 | 60/60 | 0.738 → 0.082 | 0.938 → 0.277 | 85.6 → 85.7 | 0.650 | 151.0 |
| 888 | 60/60 | 1.732 → 0.092 | 1.942 → 0.303 | 79.2 → 79.8 | 1.674 | 302.0 |
| 1773 | 60/60 | 3.467 → 0.107 | 3.741 → 0.349 | 71.0 → 72.0 | 3.428 | 528.5 |

## Scratch architecture and tokenizers

| Architecture | Seed | Parameters | Training tokens | Test NLL | Seconds |
|---|---|---|---|---|---|
| independent | 808 | 120576 | 122880 | 2.2669 | 0.981 |
| shared-fixed-width | 808 | 70592 | 122880 | 2.3090 | 0.907 |
| shared-matched-parameters | 808 | 122408 | 122880 | 2.0251 | 1.195 |
| independent | 809 | 120576 | 122880 | 2.2993 | 0.965 |
| shared-fixed-width | 809 | 70592 | 122880 | 2.3580 | 0.920 |
| shared-matched-parameters | 809 | 122408 | 122880 | 2.1427 | 1.196 |

At fixed width and block count, sharing reduces stored parameters and worsens NLL. Increasing the shared width nearly matches the independent parameter count and improves NLL with more arithmetic work. Each checkpoint generates 0/100 exact held-out addition answers after three training demonstrations. The evidence supports a limited byte-language-model tradeoff. Byte/BPE/Unigram studies record exact round trips, compression and encoding cost on development text without changing any pretrained Qwen tokenizer.

## Inference-time and product engineering

Under a 512-token output allowance, a single greedy response passes 15/24 hidden code tests. Two 256-token samples with visible-test selection pass 16/24; the first sample already passes 16/24. Two prefills, sampling and a verifier change the computation. This experiment establishes no isolated verifier gain or weight improvement.

The API validates structured arithmetic permissions and attributes tool results. It retries malformed control-tag output once, enforces a bounded request rate and protects concurrent model work. Arabic note retrieval normalization and explicit deletion have regression coverage. A clean wheel installation, source-byte comparison, local HTTP checks and explicit Metal loss tests validate the product within the measured environment. Result publication is atomic and refuses replacement of existing evidence.

The familiar train_adapter.sh entry now delegates to audited supervision and preserves the expected root adapter filenames. A real two-update run followed by the normal evaluation entry returns 8/8 for both base and tuned smoke cases. This validates launcher interoperability and does not establish a capability gain.

A real foundation loaded through the installed wheel and loopback HTTP passes an authored arithmetic case and executable triple-function assertions with tools disabled. The Iraqi-expression request returns a qualitatively wrong denial of the phrase rather than the authored reference meaning, “send me the file.” This records a semantic failure alongside transport success. It is outside checkpoint selection and has no independent native-speaker certification.

## Failure analysis and limitations

Loss reductions frequently exceed generation gains. Short-answer instructions can provoke reasoning or final markers, so formatting and content diverge. Ambiguous numbered object labels sometimes trigger irrelevant periodic-table reasoning. Teacher errors and unsupported code syntax limit accepted distillation records. Small preferences and anchors have limited coverage. Synthetic families, incomplete human review, restricted code execution, desktop timing noise and exposed public questions constrain generalization. Cross-platform full-model Linux/CUDA and Windows execution remain unverified.

## Reproducibility and continuation

The starting commit 8dbc90c is protected by safety/pre-v08-8dbc90c. The source/data/weight/software fingerprints and per-case generations accompany the JSON/CSV registry. Restore the exact source commit and dependency versions before resuming optimizer states. The local review archives contain source and separately labeled experimental adapters with original model/data attribution. GitHub and Hugging Face publication require owner authorization. No hosted service is active.

Further scaling should follow independent improvements, richer verified programming tasks, native Iraqi review and matched compute controls. New training after a consumed confirmation requires a fresh confirmation. The prepared Linux/CUDA kit can establish full external acceptance when hardware becomes available.

