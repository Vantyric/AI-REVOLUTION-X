# REVOLUTION-X v0.9 — measured research report

Date: 27 November 2026. Hardware: M4 Pro, 24 GiB unified memory. Local-only
research. The starting v0.8 commit is `caf7fee83c1aad41c1535c3f3525df8300af9ff2`,
protected by `safety/pre-v09-caf7fee`. Older `bdeb0ca` remains recoverable.

## Outcome and evidence scope

Seven actual Qwen LoRA runs produced ten graded research checkpoints, with two
seeds for the initial recipe. A separate two-update launcher smoke gives eight
runs / eleven checkpoints and **802 executed optimizer updates** in the ledger.
Every trained run has changed adapter tensors, SHA-256, nonzero L2 and induced
weight-update norms. No foundation weight file changed. **No Qwen adapter passed**
the fixed development gates. The operational model remains the unchanged base.
Best exposed primary score was **78/96 vs 74/96**, but old trace correctness fell
from **15/16 to 12/16** and its grouped 95% gain interval included zero. New
534-case confirmation and 529-case final splits were not generated against a
model; their payloads remain sealed. No accepted general intelligence gain is
claimed. No result from tools, repaired scoring or software tests is counted as
weight intelligence.

There is a narrower positive weight-learning result in independent Scratch:
answer-token-only training improves finite two-digit-addition generalization in
both seeds at the same model/sample plan. A small decoder also outperformed a
near-1M decoder on 391 new pairs under a fixed-token recipe. These are addition
results, not language, architectural novelty or broad reasoning claims.

## Data and implementation repairs

Selected data-v2: **4,107 train / 79 validation / 267 development** cases; a fixed
96-case pilot samples 16 per domain. Training contains 3,000 GSM8K, 320 Arabic
math, 320 trace, 92 Python code, 80 instruction, 80 logic, 187 Iraqi contexts,
and 14 each CALC/DIRECT. Checked targets include rational arithmetic annotations,
independent formulas and executable boundary assertions. Sources: GSM8K MIT,
reused MBPP CC BY 4.0, authored examples MIT. Every selected source and payload
has a recorded digest. The 5,000-row target was not filled with extra repetitions.
20k/50k expansion was not attempted after poor quality/retention results.

Literal Unicode line separators in valid GSM8K JSON strings broke `splitlines()`
record parsing. A new LF-record reader fixes ingestion without changing historical
v0.8 code. All 4,107 training prefixes match official non-thinking inference;
control-tag injection count is zero. The preserved restricted renderer excludes
a redundant empty-think wrapper inserted by the native full-assistant template.
Assistant-only target masking and padding exclusion remain tested.

Initial primary code scoring falsely gave 0/16 because the inherited AST subset
rejected valid small powers, inert annotations and local set mutation. Bounded
extensions plus adversarial rejection tests repaired this **before training**.
Unchanged base generations then score 16/16. This **0→16 change is a grader fix**.
Old retention still uses its frozen v0.8 grader, so the two score families are
not interchangeable. The code pilot is at a baseline ceiling; it cannot show a
code gain for this base. Future harder tasks need a fresh protocol, not a changed
score for these experiments.

Limitations: 3,172 rows labelled English / 935 Arabic; domain sampling does not
prove 50/50 language balance. Lexical/canonical deduplication is implemented,
general semantic embedding deduplication is not. Some held-out expression
families and dialect lexemes are shared across new scenarios. Synthetic labels
lack native-speaker review, and explanation prose is not comprehensively proven.
The sampler visits a small balanced subset with replacement: initial seed 909
has 320 microbatches, 241 distinct training rows and 40,000 sequence tokens;
seed 910 has 240 distinct rows and 39,597 tokens. No full epoch is claimed.

## Controlled Qwen trials and fixed rejection decisions

All scores below use no tools, official inference prompts, greedy generation,
primary general output limit 512 and unchanged old retention limit 1,024. JSON
and exact requests have lower fixed limits. Each checkpoint is paired with the
same baseline cases. Old baseline retention domains are math 16/16, trace15/16,
instructions0/16, CALC0/6, logic0/15, DIRECT7/7, Iraqi7/8 and code3/4.

| Checkpoint | Instructions | Math | Trace | Iraqi | Logic | Code | Primary | Retained | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Untouched base | 10/16 | 11/16 | 15/16 | 9/16 | 13/16 | 16/16 | 74/96 | 48/88 | Reference |
| attention-909-000080 | 10/16 | 13/16 | 16/16 | 9/16 | 11/16 | 12/16 | 71/96 | 48/88 | Rejected |
| reason-909-000080 | 10/16 | 8/16 | 8/16 | 11/16 | 3/16 | 16/16 | 56/96 | 41/88 | Rejected |
| reason-909-000160 | 10/16 | 11/16 | 4/16 | 10/16 | 6/16 | 12/16 | 53/96 | 41/88 | Rejected |
| replay-909-000080 | 10/16 | 13/16 | 16/16 | 9/16 | 13/16 | 16/16 | 77/96 | 46/88 | Rejected |
| sft-909-000080 | 11/16 | 10/16 | 3/16 | 9/16 | 13/16 | 10/16 | 56/96 | 40/88 | Rejected |
| sft-909-000160 | 11/16 | 4/16 | 4/16 | 11/16 | 13/16 | 8/16 | 51/96 | 36/88 | Rejected |
| sft-910-000080 | 10/16 | 10/16 | 3/16 | 10/16 | 13/16 | 12/16 | 58/96 | 43/88 | Rejected |
| sft-910-000160 | 10/16 | 6/16 | 4/16 | 11/16 | 13/16 | 14/16 | 58/96 | 40/88 | Rejected |
| sign-909-000080 | 10/16 | 13/16 | 16/16 | 10/16 | 13/16 | 16/16 | 78/96 | 52/88 | Rejected |
| soft-909-000080 | 10/16 | 11/16 | 16/16 | 11/16 | 13/16 | 16/16 | 77/96 | 49/88 | Rejected |


The fixed acceptance rule requires >=5 percentage-point primary gain, no primary
domain loss, no old domain loss and zero individual DIRECT losses. Confirmation
then requires a positive lower 95% paired group-bootstrap bound and no domain
regression; final requires the same. No gates were relaxed after results.
The following exposed-development intervals use 10,000 group resamples and are
**descriptive after adaptive experiments**, not independent confirmation.

| Checkpoint | Primary delta (pp) | Descriptive 95% grouped CI (pp) | Protected losses |
| --- | --- | --- | --- |
| attention-909-000080 | -3.12 | [-14.02, 8.41] | iraqi-comprehension: 7→6 |
| reason-909-000080 | -18.75 | [-36.99, 0.00] | code-trace: 15→4, iraqi-comprehension: 7→5 |
| reason-909-000160 | -21.88 | [-38.61, -4.55] | code-trace: 15→4, iraqi-comprehension: 7→5 |
| replay-909-000080 | +3.12 | [-3.06, 10.39] | code-trace: 15→11 |
| sft-909-000080 | -18.75 | [-40.51, -2.83] | arabic-math: 16→12, code-trace: 15→6, iraqi-comprehension: 7→5 |
| sft-909-000160 | -23.96 | [-49.37, -5.04] | arabic-math: 16→10, code-trace: 15→4, iraqi-comprehension: 7→5 |
| sft-910-000080 | -16.67 | [-35.14, -3.42] | arabic-math: 16→13, code-trace: 15→7, iraqi-comprehension: 7→6 |
| sft-910-000160 | -16.67 | [-35.58, -2.91] | arabic-math: 16→13, code-trace: 15→4, iraqi-comprehension: 7→6 |
| sign-909-000080 | +4.17 | [0.00, 10.87] | code-trace: 15→12 |
| soft-909-000080 | +3.12 | [-2.13, 10.23] | code-trace: 15→14, iraqi-comprehension: 7→6 |


The initial all-linear SFT recipe uses rank8, direct scale8, final four layers,
1e-5 cosine learning rate, AdamW, clip1, accumulation2, zero dropout, sequence512
and prompt-bin KL0.2. The correction arm replaces generic trace rationales with
executed intermediate values and task-specific contracts; this is a composite
data-quality intervention. Hard replay replaces half of microbatches by 17
qualified full base responses. Q/V changes only target modules. Sign balancing
changes 160 of 320 training traces and independently recomputes proofs/finals.
Soft replay replaces hard replay CE with base top-32+residual KL at every assistant
position, retaining the same data, seed, ratio and all-linear modules.

Later recipes stop first at80 on the planned160 cosine schedule. They resume
only under the preregistered continuation rule, and replicate only after a
passing recipe. All later four controls failed continuation due to domain loss
or total degradation, so they were not blindly extended to160 or seed910.
They consumed320 of the conditional640-update ceiling. Initial and corrected
SFT were measured at80/160; later early stops are quality decisions, not crashes.

Replay qualification used **training tasks only**: base18/36, Qwen3.5-9B teacher20/36.
Seventeen base responses passed supported final-answer/assertion checks and fit
512tokens; one correct longer response was rejected. Replay covers six domains
and lacks instructions/logic/CALC. The teacher is not uniformly stronger; teacher
outputs were not used in these replay arms. Full prose reliability is unverified.
Coarsened soft KL cannot observe redistribution within its residual bin, which
a dedicated test demonstrates. No full-vocabulary preservation claim follows.

## Actual weight updates and resources

| Run | Seed | Updates | Trainable | Sequence tokens | Adapter L2 | Validation NLL | Wall s | Peak MLX GB | Min reclaimable GB | Swap bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3-4b-v09-entry-smoke | 808 | 2 | 327680 | 76 | 0.021640 | 1.0004→0.8497 | 7.90 | 2.503 | 11.513 | 0 |
| v09-attention-909 | 909 | 80 | 327680 | 23954 | 0.753942 | 3.4031→2.3501 | 148.74 | 3.256 | 9.803 | 0 |
| v09-reason-909 | 909 | 160 | 1835008 | 36811 | 1.541997 | 3.4031→1.1157 | 236.78 | 3.311 | 9.621 | 0 |
| v09-replay-909 | 909 | 80 | 1835008 | 23954 | 1.235976 | 3.4031→1.5614 | 150.63 | 3.313 | 9.166 | 0 |
| v09-sft-909 | 909 | 160 | 1835008 | 40000 | 1.539693 | 3.4031→0.6904 | 253.79 | 3.355 | 9.408 | 0 |
| v09-sft-910 | 910 | 160 | 1835008 | 39597 | 1.539792 | 3.4031→0.6827 | 252.56 | 3.447 | 9.590 | 0 |
| v09-sign-909 | 909 | 80 | 1835008 | 23978 | 1.239796 | 3.4031→1.5581 | 149.89 | 3.312 | 9.355 | 0 |
| v09-soft-909 | 909 | 80 | 1835008 | 23978 | 1.163779 | 3.4031→1.5446 | 156.09 | 4.431 | 9.190 | 0 |


GB above means decimal bytes/1e9. Every principal run begins at validation NLL
3.4031, but even reductions to ~0.68 accompany serious generation losses.
Resource rows concern training, validation and setup, not separate subsequent
generation evaluation. Checkpoint seconds/token counts are in the registry CSV.
The largest training allocator peak was4.431GB for soft replay. All recorded
training swap peaks were zero; minimum reclaimable host estimate was9.166GB.
Allocator memory is not total unified memory. RSS/available estimates are
recorded separately, with admission/stop limits and a shared Metal lock. Reliable
Celsius/energy observations were unavailable; no macOS protection was disabled.

## Content versus formatting

After frozen selection only, explicit code/JSON wrapper removal was checked
with unchanged assertions and the OS-isolated worker. These diagnostics do not
change any primary score or rejection decision.

| Checkpoint | Verified code/JSON wrapper recoveries |
| --- | --- |
| attention-909-000080-development | 4 |
| reason-909-000080-development | 0 |
| reason-909-000160-development | 4 |
| replay-909-000080-development | 0 |
| sft-909-000080-development | 6 |
| sft-909-000160-development | 8 |
| sft-910-000080-development | 4 |
| sft-910-000160-development | 2 |
| sign-909-000080-development | 0 |
| soft-909-000080-development | 0 |


The best sign and soft controls have no recovered wrapper cases in this audit;
retention errors therefore cannot be explained away as simple code/JSON wrappers.
The Q/V arm also produced semantically wrong ordering/choice responses. Arbitrary
natural-language content correctness remains unmeasured by this narrow audit.

## Independent Scratch objectives and architecture

Canonical unordered addition pairs `0<=a<=b<=99` are hash-partitioned, avoiding
commuted-pair leakage. The old full/answer variants share initialization, the
same deterministic sample plan, 1,500 updates, batch32 and528,000 padded input
positions. Modern uses established RMSNorm/RoPE/GQA/SwiGLU/weight tying at115,008
parameters; the old decoder has117,504. This joint component change is not a
single-component ablation and is not a new architecture claim. GQA repeats keys
for computation; KV-storage savings were not measured.

| Architecture/objective | Seed | Parameters | Sequence tokens | All held-out | % | Original run seconds |
| --- | --- | --- | --- | --- | --- | --- |
| old-full | 909 | 117504 | 397800 | 909/1056 | 86.08 | 4.195 |
| old-answer | 909 | 117504 | 397800 | 984/1056 | 93.18 | 4.177 |
| modern-answer | 909 | 115008 | 397800 | 738/1056 | 69.89 | 4.558 |
| old-full | 910 | 117504 | 397640 | 911/1056 | 86.27 | 4.165 |
| old-answer | 910 | 117504 | 397640 | 1044/1056 | 98.86 | 4.160 |
| modern-answer | 910 | 115008 | 397640 | 854/1056 | 80.87 | 4.578 |


Original testing used the first200 sorted held-out pairs, biasing first operands.
The all1,056 extension above is disclosed **post hoc**, using already frozen
1,500-step weights without new training/selection. Paired answer-only minus full
CE gain: seed909 **+7.10pp [4.64,9.56]**, seed910 **+12.59pp [10.61,14.68]**.
These intervals describe finite addition pairs, not optimizer-seed uncertainty.
The modern variant lost16.19pp and5.40pp vs old-full and was rejected.

Only after both old-answer seeds exceeded90% on the full test was near-1M scaling
admitted. Its391-pair confirmation excludes the100 validation pairs exposed
in initial monitoring and was frozen before the large-model result.

| Width | Seed | Parameters | Fresh confirmation | % | Train/validation s |
| --- | --- | --- | --- | --- | --- |
| 64 | 909 | 117504 | 378/391 | 96.68 | 4.263 |
| 192 | 909 | 942336 | 326/391 | 83.38 | 10.607 |
| 192 | 910 | 942336 | 372/391 | 95.14 | 10.597 |
| 64 | 910 | 117504 | 390/391 | 99.74 | Original frozen checkpoint |


Small minus large paired gain on391 pairs: seed909 **+13.30pp [9.21,17.39]**;
seed910 **+4.60pp [2.56,6.91]**. The width64 seed909 retraining exactly reproduced
all original final tensors on this CPU stack. The larger model uses~8times more
parameters and more FLOPs at equal tokens; its training/validation time was~10.60s
vs4.26s for the small reproduction. Timings are desktop observations, not controlled
energy/FLOP benchmarks. Larger5M+ scales were not automatically launched because
this task/recipe did not justify them. This track remains independent of Qwen.

## Public foundations and supported diagnostics

| Foundation | MATH /14 | HumanEval /12 | Generation s | Peak MLX GB | Budget exhausted /26 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B | 6 | 8 | 89.99 | 3.039 | 7 |
| Qwen3.5-9B | 8 | 6 | 164.13 | 6.116 | 6 |


Both models total14/26, with opposite subject tradeoffs. The paired grouped
95% interval for 9B-minus-base is[-16.67,+14.29] percentage points. Per-domain
Wilson intervals are recorded in public-descriptive-statistics.json. Each request receives the
same1,024-token budget and no tools. MATH uses integer-answer cases from the MIT
OpenAI PRM800K MATH-500 split; HumanEval uses full-function prompts and references
admitted by the restricted worker, with12 supported functions. Canonical code
admission is model-independent. Licenses and corpus digests accompany evidence.
These are **modified local diagnostic slices**, not full official MATH/HumanEval
scores or a general9B-vs4B ranking. Upstream pretraining contamination is possible.
No trained candidate reached eligibility for expanded public/final evaluation.

v0.8 historical foundation slices remain preserved: Qwen3-4B scored42/48 GSM8K,
28/32 BBH,20/32 Arabic MMMLU,10/24 MBPP,19/20 IFEval (119/156). Qwen3.5-4B
scored42,4,22,5,18 respectively (91/156);9B scored43,25,24,11,20 (123/156).
Their protocol differs from the new26-case diagnostic. The larger model remains
a comparison/teacher resource; no base replacement was justified. New tokenizer
training was not needed: preserved v0.8 byte, byte-BPE512/768 and unigram768 all
had exact recorded round trips, but no demonstrated task-quality advantage over
bytes. Qwen's tokenizer was never replaced.

## Native precision and prefix-cache efficiency

Fresh48 requests span123/403/953/1,783-token prefixes. Native vsFloat32 token
sequences agree46/48; Float32 full vsFloat32 cache agree48/48. Both native and
Float32 are correct33/48; no correct case gained/lost. **Native equivalence fails**,
so the Float32/cache path is not enabled by default. Preserved v0.8 Float32/cache
240/240 agreement cannot be interpreted as native agreement.

| Prefix tokens | Requests | Native TTFT s | FP32 TTFT s | FP32 cache TTFT s | Native total s | FP32 cache total s | Cache setup s | Cache MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 123 | 12 | 0.2425 | 0.2726 | 0.0747 | 0.3445 | 0.1867 | 0.2046 | 75.5 |
| 403 | 12 | 0.6361 | 0.7437 | 0.0784 | 0.7343 | 0.1920 | 0.6525 | 151.0 |
| 953 | 12 | 1.4033 | 1.6434 | 0.0852 | 1.4989 | 0.1952 | 1.5781 | 302.0 |
| 1783 | 12 | 2.6413 | 3.1000 | 0.0966 | 2.7357 | 0.1946 | 3.0022 | 528.5 |


All timing entries are medians except one setup cost per prefix. Setup and cache
storage matter for reuse; first cold request may affect results. Native allocator
peak3.309GB vsFloat32-phase5.733GB includes cache allocations and is not an
isolated precision-memory comparison. Resource traces show zero swap. These are
system measurements, not improved model intelligence or faster native-safe serving.
Native median token decode rates span95.8–102.1 tokens/s across the four
prefix groups; Float32 spans82.2–92.6 and cached Float3282.3–92.9. These short-
output decode rates exclude prefill/first-token latency, so end-to-end/setup
costs above govern use. Per-request tokens and throughput traces are retained.

## Product, security, compatibility and preservation

- Installed0.9.0 wheel: **111 CPU tests passed,4 explicit Metal tests skipped**;
  a separate installed-wheel Metal session passed all4. Package24 Python/web
  files exactly match both source and installed bytes. Wheel SHA-256:
  `bb22b683839d0cf365f0fe097e1f00a251912d5841379c1ebf96dfcba620d326`.
- Normal launcher:2 actual LoRA updates, L2=0.0216398; legacy adapter files load.
  Eight easy QA cases: base8/8, tuned8/8. This validates integration, not quality.
- Real installed-wheel HTTP:health/UI/CSS/JS200, model math/code pass authored
  checks, explicit calculator returns19 with tool provenance, rate limit429,
  server closed. The Iraqi gloss request incorrectly denies a common phrase's
  Iraqi usage; human certification remains pending. This failure is preserved.
- Public code verifier adds macOS sandbox denial of personal-path reads, writes,
  network, forks and Mach lookup to AST/timeout limits. Trusted read/write/network
  probes are blocked while an admitted function works. An initial deny-default
  profile failed to launch and is recorded. This is not a VM or arbitrary-code
  security guarantee. Historical scorers retain their frozen rules.
- Real research MLX adapter export has56 tensors with bit-exact transpose round
  trips. Tiny random CPU Qwen3 + actual PEFT0.22 loader reproduces the expected
  projection update to max absolute error4.47e-08. It proves names/orientation/
  scale format, **not full4B Linux/CUDA, floating/quantized equivalence or quality**.
- Full Linux/CUDA and Windows execution are unexecuted. CUDA acceptance files,
  pins and existing Docker/CI are prepared; CPU admission is correctly rejected
  when CUDA is required. No external host is available, as deferred by the owner.
  GitHub Actions was prepared, not remotely executed.
- Preservation verification matched **516 prior artifacts and4 foundation shards**.
  No prior adapter/dataset was removed. No public upload, paid service, root or
  local deletion was performed. No remote repository or public website is claimed.

## v0.8 comparison and remaining work

v0.8 fresh development was48/88 with different tasks; its best protected50/88
was unaccepted. v0.9 reuses those88 only for retention and adds a new96-case pilot;
74/96 cannot be compared numerically with48/88 as a version intelligence gain.
Training rows expanded1,044→4,107. Software verification expanded104→111 CPU
passes; this is engineering coverage, not model accuracy. The v0.8 Scratch chat-
like NLL experiment scored0/100 additions; new addition-only training is a different
controlled task, not a direct version-wide capability comparison.

Unexecuted directions include semantic-embedding deduplication, native Iraqi
review, broader independent code/debugging data, general reasoning Scratch,
5M–50M scaling, recurrent/MoE experiments, DPO/RL/adapter composition in this
version, new RAG/planning/context modules, speculative decoding, dynamic batching,
new quantization kernels, full benchmarks, full Linux/CUDA and public hosting.
Existing v0.8 preference/teacher/tokenizer/system work is retained, not silently
relabelled as newly executed. Prioritize broader verified data and replay coverage
before expanding optimizer steps; preserve all gates and generate a fresh study
protocol if the exposed pilot's ceiling/adaptation makes it inadequate.

The local delivery includes source, experimental weights with optimizer/RNG,
evidence, wheel, this bilingual report, plots/CSV and SHA-256 manifests. Foundation
weights are referenced by pinned revisions/digests rather than duplicated. Keep
sealed splits with the owner. Final commit and archive hashes are in the receipt.
Publication and external deployment require the owner's approval and host checks.

## Related primary sources

- [GQA](https://arxiv.org/abs/2305.13245)
- [RoFormer / RoPE](https://arxiv.org/abs/2104.09864)
- [HumanEval source and license](https://github.com/openai/human-eval)
- [PRM800K split and MIT license](https://github.com/openai/prm800k)
- [PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)

![Measured quality and compute](measurements/v09/quality-compute.png)
