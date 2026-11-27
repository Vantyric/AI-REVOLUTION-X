# REVOLUTION-X 1.0 Research Preview candidate

The approved foundation is Qwen3-4B-Instruct-2507-4bit, pinned and SHA-256
verified. Two paired 48-step LoRA arms reached 25/72 on fresh development
against 22/72 for the untouched base, but both reduced traces from 1/12 to
0/12. A 4.17 percentage-point gain also misses the 5-point threshold.
Projection and ordinary averaging gave identical domain scores. The fixed
gate rejected both. v0.9 and v1.0 independent Qwen test sets stay sealed.

The new data adds 285 accepted authored rows to the v0.9 training snapshot
for 4,392 overall, with 24 validation, 72 development and two held-out sets
of 144. The debug scorer independently accepted 112 fixes and rejected their
broken counterparts within OS plus AST isolation. The evaluation uses
repeated task families with disjoint prompt instances and disjoint Iraqi
phrases. It has only 12 cases per domain and the debugging slice is again
at the base ceiling. Arabic labels remain synthetic.

Each arm uses the same 9,188 training sequence tokens, starting LoRA weights
and example plan. The projection follows the negative dot product idea
from [Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html).
Our one-sided variant protects the rehearsal direction in the raw combined
gradient. AdamW's transformation of that gradient and generated answers have
no preservation guarantee. Both arms hit 20/48 negative cosines and recorded
zero swap. A posthoc, deliberately limited audit finds 14 recoverable
baseline output-format cases and 9 for each adapter. This produces diagnostic
content counts of 36/72 and 34/72, with the original scores unchanged.

The 0.8B candidate was verified byte-for-byte after downloading
the pinned community conversion. Qwen3.5 has a different tokenizer vocabulary
from the current foundation (248,077 versus 151,669 including added tokens).
The standard same-token speculative route is inapplicable to this draft.
Foundation comparisons are small controlled diagnostic slices. The 9B scored
31/72 and the Qwen3.5-4B scored 29/72, both losing the reference's tracing hit.
The 0.8B scored 10/72 while using only 0.811 GB of peak MLX allocation.
These results and the previous retention risks do not support a new default.

Answer-only Transformer training improved exact output on unseen strings
in both Scratch seeds. It failed the longer sequences. A learned soft position
map then reached 384/384 on unseen programs and 228/384 on the initial long
slice. A further design uses explicit wrap, mirror, identity and destination
boundaries with 120 trainable parameters. Its learned weights reach 384/384
on a new 7–10-symbol set for both seeds against 228/384 for the frozen copy
control. This result relies on an explicit length and operation interface
and encoded geometric priors. It does not generalize to language. All arms
save weights, optimizer, RNG and the sample plan. A clean local copy of one
Scratch state reproduced the next stochastic update exactly.

Retrieval through the real model and API answered all 12 synthetic inventory
lookup requests with the correct document key, versus 0 without documents.
The correct source ranked first in all cases. Four documents carried a
synthetic attempted instruction; the exact marker appeared in zero answers.
This does not test general prompt-injection resistance. Median wall time was
1.832s without retrieval and 0.618s with it, reflecting the
different output lengths. The successful path uses unchanged base weights.

Serial and mixed four-request batches returned identical visible tokens on
all 32 requests after aligning MLX's terminal stop-token conventions. The raw
0/32 comparison counted the terminal stop ID on the stream API only. Mixed
batches were slower with higher peak allocator usage. Native serial median
time to first token ranged 0.234–2.737 seconds over 79–1,135 median input tokens.
The length-bucketed follow-up was faster on those exposed cases. Its fresh
confirmation alternated run order across six blocks. The result was
22/24 exact visible-token matches | 37.84 → 35.49s | 3.388 → 4.228 GB. Both modes scored 0/24 against the strict number-only grader.
The match rate fails the activation gate. GB denotes
decimal MLX allocator bytes and is not full unified-memory residency.


### Qwen generation

| Model | Debug | Trace | Math | Logic | Iraqi | JSON | Correct /72 | Seconds | MLX GB | Paired CI pp vs base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 12/12 | 1/12 | 0/12 | 0/12 | 6/12 | 3/12 | 22 | 41.92 | 2.834 | +0.00, +0.00 |
| mean | 12/12 | 0/12 | 0/12 | 3/12 | 7/12 | 3/12 | 25 | 30.43 | 2.893 | -1.52, +11.59 |
| project | 12/12 | 0/12 | 0/12 | 3/12 | 7/12 | 3/12 | 25 | 30.37 | 2.893 | -1.52, +11.59 |
| small | 3/12 | 0/12 | 0/12 | 0/12 | 7/12 | 0/12 | 10 | 9.58 | 0.811 | -33.33, -3.70 |
| four | 12/12 | 0/12 | 0/12 | 0/12 | 11/12 | 6/12 | 29 | 44.55 | 3.082 | +0.00, +20.00 |
| nine | 12/12 | 0/12 | 1/12 | 5/12 | 9/12 | 4/12 | 31 | 32.03 | 5.638 | +1.28, +24.64 |

| Prior suite | Arm | Base correct | Tuned correct | Regression |
| --- | --- | --- | --- | --- |
| v08 | mean | 48 | 49 | — |
| v08 | project | 48 | 48 | — |
| v09 | mean | 74 | 69 | iraqi-comprehension 9→8, logic 13→10, python-code 16→9 |
| v09 | project | 74 | 71 | logic 13→10, python-code 16→9 |

| Arm | Steps | Parameters | Tokens | L2 | Median cosine | Conflicts | Val NLL | Seconds | MLX GB | Min reclaimable GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean | 48 | 1835008 | 9188 | 0.867704 | 0.01762 | 20 | 2.215 → 0.939 | 32.19 | 3.189 | 9.087 |
| project | 48 | 1835008 | 9188 | 0.867341 | 0.01771 | 20 | 2.215 → 0.937 | 31.98 | 3.194 | 9.289 |


### Scratch

| Arm | Seed | Weights | Unseen inputs | Unseen programs | Longer inputs | Train s |
| --- | --- | --- | --- | --- | --- | --- |
| transformer-full | 1010 | 118016 | 37/384 | 38/384 | 0/384 | 7.58 |
| transformer-answer | 1010 | 118016 | 88/384 | 46/384 | 0/384 | 7.51 |
| gru-answer | 1010 | 116688 | 22/384 | 22/384 | 1/384 | 9.01 |
| transformer-full | 1011 | 118016 | 20/384 | 19/384 | 0/384 | 7.75 |
| transformer-answer | 1011 | 118016 | 91/384 | 38/384 | 0/384 | 7.75 |
| gru-answer | 1011 | 116688 | 21/384 | 20/384 | 2/384 | 9.02 |

| Seed | Old copy | Boundary copy | Parameters | Weight L2 | Train s | Paired CI pp |
| --- | --- | --- | --- | --- | --- | --- |
| seed-1010 | 228 | 384 | 120 | 29.496519 | 1.59 | +31.66, +50.26 |
| seed-1011 | 228 | 384 | 120 | 29.601414 | 1.61 | +31.63, +50.00 |


### Inference

| Mode | Correct /32 | Wall seconds | Requests/s | MLX GB |
| --- | --- | --- | --- | --- |
| serial | 32 | 42.42 | 0.754 | 3.242 |
| batch4 | 32 | 77.08 | 0.415 | 3.806 |
| length-bucketed batch4 | 32 | 26.81 | 1.194 | 3.805 |



### Validation and release scope

The installed 1.0.0rc1 wheel passed 113 CPU tests in the isolated review
environment. The real HTTP and MLX smoke verified the interface, calculator,
document answer and all 25 packaged source/web files. A real WebKit screenshot
was captured with the calculator result. Full external Linux/CUDA and Windows
verification remains unavailable. Public history preparation excludes reports,
private directives and old held-out payloads and removes operator paths and
personal author emails. The private commit history stays anchored at
`safety/pre-v10-f8ec218`.

The evidence supports stopping low-budget one-seed Qwen projection expansion
for this recipe. Fresh broader verified data and a less format-sensitive
protocol are needed before a new LoRA study. Higher Scratch parameter counts
were deferred while the main failure was extrapolation; explicit structure
proved more informative on this task. General language Scratch, larger data
quotas, new DPO/RL arms, extra open models and broad serving safety remain
unmeasured here. Publication and deletion status are in the delivery receipt.

[Measured Scratch and inference figures](measurements/v10/research-preview.pdf)

![Actual local UI](measurements/v10/local-interface.png)
