# 1.0 Research Preview sampled data

The selected v1.0 run uses 4,392 rows including 285 newly authored verified examples. It reserves 144 confirmation and 144 final cases. See the measured report for domain counts, debugging verification and synthetic-label limits.

# v0.9 data

The selected snapshot contains 4,107 training rows, 79 validation cases, 267
full development cases (96 fixed pilot cases), 534 sealed confirmation and
529 sealed final cases. The original 1,044-row v0.8 snapshot is preserved.
The 4,107 include 3,000 checked GSM8K English problems, 320 Arabic math, 320
executable traces, 92 independently boundary-tested code references, 80 Arabic
instruction examples, 80 ordering examples, 187 Iraqi contexts and 14 each
CALC/DIRECT examples. A later reasoning fork corrects task contracts and trace
intermediates; a sign fork alters 160 training traces only. Training-only
replay has 17 qualified base responses and incomplete domain coverage.

GSM8K is MIT; reused MBPP questions/references remain CC BY 4.0; authored
synthetic examples are MIT. Canonical task fingerprints, protected-prompt
checks and lexical deduplication are implemented. General semantic deduplication,
complete explanation proof and native-speaker Arabic review remain incomplete.
Raw labels are English 3,172 / Arabic 935; sampling is domain-balanced, not
proven language-balanced. Some held-out expression families and dialect lexemes
are shared across evaluation splits; scenario/parameter disjointness is narrower
than semantic independence. Local conversations and notes are excluded.

Public v0.9 diagnostics add 14 integer-answer MATH-500 cases from the MIT
OpenAI PRM800K split and 12 bounded-subset HumanEval cases under MIT. Their
licenses, source digests, admission rejections and modified prompts accompany
the evidence. These are small supported slices, not official full scores.

See [protocol](docs/v09_protocol.md) and [measured results](docs/v09_research_report_en.md).

# REVOLUTION-X v0.8 data

The selected training recipe is version v08.3. It contains 1,044 training rows,
47 validation cases, 88 development cases, 231 confirmation cases in 55 groups,
and 230 final locked cases in 55 groups. The factory retains all earlier pilots
and rejection reasons. Each payload and original corpus has a SHA-256 manifest.

Training includes 850 English GSM8K examples with checked arithmetic annotations,
38 Python MBPP references with passing supported assertions, and 156 authored
examples spanning Arabic math, code tracing, formatting, routing, ordering and
Iraqi comprehension. The training sampler balances domains, so the raw row mix
is distinct from the sequence mix actually visited by an optimizer run.

Sources carry their own rights. GSM8K is MIT, MBPP is CC BY 4.0 with Google
Research/Austin et al. attribution, and original authored examples are MIT.
Teacher-response substitutions retain question-source lineage and a pinned
Qwen3.5-9B teacher revision. Their accepted subset is recorded separately from
unfiltered responses. The preference set is derived entirely from training.

The factory rejects failed arithmetic annotations, unsupported or failing code
references, exact duplicates, protected exposed prompts, lexical near duplicates
and sensitive-pattern matches. Group identifiers cannot cross splits. It does
not provide general semantic deduplication or prove all explanatory prose.

The Arabic/Iraqi slice is an authored diagnostic benchmark. Dialect comprehension
is scored through answer choices. Fluent Iraqi writing, broad sociolinguistic
coverage, and blinded native-speaker quality are unmeasured. Source names within
word problems are fictional dataset content. User conversations and the local
notes database are excluded from training.

Data version three corrects conflicting programming system instructions before
SFT and development measurements. The selected confirmation and final data may
be opened only through the recorded gate. A consumed confirmation is exposed
for later research and must be replaced before a new training-selection cycle.
