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
