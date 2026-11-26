# Audit findings and corrections

The clean v0.7 starting tree was at `8dbc90c`. An inventory hashed 503 project
files, excluding the Git object database, interpreter environment and generated
Python caches. All 104 artifacts from the previous delivery receipt matched.
The three externally stored Qwen3.5 safetensors shards matched their recorded
SHA-256 values. The private inventory remains local in the runtime directory.
The rollback tag is `safety/pre-v08-8dbc90c`.

## Evaluation defects

The v0.7 benchmark used eight output tokens for some math and tracing questions
and 256 for explained problems. The v0.8 public run grants up to 1,024 output
tokens per case to every foundation, retains every case, and records exhausted
budgets. The improved baseline score comes from the evaluation protocol.

An audit added two scorer regression tests. A numeric Final line that expresses
two alternatives must fail. JSON boolean values must differ from numeric values.
All three stored public generations were rescored under the stricter grader.
No public case changed its pass/fail result. Original reports remain preserved.

## Data and teacher defects

The first data pilot produced 1,014 training examples, but its synthetic
confirmation had limited structural diversity. Version two expanded operation
families and added separately executable programming tasks. Confirmation and
final cases are grouped by family for uncertainty estimation.

A training-only teacher qualification exposed an ambiguous system instruction.
The generic instruction about a final numeric answer also applied to programming.
The teacher appended Final sections to functions and failed the restricted-code
format. Data version three supplies an explicit function-only system instruction
for programming. This change precedes v0.8 development measurements and SFT.
Version-one and version-two data, the rejected teacher responses, and their
manifests remain on disk. The original teacher trial accepted 24 of 44 outputs,
including zero of 12 code outputs under its original format. It remains evidence
about that prompt and executor combination.

The factory checks arithmetic annotations and code reference assertions,
privacy patterns, source licenses, exact and lexical similarity, and split group
isolation. These checks cannot prove the correctness of all natural-language
reasoning. Iraqi labels require native-speaker review. Data counts disclose the
large English arithmetic component and the small dialect component.

## Training and product defects

The prior trainer retained weights without optimizer state. The v0.8 trainer
stores completed optimizer-boundary states, RNG state and cryptographic hashes.
An interrupted control and an uninterrupted control produced byte-identical
final adapters after eight updates.

The chat API previously bypassed the plain-text retry used by the separate
power assistant. The API now retries a control-tag output once and fails closed
if the retry is malformed. The calculator validates an exact bounded tool schema.
Arabic note retrieval normalizes diacritics and common character variants.

## External prerequisites

Linux/CUDA full-model acceptance is deferred at the user's request. The local
machine has no Linux/CUDA host. Prepared acceptance files retain this limitation.
No public GitHub or Hugging Face release has been authorized.
