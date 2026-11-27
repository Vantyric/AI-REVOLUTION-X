# v0.9 fixed research protocol

Starting source: `caf7fee83c1aad41c1535c3f3525df8300af9ff2`.
Rollback tag: `safety/pre-v09-caf7fee`. Previous checkpoints and datasets are retained.
The user directive is preserved in `v09_directive_ar.md`.

## Data and evaluation

The selected factory snapshot is `runtime/v09/data-v2` with 4,107 training rows.
It retains exact source provenance, canonical task fingerprints, NFKC text
checks and lexical four-gram overlap rejection against protected prompts.
These checks are not a general semantic-embedding deduplicator. English-labelled
rows outnumber Arabic-labelled rows 3,172 to 935. Domain sampling changes the
visited distribution; equal language balance has not been demonstrated.
Arabic examples are authored synthetic data without native-speaker review.

Validation contains 79 cases. A fixed pilot takes 16 cases in each of six
new development domains: Arabic instructions, Arabic math, Python tracing,
Iraqi choices, ordering logic and executable Python. Its 96 cases use generation
budgets decided before training: strict exact/JSON up to 192 tokens, other
primary requests up to 512, greedy official inference template. Programming
uses the bounded v0.9 AST/assertion grader. The base code outputs were rescored
before training when the old subset rejected valid powers/set operations.
That scorer repair is a protocol change, not a weight improvement.

An 88-case v0.8 development suite is exposed retention data, scored with its
unchanged v0.8 grader and 1,024-token general budget. Previous v0.8 confirmation
and final sets are never used for this selection. New v0.9 confirmation (534)
and final (529) cases stay sealed unless the fixed preceding gate passes.
The synthetic splits separate parameters/scenarios; some held-out expression
families and Iraqi lexemes are shared across validation/development/confirmation.
They do not establish semantic independence of every example.

## Selection and rejection

Development requires all of:

- At least +0.05 absolute primary accuracy over the unchanged base.
- No lower correct count in any primary domain.
- No lower correct count in any old retention domain.
- No individual loss among protected DIRECT requests.

Select once, by gain among eligible candidates. Freeze its checkpoint SHA-256
and split SHA-256s before accessing confirmation. Confirmation and final each
require gain >=0.05, positive lower bound of a paired group-bootstrap 95%
interval (10,000 resamples), and no domain regression. Passing those records
does not automatically authorize serving or publication. `promoted` stays false.
Exposed development uncertainty is descriptive after adaptive experiments.

## Optimizer and budget

The principal SFT run uses frozen Qwen3-4B 4-bit weights, rank 8, direct MLX
multiplier 8, four final layers, all supported linear targets, zero dropout,
AdamW at 1e-5 cosine to 0.2 times initial rate, norm clip 1, accumulation 2,
maximum sequence 512 and base prompt-bin KL weight 0.2. Two initial seeds
909/910 run 160 updates with saves at 80/160. Record actual visited sequence
tokens, not a nominal epoch over the 4,107 rows.

Subsequent interventions correct task contracts and trace intermediates, add
qualified training-only base-response rehearsal, restrict targets to Q/V,
balance signs in training traces, then compare hard rehearsal to per-assistant-
token coarsened reference KL. The composite reasoning-data change cannot
attribute its effects to individual edits. Each later fork has a saved hypothesis.
The conditional replay/target/sign/soft-KL budget is at most 640 additional
optimizer updates. A new recipe first stops at 80 on a planned 160-step schedule.
Continue only if primary gain >=-0.02 and no primary/retained domain loses more
than 0.10 absolute accuracy. This continuation rule does not relax acceptance.
Replicate a later recipe only if seed 909 produces an eligible checkpoint.

Replay contains 17 base responses correct under training-only supported graders.
Six domains are covered; instructions, logic and CALC are absent. One correct
response was too long for 512-token training and was excluded. Teacher Qwen3.5-9B
was qualified on the same 36 training tasks before any proposed transfer.
Correct final answers do not prove every prose explanation. No teacher output
was used in the v0.9 hard/soft replay arms.

Soft replay caches frozen-base top-32 probabilities plus one residual bin at
every assistant target position of those 17 sequences. It replaces hard CE only
on replay microbatches. Residual-bin redistribution is unobservable to this KL;
it is not full-vocabulary distillation. The original prompt-bin term remains.

## Resources and resumption

A shared `runtime/v08/metal.lock` serializes local GPU work. Admit only with
6 GiB reclaimable host memory, cap MLX allocator at 12 GiB/cache at 2 GiB,
stop below 2 GiB reclaimable memory, after swap growth >2 GiB, RSS >14 GiB,
nonfinite loss or two observed validation NLL values >base+0.5. Save adapter,
optimizer, RNG and immutable run configuration. `--resume` rejects changed
source/config/data/artifact hashes. Available memory is a vm_stat reclaimable
estimate; allocator peak is not total unified-memory consumption. No temperature
sensor or energy measurement was available. No root or system protection changes.
