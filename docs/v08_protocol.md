# v0.8 preregistered local research protocol

The starting commit is `8dbc90c`, protected by `safety/pre-v08-8dbc90c`.
The operational foundation remains Qwen3-4B-Instruct-2507-4bit. All v0.7
confirmation sets are exposed historical results. They cannot select v0.8 data
or checkpoints. The comprehensive Arabic directive is recorded separately.

## Experiments and gates

1. Audit file inventory and prior experiment fingerprints before modification.
2. Use an immutable data factory with source licenses, reference verifiers,
   privacy screening, exact and lexical near-duplicate screening, and family
   split checks. Structural overlap is recorded. Lexical screening cannot prove
   semantic independence. Human Iraqi-language review is pending.
3. Measure the same public question slices on all three installed foundations
   with 1,024 output tokens, official non-thinking chat templates, deterministic
   generation, and recorded output counts. Mark exhausted budgets separately.
   Historical v0.7 scores retain their original scoring rules. These public
   comparisons are descriptive and cannot approve an adapter.
4. Train the original 4-bit foundation with short supervised LoRA runs on new
   mixed-domain data and two seeds. Test a base-distribution preservation
   penalty against the same training budget. Apply gradient clipping. Store
   weights and optimizer state to support a checked continuation.
5. Select at most one candidate on fresh development cases. The promising local
   9B foundation enters the same development gate alongside LoRA checkpoints.
   The 4B alternative is screened out after its poor public BBH result. Confirmation
   requires a gain of at least five percentage points, a strictly positive
   lower 95% paired group-bootstrap bound, zero DIRECT losses, and no domain
   accuracy loss. Run the complete sealed confirmation even if a domain fails.
   Keep the final locked set unopened until a confirmation gate passes.
6. Verify the local 9B teacher on training-only math and Python tasks before
   accepting generated answers. Record every rejection, teacher revision,
   generation settings, and verification result. No human reasoning-quality
   annotation is implied by a passing final-answer verifier.
7. A small DPO feasibility run uses verified correct/incorrect pairs from the
   training split only. It requires generation evaluation before any promotion.
8. Compare shared and independent Scratch blocks on identical token streams,
   initial seeds, optimizer steps, and block evaluations. Separately compare
   parameter-matched widths and disclose their differing operation counts.
   Byte and learned BPE tokenizers must round-trip held-out Arabic and code.
9. Cache diagnostics compare token IDs, full/reused-prefix logits, repeatability,
   clone isolation, exact outputs, and machine-verifiable answer equivalence.
   Include cache setup and storage. Caching remains opt-in pending acceptance.
10. Test package, API, tools and private local memory through normal entry points.
    Prepare portable acceptance and release review artifacts locally.

## Local resource limits

Only one Metal experiment may own `runtime/v08/metal.lock` at a time. Require
at least 6 GiB reclaimable host memory before model load. Stop at less than
2 GiB reclaimable memory, an increase of 2 GiB host swap, process RSS above
14 GiB, non-finite loss, or repeated validation NLL exceeding baseline by 0.5.
Set the MLX allocator limit to 12 GiB and its free-cache limit to 2 GiB.
No privileged power or temperature measurements are inferred. Missing energy
and temperature observations are reported as unavailable. No paid resources
or public publication form part of these runs.

## Statistical limits

Bootstrap scenario/family groups rather than treating template variants as
independent evidence. Report each skill, seed and ablation. Small public slices
are diagnostic measurements. The confirmation can detect large differences,
while a small positive change can remain inconclusive. A successful narrow
adapter remains a research artifact until general protected capabilities pass.
