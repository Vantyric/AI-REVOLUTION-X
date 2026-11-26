# Limitations

All model benchmark numbers refer to the recorded local slices and decoding
budgets. They are not official full-benchmark scores. Public questions may have
appeared in pretraining. The synthetic suite covers narrow families, and its
strict formatting scores can differ from answer-content diagnostics.

Data screening verifies arithmetic annotations and supported Python assertions.
It does not independently prove all explanatory prose. Deduplication is exact,
lexical and structural. General semantic duplicate detection and human dialect
review remain open. The Iraqi comprehension test has a small set of authored
phrases. Natural Iraqi writing quality lacks a blinded native-speaker assessment.

The Python executor supports a bounded AST subset and can reject otherwise
correct programs. Its process boundaries, CPU limit and timeout are tested
within the stated scope. They do not establish a general-purpose execution
sandbox for arbitrary software projects or languages.

The preservation term covers selected next-token bins on training-only anchors.
It cannot guarantee absence of catastrophic forgetting. Distillation and DPO
have limited local data and compute. Small differences need independent
confirmation and domain checks before operational adoption.

Scratch tests compare small established architectures on synthetic byte addition.
Generated-answer accuracy is measured separately. Lower token NLL can coexist
with zero exact arithmetic answers. These models are experimental language
models without a demonstrated general chat capability.

Peak allocator memory differs from full process RSS and total unified-memory
pressure. Energy and temperature were unavailable. Cross-platform full-model
Linux/CUDA, Windows and external-host inference remain unverified.
